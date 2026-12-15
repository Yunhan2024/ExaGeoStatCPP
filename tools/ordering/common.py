"""Shared helpers for the ordering tools: reading locations, writing permutation files, Hilbert keys, the greedy
and spectral tile orders, and a helper that runs one function in a process of its own.

Permutation file (read by ExaGeoStatCPP with --ordering=file --ordering_file=PATH):
    '#' header lines, then one zero-based location index per line; output position i holds input row order[i].
    Consecutive groups of b rows are the tiles. Headers checked by ExaGeoStatCPP: '# n <N>',
    '# coordsum <sum x> <sum y> [<sum z>]' (rejects another point set) and '# coordwsum ...' (sums with weight
    (i + 1) / n for input row i; rejects the same points in another row order, e.g. Morton-sorted)."""
import numpy as np


def read_locations(path):
    """CSV with a header line and one location per row (x,y or x,y,z); returns an (n, d) array in file order."""
    with open(path) as f:
        f.readline()
        p = np.loadtxt(f, delimiter=',', ndmin=2)
    if p.shape[1] not in (2, 3) or not np.isfinite(p).all():
        raise ValueError(f'{path}: expected 2 or 3 finite columns per row')
    return p


def write_order(path, order, points, tile, method, extra=()):
    order = np.asarray(order, dtype=np.int64); n = len(points)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError('not a permutation of the input rows')
    with open(path, 'w') as f:
        f.write(f'# method {method}\n# n {n}\n# tile {tile}\n')
        f.write('# coordsum ' + ' '.join(f'{s:.17g}' for s in points.sum(0)) + '\n')
        w = np.arange(1, n + 1) / n
        f.write('# coordwsum ' + ' '.join(f'{s:.17g}' for s in w @ points) + '\n')
        for line in extra: f.write(f'# {line}\n')
        f.write('\n'.join(map(str, order.tolist())) + '\n')


def read_order(path):
    vals = [int(l) for l in open(path) if l.strip() and not l.startswith('#')]
    return np.array(vals, dtype=np.int64)


class Fork:
    """fn(*args) in a forked process, started now; get() waits for the result (an error in the process, SystemExit
    included, is raised here), stop() ends the process; a process still running when the tool exits is ended too"""
    def __init__(self, fn, *args):
        import atexit, multiprocessing
        ctx = multiprocessing.get_context('fork'); self.conn, send = ctx.Pipe(False)

        def run():
            try: out = (True, fn(*args))
            except BaseException as e: out = (False, e)
            send.send(out)
        self.proc = ctx.Process(target=run); self.proc.start(); send.close(); atexit.register(self.proc.terminate)

    def get(self):
        ok, out = self.conn.recv(); self.proc.join()
        if not ok: raise out
        return out

    def stop(self): self.proc.terminate()


def hilbert_key(p, lo, hi, order=16):
    """Hilbert index on a 2^order grid over the box [lo, hi] (same curve as HilbertIndex2D in ExaGeoStatCPP)."""
    n = 1 << order
    u = np.clip(((p - lo) / np.maximum(hi - lo, 1e-300) * (n - 1)).astype(np.int64), 0, n - 1)
    x, y = u[:, 0].copy(), u[:, 1].copy(); d = np.zeros(len(p), dtype=np.int64); s = n // 2
    while s > 0:
        rx = (x & s) > 0; ry = (y & s) > 0
        d += s * s * ((3 * rx) ^ ry)
        m = ~ry; f = m & rx
        x[f] = s - 1 - x[f]; y[f] = s - 1 - y[f]
        x[m], y[m] = y[m].copy(), x[m].copy()
        s //= 2
    return d


def centroids(p, lab, nt):
    cnt = np.bincount(lab, minlength=nt)
    return np.stack([np.bincount(lab, p[:, k], nt) for k in range(p.shape[1])], 1) / cnt[:, None]


def hilbert_tile_order(p, lab, nt):
    lo, hi = p.min(0), p.max(0)
    return np.argsort(hilbert_key(centroids(p, lab, nt)[:, :2], lo[:2], hi[:2]), kind='stable')


def delaunay_neighbours(p):
    """Neighbour lists of the Delaunay triangulation of the locations (index pointers, neighbour indices). They depend
    on the locations only, so they can be computed while the tiles are still being made."""
    from scipy.spatial import Delaunay
    return Delaunay(p[:, :2]).vertex_neighbor_vertices


def spectral_tile_order(p, lab, nt, nb=None):
    """Tiles sorted by the Fiedler vector of the tile adjacency graph (edge weight = number of Delaunay edges between
    the two tiles). Tiles are first numbered in Hilbert order of their centroids, which fixes the sign of the vector
    (the first Hilbert tile is on the negative side) and breaks ties. nb = delaunay_neighbours(p) if already computed."""
    base = hilbert_tile_order(p, lab, nt); rank = np.empty(nt, int); rank[base] = np.arange(nt)
    h = rank[lab]                                                          # tile ids in Hilbert numbering
    ptr, nbr = delaunay_neighbours(p) if nb is None else nb
    i = np.repeat(np.arange(len(p)), np.diff(ptr)); e = i < nbr            # every Delaunay edge once
    a, b = h[i[e]], h[nbr[e]]; x = a != b
    W = np.bincount(a[x] * nt + b[x], minlength=nt * nt).reshape(nt, nt).astype(float); W = W + W.T
    L = np.diag(W.sum(1)) - W
    v = np.linalg.eigh(L)[1][:, 1]
    if v[0] > 0: v = -v
    return base[np.argsort(v, kind='stable')]


def greedy_tile_order(p, lab, nt):
    """Tiles in greedy elimination order on predicted ranks: the next tile is the one whose elimination now has the
    smallest update cost sum_{i<j remaining} (r_ik + r_jk)^2. The rank of a tile pair is predicted from the distance d
    of the centroids, in units of the mean tile side: log r = 4.572 - 0.567 d (fitted on the exact initial ranks of
    122,880 locations, tile 4096, exp(-d/0.03)). Coordinates only; tiles are numbered in Hilbert order of their
    centroids, which breaks ties."""
    base = hilbert_tile_order(p, lab, nt); q = p[:, :2]
    c = centroids(q, lab, nt)[base]; side = np.sqrt(np.ptp(q, 0).prod() / nt)
    r = np.exp(4.572 - 0.567 * np.linalg.norm(c[:, None] - c[None], axis=-1) / side); np.fill_diagonal(r, 0)
    r2 = r * r; left = np.ones(nt, bool); out = []
    for k in range(nt):
        s1, s2 = r[left].sum(0), r2[left].sum(0)                           # sums over the tiles still left (fresh: exact ties stay exact)
        j = int(np.argmin(np.where(left, (nt - k - 2) * s2 + s1 * s1 - s2, np.inf))); out.append(j); left[j] = False
    return base[np.array(out)]


def order_from_tiles(p, lab, tile_order):
    """Final permutation: tiles in the given order, locations inside a tile in Hilbert order."""
    nt = len(tile_order); pos = np.empty(nt, int); pos[tile_order] = np.arange(nt)
    lo, hi = p.min(0), p.max(0)
    return np.lexsort((hilbert_key(p[:, :2], lo[:2], hi[:2]), pos[lab]))
