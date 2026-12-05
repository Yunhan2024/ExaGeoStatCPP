"""Equal-count centroidal power diagram computed on the locations themselves (no area, no density model), for any point
density: tiles = power cells of nt sites, every tile the same number of locations, sites at the centroids of their tiles
(capacity-constrained Lloyd). Same construction as the research HexCVT with two changes that remove its
uniform-density assumptions: the start is the centroids of the min-box tiles (follows the density) instead of a
hexagonal lattice of the box, and the weight balancing measures everything relative to the local site spacing
(band of points near a power line = within DELTA site spacings; weight step limited to THETA spacing^2 per neighbour
pair) instead of using one global length. Deterministic.
usage (module): c = ccvt_nu.sites(p, tile)            sites from a subsample of the locations (start of the site level)
                w, err, a = ccvt_nu.balance(p, c, w, tile);  labels = ccvt_nu.exact(p, c, w, tile)"""
import numpy as np
from scipy.spatial import cKDTree

DELTA, THETA = 0.08, 0.25
STALL = 4                                                         # balance(): rounds per window of the stopping rule
THREADS = 1                                                       # threads for the per-location work (same result for any value)
_P = {}


def _rows(fn, n):
    """fn(slice) over the rows 0..n in THREADS chunks; list of results in row order"""
    if THREADS <= 1: return [fn(slice(0, n))]
    from concurrent.futures import ThreadPoolExecutor
    if THREADS not in _P: _P[THREADS] = ThreadPoolExecutor(THREADS)
    cut = np.linspace(0, n, THREADS + 1).astype(int)
    return list(_P[THREADS].map(fn, [slice(a, b) for a, b in zip(cut[:-1], cut[1:])]))


def _nearest(p, c, K):
    """the K nearest sites of every location and the squared distances to them"""
    _, cand = cKDTree(c).query(p, k=K, workers=max(1, THREADS))
    return cand, np.concatenate(_rows(lambda s: ((p[s, None, :] - c[cand[s]]) ** 2).sum(-1), len(p)))


def _two_best(d2, w, cand):
    def part(s):
        cnd = cand[s]; cost = d2[s] - w[cnd]; o = np.argpartition(cost, 1, axis=1)[:, :2]; rows = np.arange(len(cost))
        c1, c2 = cost[rows, o[:, 0]], cost[rows, o[:, 1]]; sw = c2 < c1
        return np.where(sw, cnd[rows, o[:, 1]], cnd[rows, o[:, 0]]), np.where(sw, cnd[rows, o[:, 0]], cnd[rows, o[:, 1]]), np.abs(c2 - c1)
    return [np.concatenate(x) for x in zip(*_rows(part, len(d2)))]


def _wsolve(Lap, rhs):
    """Lap x = rhs for a graph Laplacian, solved directly on the zero-mean subspace; least squares if that is not accurate"""
    n = len(rhs); r = rhs - rhs.mean()
    try:
        x = np.linalg.solve(Lap + 1.0 / n, r); x -= x.mean()
        if np.isfinite(x).all() and np.abs(Lap @ x - r).max() <= 1e-6 * max(1.0, np.abs(r).max()): return x
    except np.linalg.LinAlgError: pass
    return np.linalg.lstsq(Lap, rhs, rcond=None)[0]


def balance(p, c, w, cap, K=16, iters=20, tol=2, keep=None):
    """power weights for which every cell of the sites c holds cap points (damped Newton). Stops at the tolerance, after
    iters rounds, or when the count error has stopped coming down (the smallest error of the last STALL rounds is not
    below that of the STALL rounds before them: the error then only wanders by a few locations per round); a step after
    which the error more than doubles is redone at half length. Returns the weights with the smallest error seen, that
    error and the assignment. keep: a dict that receives, as keep['cd'], the candidate sites of every location with their
    squared distances (for exact())."""
    nt = len(c); K = min(K, nt); cand, d2 = _nearest(p, c, K); w = w.copy(); best = None; hist = []; prev = None; cut = 0
    for it in range(iters + 1):
        b1, b2, marg = _two_best(d2, w, cand); err = np.bincount(b1, minlength=nt) - cap; e = np.abs(err).max()
        if prev is not None and e > 2 * prev[0] and cut < 6:           # gross overshoot: the last step again, half as long
            cut += 1; dwl = dwl / 2; w = prev[1] + dwl; continue
        cut = 0; hist.append(e)
        if best is None or e < best[0]: best = (e, w.copy(), b1)
        if e <= tol or it == iters or (len(hist) >= 2 * STALL and min(hist[-STALL:]) >= min(hist[-2 * STALL:-STALL])): break
        dij = np.linalg.norm(c[b1] - c[b2], axis=1); g = marg / (2 * dij); f = g < DELTA * dij    # distance to the power line
        G = np.bincount(b1[f] * nt + b2[f], 1.0 / (2 * DELTA * dij[f] ** 2), nt * nt).reshape(nt, nt); G = (G + G.T) / 2
        Lap = np.diag(G.sum(1)) - G                                   # d count / d w
        dw = _wsolve(Lap, -err.astype(float)); dw -= dw.mean()
        r = (np.abs(dw[b1] - dw[b2]) / (THETA * dij ** 2))[f].max() if f.any() else 0.0
        if r > 1: dw /= r
        prev = (e, w.copy()); dwl = dw; w = w + dw
    e, w, b1 = best
    if keep is not None: keep['cd'] = (cand, d2)
    return w, int(e), b1


def exact(p, c, w, cap, K=16, J=4, fracs=(0.02, 0.05, 0.1, 0.2, 0.4, 1.0), cd=None):
    """exactly cap points per cell: the points closest to a power line (relative to the site spacing) are re-assigned by a
    transportation LP on power costs. cd = candidate sites and squared distances from balance() for the same sites"""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    n, nt = len(p), len(c); K = min(K, nt); J = min(J, K)
    cand, d2 = cd if cd is not None else _nearest(p, c, K); cost = d2 - w[cand]
    o = np.argsort(cost, 1)[:, :J]; rows = np.arange(n); a = cand[rows, o[:, 0]]
    marg = (cost[rows, o[:, 1]] - cost[rows, o[:, 0]]) / (2 * ((c[cand[rows, o[:, 1]]] - c[a]) ** 2).sum(1))
    for frac in fracs:
        free = marg <= np.quantile(marg, frac); rem = cap - np.bincount(a[~free], minlength=nt)
        if rem.min() < 0: continue
        fi = np.where(free)[0]; nf = len(fi); jj = np.take_along_axis(cand[fi], o[fi], 1); cc = np.take_along_axis(cost[fi], o[fi], 1)
        A = coo_matrix((np.ones(2 * nf * J), (np.r_[np.repeat(np.arange(nf), J), nf + jj.ravel()], np.r_[np.arange(nf * J), np.arange(nf * J)])),
                       shape=(nf + nt, nf * J)).tocsr()
        r = linprog(cc.ravel(), A_eq=A, b_eq=np.r_[np.ones(nf), rem], bounds=(0, 1), method='highs-ds')
        if r.status == 0:
            x = r.x.reshape(nf, J); a = a.copy(); a[fi] = jj[np.arange(nf), np.argmax(x, 1)]
            if (np.bincount(a, minlength=nt) == cap).all(): return a
    raise RuntimeError('assignment LP infeasible')


def subsample(n, seed=0):
    """indices of about 120k of n locations (all of them below 240k), and the thinning factor"""
    sub = max(1, n // 120000); return np.random.default_rng(seed).permutation(n)[:n // sub], sub


def sites(p, tile, lloyd=40):
    """sites of the equal-count centroidal power diagram, from a subsample of the locations (capacity-constrained Lloyd
    started at the centroids of min-box tiles). They are start sites for the site level, so no location is assigned."""
    import minbbox
    n = len(p); nt = n // tile; assert nt * tile == n
    idx, sub = subsample(n); s = p[idx]
    if tile % sub == 0 and len(s) == nt * (tile // sub): c = np.array([s[t].mean(0) for t in minbbox.minbbox_tiles(s, tile // sub)])
    else: c = np.array([p[t].mean(0) for t in minbbox.minbbox_tiles(p, tile)])
    w = np.zeros(nt)
    for it in range(lloyd):
        w, err, a = balance(s, c, w, len(s) / nt, iters=30 if it == 0 else 4, tol=max(2, 0.01 * len(s) / nt))
        cnt = np.bincount(a, minlength=nt); ok = cnt > 0
        cn = np.c_[np.bincount(a, s[:, 0], nt), np.bincount(a, s[:, 1], nt)] / np.maximum(cnt, 1)[:, None]
        c = np.where(ok[:, None], cn, c)
    return c
