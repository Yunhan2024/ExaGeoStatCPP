#!/usr/bin/env python3
"""QSR with blocks: the layout choice as a two-dimensional problem.

QSR cuts the domain into bands and picks one layout per band; the bands form a chain. Here every band is cut again,
along its length and by point count, into blocks of about K tiles, and every block picks its own layout out of the
layouts the tool builds for a band of that size (qsr.slab_options, unchanged). Every combination is a valid tiling
(each tile holds exactly b locations). The cost is the tool's: the sum over all tile pairs of Surrogate.cost.

  build(p, tile, K, m)   blocks, their m cheapest layouts, the cost tables      -> Problem
  Problem.energy(ch)     full cost of one layout per block
  Problem.near(reach)    the same problem with couplings only between touching blocks (the rest as means)
  alone / descend / anneal / exact   classical solvers, used to measure how hard the choice is
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qsr, common          # noqa: E402

pc = time.perf_counter


class Problem:
    """lin[a]: cost inside the block of option a; X[a, b]: cost between options a and b of two different blocks.
    Options are numbered globally; block i owns off[i]..off[i+1]-1. kind[i, j]: 0 far, 1 same band and consecutive,
    2 neighbouring bands and facing, 3 touching at a corner only."""
    def __init__(self, lin, X, off, kind, blocks, meta):
        self.lin, self.X, self.off, self.kind, self.blocks, self.meta = lin, X, off, kind, blocks, meta
        self.n = len(off) - 1; self.sizes = np.diff(off); self.owner = np.repeat(np.arange(self.n), self.sizes)

    def energy(self, ch):
        s = self.off[:-1] + np.asarray(ch); return float(self.lin[s].sum() + 0.5 * self.X[np.ix_(s, s)].sum())

    def near(self, kinds=(1, 2, 3)):
        """couplings only between blocks whose kind is in kinds; every other pair enters as its mean over the other
        block's options (so a choice costs what it costs on average against the blocks it is not coupled to)"""
        keep = np.isin(self.kind, kinds)[np.ix_(self.owner, self.owner)]; far = np.where(keep, 0.0, self.X)
        w = 1.0 / self.sizes[self.owner]                       # mean over the options of every other block
        return Problem(self.lin + far @ w, np.where(keep, self.X, 0.0), self.off, self.kind, self.blocks, dict(self.meta, coupled=list(kinds)))

    def tiles(self, ch):
        return [t for b, o in zip(self.blocks, ch) for t in b['opts'][o]['tiles']]


_S = {}


def _block(a):
    p, model, c, tile, m = _S['a']; g, j, idx, k = a
    b = qsr.slab_options(p, idx, k, c, tile); w = qsr.within(model, b); keep = np.argsort(w, kind='stable')[:m or len(w)]; used = np.where(b['A'][keep].any(0))[0]
    return dict(band=g, pos=j, k=k, opts=[b['opts'][o] for o in keep], lin=w[keep], A=b['A'][np.ix_(keep, used)], lo=b['lo'][used], hi=b['hi'][used], box=(p[idx].min(0), p[idx].max(0)))


def _rows(i):
    model, blocks, LO, HI, P = _S['b']; b = blocks[i]
    return (b['A'] @ model.cost(b['lo'][:, None], b['hi'][:, None], LO[None], HI[None])) @ P.T


def build(p, tile, K, m=0, model=None, tell=lambda *a: None, procs=1):
    """bands as in the tool (equal tile counts, about two tile sides thick); every band into blocks of about K tiles.
    procs > 1: the blocks' layouts and the rows of the cost table are computed in that many forked processes (same numbers)"""
    import multiprocessing
    n = len(p); nt = n // tile; ext = np.ptp(p, axis=0); c = np.sqrt(ext.prod() / nt); sa = int(np.argmax(ext)); t0 = pc()
    ns = max(1, int(round(ext[sa] / (qsr.M['K'] * c)))); counts = [nt // ns + (1 if i < nt % ns else 0) for i in range(ns)]
    if model is None: model = qsr.Surrogate(p, tile)
    jobs = []
    for g, (band, t) in enumerate(zip(qsr.chunks(p, np.arange(n), sa, counts, tile), counts)):
        nb = max(1, int(round(t / K))); ks = [t // nb + (1 if i < t % nb else 0) for i in range(nb)]
        jobs += [(g, j, idx, k) for j, (idx, k) in enumerate(zip(qsr.chunks(p, band, 1 - sa, ks, tile), ks))]
    _S['a'] = (p, model, c, tile, m); pool = multiprocessing.get_context('fork').Pool(procs) if procs > 1 else None
    blocks = pool.map(_block, jobs) if pool else [_block(a) for a in jobs]
    if pool: pool.close()
    tell(f'{len(blocks)} blocks in {ns} bands, tiles per block {sorted(set(b["k"] for b in blocks))}, layouts per block {sorted(set(len(b["lin"]) for b in blocks))}  [{pc() - t0:.1f} s]')
    off = np.concatenate([[0], np.cumsum([len(b['lin']) for b in blocks])]); toff = np.concatenate([[0], np.cumsum([len(b['lo']) for b in blocks])])
    LO = np.concatenate([b['lo'] for b in blocks]); HI = np.concatenate([b['hi'] for b in blocks])
    P = np.zeros((off[-1], toff[-1]))
    for i, b in enumerate(blocks): P[off[i]:off[i + 1], toff[i]:toff[i + 1]] = b['A']
    _S['b'] = (model, blocks, LO, HI, P); pool = multiprocessing.get_context('fork').Pool(procs) if procs > 1 else None
    X = np.vstack(pool.map(_rows, range(len(blocks))) if pool else [_rows(i) for i in range(len(blocks))])
    if pool: pool.close()
    for i in range(len(blocks)): X[off[i]:off[i + 1], off[i]:off[i + 1]] = 0
    X = 0.5 * (X + X.T)
    lo = np.array([b['box'][0] for b in blocks]); hi = np.array([b['box'][1] for b in blocks]); N = len(blocks)
    ov = np.minimum(hi[:, None], hi[None]) - np.maximum(lo[:, None], lo[None])
    touch = (ov > -0.25 * c).all(-1); edge = touch & (ov > 0.1 * c).any(-1); band = np.array([b['band'] for b in blocks])
    kind = np.where(edge & (band[:, None] == band[None]), 1, np.where(edge, 2, np.where(touch, 3, 0))); np.fill_diagonal(kind, 0)
    tell(f'cost tables: {off[-1]} options  [{pc() - t0:.1f} s]')
    return Problem(np.concatenate([b['lin'] for b in blocks]), X, off, kind, blocks,
                   dict(points=n, tile=tile, K=K, m=m, bands=ns, blocks=N, band_axis='xy'[sa], scale=model.Mp))


def score(p, tiles, model, rows=256):
    """a tiling scored straight from its tiles: the tool's cost over every tile pair (the check of Problem.energy), the
    largest predicted rank of a pair relative to the scale (worst of the three ranges), and the longest interface
    between two tiles in ideal tile sides (point pairs within 8 point spacings, as quantum/qa_mmi/lmax.py)"""
    from scipy.spatial import cKDTree
    lo, hi = qsr.boxes(p, tiles); nt = len(tiles); e = 0.0; top = 0.0; near = []
    for s in range(0, nt, rows):
        a = (lo[s:s + rows, None], hi[s:s + rows, None], lo[None], hi[None]); d = (np.arange(len(lo[s:s + rows])), np.arange(s, min(s + rows, nt)))
        C = model.cost(*a); C[d] = 0; e += C.sum(); f = qsr.features(*a); pr = model.predict(*f)
        for b in qsr.BETAS: x = pr[b] / model.Mp[b]; x[d] = 0; top = max(top, float(x.max()))
        i, j = np.where(f[0] > qsr.M['CT']); near += [(s + u, v) for u, v in zip(i.tolist(), j.tolist()) if s + u < v]
    n = len(p); area = np.ptp(p, axis=0).prod(); h = 8 * np.sqrt(area / n); T = [None] * nt
    tree = lambda t: T[t] if T[t] is not None else T.__setitem__(t, cKDTree(p[tiles[t]])) or T[t]
    L = np.array([tree(u).count_neighbors(tree(v), h) for u, v in near]) / ((n / area) ** 2 * (2 / 3) * h ** 3) / np.sqrt(area / nt)
    return dict(energy=0.5 * float(e), predicted_max=top, longest_interface=float(L.max()), ten_longest=float(np.sort(L)[-10:].mean()), touching_pairs=len(near))


# ---------------- classical solvers ----------------
def alone(M):
    """every block on its own: its inside cost plus its mean cost against the layouts of all other blocks"""
    v = M.lin + M.X @ (1.0 / M.sizes[M.owner])
    return np.array([int(np.argmin(v[M.off[i]:M.off[i + 1]])) for i in range(M.n)])


def descend(M, ch, rng=None):
    """one block at a time takes its best layout given the others, until nothing moves"""
    ch = np.array(ch); sel = M.off[:-1] + ch; F = M.lin + M.X[:, sel].sum(1); sweeps = 0; moved = True
    while moved:
        moved = False; sweeps += 1
        for i in (range(M.n) if rng is None else rng.permutation(M.n)):
            a, b = M.off[i], M.off[i + 1]; o = int(np.argmin(F[a:b]))
            if F[a + o] < F[a + ch[i]] - 1e-12:
                F += M.X[:, a + o] - M.X[:, a + ch[i]]; ch[i] = o; moved = True
    return ch, sweeps


def anneal(M, sweeps, seed=0, hot=1.0, cold=0.01, ch=None):
    """simulated annealing with heat-bath updates of one block at a time; temperature from hot to cold times the mean
    spread of a block's options, geometrically. Returns the best choice seen (after a final descent) and its energy"""
    rng = np.random.default_rng(seed); ch = rng.integers(0, M.sizes) if ch is None else np.array(ch)
    sel = M.off[:-1] + ch; F = M.lin + M.X[:, sel].sum(1); unit = float(np.mean([np.ptp(F[M.off[i]:M.off[i + 1]]) for i in range(M.n)]))
    for T in unit * np.geomspace(hot, cold, sweeps):
        for i in rng.permutation(M.n):
            a, b = M.off[i], M.off[i + 1]; v = F[a:b]; w = np.exp(-(v - v.min()) / T); o = int(np.searchsorted(np.cumsum(w), rng.random() * w.sum()))
            o = min(o, b - a - 1)
            if o != ch[i]: F += M.X[:, a + o] - M.X[:, a + ch[i]]; ch[i] = o
    ch, _ = descend(M, ch)
    return ch, M.energy(ch)


def exact(M, limit=2 ** 31, tell=lambda *a: None):
    """exact optimum by eliminating the blocks one after another in band order (min-sum; the table runs over the blocks
    that still have an unprocessed neighbour). Returns None if a table would exceed `limit` entries"""
    nb = [set(np.where([M.X[M.off[i]:M.off[i + 1], M.off[j]:M.off[j + 1]].any() for j in range(M.n)])[0].tolist()) for i in range(M.n)]
    T = np.zeros((), np.float32); axes = []; done = set(); back = []; peak = 0
    for v in range(M.n):
        if int(np.prod([M.sizes[u] for u in axes], dtype=object)) * int(M.sizes[v]) > limit: return None
        l = M.lin[M.off[v]:M.off[v + 1]]; T = T[..., None] + (l - l.min()).astype(np.float32)      # shifted: float32 keeps the differences
        for k, u in enumerate(axes):
            if u in nb[v]:
                sh = [1] * (len(axes) + 1); sh[k] = M.sizes[u]; sh[-1] = M.sizes[v]
                S = M.X[M.off[u]:M.off[u + 1], M.off[v]:M.off[v + 1]]; T += (S - S.min()).astype(np.float32).reshape(sh)
        axes.append(v); done.add(v); peak = max(peak, len(axes))
        for u in list(axes):
            if nb[u] <= done:
                k = axes.index(u); back.append((u, [w for w in axes if w != u], T.argmin(k).astype(np.uint8))); T = T.min(k); axes.remove(u)
    ch = np.zeros(M.n, int)
    for u, rest, arg in reversed(back): ch[u] = arg[tuple(ch[w] for w in rest)]
    tell(f'exact: widest table {peak} blocks')
    return ch, M.energy(ch)


def milp(M, seconds=300, integer=True):
    """the same choice as an integer program (one 0/1 variable per layout, one continuous variable per pair of layouts of
    two coupled blocks), solved with HiGHS. Returns the choice, whether optimality was proved and the seconds.
    integer=False drops the 0/1 requirement: `fractional` then counts the layout variables that are neither 0 nor 1"""
    from scipy.optimize import milp as solve, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    NO = int(M.off[-1]); pairs = [(i, j) for i in range(M.n) for j in range(i + 1, M.n) if M.X[M.off[i]:M.off[i + 1], M.off[j]:M.off[j + 1]].any()]
    cost = [M.lin]; r, c, v = [], [], []; row = 0; col = NO
    for i in range(M.n): r += [row] * int(M.sizes[i]); c += range(M.off[i], M.off[i + 1]); v += [1.0] * int(M.sizes[i]); row += 1
    rhs = [1.0] * M.n
    for i, j in pairs:
        mi, mj = int(M.sizes[i]), int(M.sizes[j]); cost.append(M.X[M.off[i]:M.off[i + 1], M.off[j]:M.off[j + 1]].ravel()); y = col + np.arange(mi * mj).reshape(mi, mj)
        for a in range(mi): r += [row] * (mj + 1); c += y[a].tolist() + [int(M.off[i]) + a]; v += [1.0] * mj + [-1.0]; row += 1
        for b in range(mj): r += [row] * (mi + 1); c += y[:, b].tolist() + [int(M.off[j]) + b]; v += [1.0] * mi + [-1.0]; row += 1
        col += mi * mj
    rhs += [0.0] * (row - M.n); A = coo_matrix((v, (r, c)), shape=(row, col)).tocsr(); integ = np.zeros(col); integ[:NO] = 1 if integer else 0; t = pc()
    res = solve(np.concatenate(cost), constraints=LinearConstraint(A, rhs, rhs), integrality=integ, bounds=Bounds(0, 1), options=dict(time_limit=seconds, disp=False))
    if res.x is None: return dict(seconds=pc() - t, proved=False, variables=col, constraints=row)
    ch = np.array([int(np.argmax(res.x[M.off[i]:M.off[i + 1]])) for i in range(M.n)])
    if not integer: return dict(choice=ch, energy=M.energy(ch), fractional=int(((res.x[:NO] > 1e-6) & (res.x[:NO] < 1 - 1e-6)).sum()), seconds=pc() - t, variables=col)
    return dict(choice=ch, energy=M.energy(ch), proved=bool(res.status == 0), gap=float(getattr(res, 'mip_gap', np.nan)), seconds=pc() - t, variables=col, constraints=row, pairs=len(pairs))


def dominated(M):
    """the tool's exact pruning (qsr.prune) on this problem: a layout is dropped if another layout of the same block is
    better whatever the coupled blocks choose; repeated until nothing drops. Returns the layouts left per block"""
    alive = [np.arange(k) for k in M.sizes]; nb = [np.where(M.kind[i] > 0)[0] for i in range(M.n)]; changed = True
    blk = lambda i, j: M.X[M.off[i]:M.off[i + 1], M.off[j]:M.off[j + 1]]
    while changed:
        changed = False
        for i in range(M.n):
            a = alive[i]
            if len(a) < 2: continue
            l = M.lin[M.off[i]:M.off[i + 1]][a]; S = [blk(i, j)[np.ix_(a, alive[j])] for j in nb[i]]; keep = np.ones(len(a), bool)
            for o in np.argsort(-l, kind='stable'):
                d = l[o] - l                                    # o against every other layout k still kept
                for s_ in S: d = d - (s_ - s_[o]).max(1)
                d[o] = -np.inf; d[~keep] = -np.inf
                if (d > 0).any(): keep[o] = False
            if not keep.all(): alive[i] = a[keep]; changed = True
    return alive
