"""Hierarchical slab-row tiling for locations whose density varies, 2D and 3D. Used by shortseam3d.py --density as one of
its start tilings (hqsr() and kd_tiles()); no command line of its own.

Why: a QSR slab has one thickness along its whole length and a row one width, so where the density changes inside a
slab the tiles become thin or flat and share long faces. A KD-tree (min-box rule) adapts because every box is cut again
on its own longest axis.

What it does:
  1. blocks: the point set is cut recursively, KD style, but only where the density changes. For a block and an axis,
     the points are sorted along the axis and taken in slices of one tile; 1 / (slice extent) is the density along the
     axis. The slices are split in two groups by the cut that minimizes the within-group variance of log density
     (Otsu); the block is cut there if the two group means differ by more than log(tau) (axis with the largest
     difference). Uniform data is never cut; tau -> 1 gives a KD-tree.
  2. inside every block: the slab-row family of qsr.py (2D: slabs two tiles thick, qsr.slab_options with the
     varying-row layouts; 3D: slabs one tile thick, rows along one of the other two axes, tiles cut along the third,
     plus the same varying-row layouts) and the fit-free pair cost powl8 = (shared bbox face / s^(d-1))^8,
     s = (bbox volume 1 * bbox volume 2)^(1/(2d)); only touching tiles cost, so the slabs of a block form a chain and
     a chain DP gives the exact optimum of the block. Blocks are solved independently (no coupling across blocks).
  3. several tau are tried; the tiling with the lowest total powl8 energy over all touching tile pairs is 'auto'.
     The KD-tree tiling itself is one of the candidates.
usage (module): orders, rec = hqsr.hqsr(p, tile)      orders['auto'] etc.: permutations, tiles = consecutive groups of tile
                tiles = hqsr.kd_tiles(p, tile)         list of index arrays"""
import time
import numpy as np
import qsr as Q

GAMMAS = (0.7, 1.0, 1.4)


# ---------------- KD-tree (min-bbox rule of tools/ordering/minbbox.py, any dimension) ----------------
def kd_tiles(p, tile, idx=None):
    out = []

    def rec(sub):
        nt = len(sub) // tile
        if nt <= 1: out.append(sub); return
        q = p[sub]; ax = int(np.argmax(q.max(0) - q.min(0))); s = sub[np.argsort(q[:, ax], kind='stable')]; q = p[s]
        pmin, pmax = np.minimum.accumulate(q), np.maximum.accumulate(q)
        smin, smax = np.minimum.accumulate(q[::-1])[::-1], np.maximum.accumulate(q[::-1])[::-1]
        mid = nt // 2; best, bo = None, np.inf
        for lt in range(mid - 2, mid + 3):
            if lt < 1 or lt >= nt: continue
            ls = lt * tile; o = np.linalg.norm(pmax[ls - 1] - pmin[ls - 1]) + np.linalg.norm(smax[ls] - smin[ls])
            if o < bo: bo, best = o, lt
        rec(s[:best * tile]); rec(s[best * tile:])

    rec(np.arange(len(p)) if idx is None else idx)
    return out


# ---------------- blocks: cut only where the density changes ----------------
def density_cut(p, idx, ax, tile, alpha=0.5):
    """(difference of mean log density of the two slice groups, tiles in the first group, idx sorted along ax).
    Only cuts that leave both parts at least alpha tile sides thick (tile side = the part's own, from its bounding box)."""
    s = idx[np.argsort(p[idx, ax], kind='stable')]; q = p[s]; x = q[:, ax]; t = len(s) // tile; d = q.shape[1]
    L = -np.log(np.maximum(x[tile - 1::tile] - x[::tile], 1e-300)); cs, cs2 = np.cumsum(L), np.cumsum(L * L); k = np.arange(1, t)
    m1 = cs[k - 1] / k; m2 = (cs[-1] - cs[k - 1]) / (t - k)
    sse = (cs2[k - 1] - k * m1 ** 2) + (cs2[-1] - cs2[k - 1] - (t - k) * m2 ** 2)
    e1 = (np.maximum.accumulate(q) - np.minimum.accumulate(q))[k * tile - 1]
    e2 = (np.maximum.accumulate(q[::-1]) - np.minimum.accumulate(q[::-1]))[::-1][k * tile]
    thick = lambda e, m: e[:, ax] >= alpha * (np.delete(e, ax, axis=1).prod(1) / m) ** (1 / (d - 1))
    ok = thick(e1, k) & thick(e2, t - k)
    if not ok.any(): return 0.0, 0, s
    j = int(np.argmin(np.where(ok, sse, np.inf)))
    return float(abs(m1[j] - m2[j])), int(k[j]), s


def blocks(p, idx, tile, tau, out):
    if len(idx) // tile >= 2 and np.isfinite(tau):
        gain, k, s = max((density_cut(p, idx, ax, tile) for ax in range(p.shape[1])), key=lambda r: r[0])
        if gain > np.log(tau):
            blocks(p, s[:k * tile], tile, tau, out); blocks(p, s[k * tile:], tile, tau, out); return out
    out.append(idx); return out


# ---------------- pair cost ----------------
def contact_gap(lo1, hi1, lo2, hi2):
    ov = np.minimum(hi1, hi2) - np.maximum(lo1, lo2)
    gap = np.linalg.norm(np.maximum(0, -ov), axis=-1); ovp = np.maximum(0, ov)
    on = np.arange(ov.shape[-1]) == np.argmin(ov, axis=-1)[..., None]
    return np.where(on, 1.0, ovp).prod(axis=-1), gap


def powl(lo1, hi1, lo2, hi2, q=8.0, gapf=0.25, ctf=0.05):
    ct, gap = contact_gap(lo1, hi1, lo2, hi2); d = np.shape(lo1)[-1]
    s = np.maximum(np.broadcast_to((hi1 - lo1).prod(-1), ct.shape) * np.broadcast_to((hi2 - lo2).prod(-1), ct.shape), 1e-300) ** (1 / (2 * d))
    l = ct / s ** (d - 1)
    return np.where((gap < gapf * s) & (l > ctf), l, 0.0) ** q


def energy(p, tiles, q):
    lo, hi = Q.boxes(p, tiles); ii, jj = np.tril_indices(len(tiles), -1)
    return float(powl(lo[ii], hi[ii], lo[jj], hi[jj], q).sum())


# ---------------- slab-row family in 3D (2D: qsr.slab_options) ----------------
def _split3(p, srt, ra, ta, t, tile, gamma):
    """tiles per row (rows = chunks along ra of srt, tiles cut along ta): k * (row extent along ra) / (extent along ta) -> gamma"""
    a, b = p[srt, ra], p[srt, ta]; cost = np.full((t + 1, t + 1), np.inf)
    for s in range(t):
        bb = b[s * tile:]; k = np.arange(1, t - s + 1); h = a[(s + k) * tile - 1] - a[s * tile]
        W = np.maximum.accumulate(bb)[tile - 1::tile] - np.minimum.accumulate(bb)[tile - 1::tile]
        cost[s, s + k] = k * np.log(np.maximum(k * h, 1e-300) / (gamma * np.maximum(W, 1e-300))) ** 2
    return tuple(Q._partition(cost, t))


def slab_options3(p, slab, sa, t, c, tile):
    U, rows, out, seen = [], {}, [], set(); ext = np.ptp(p[slab], axis=0)
    ras = [a for a in range(3) if a != sa]; srt = {ra: slab[np.argsort(p[slab, ra], kind='stable')] for ra in ras}

    def row_tiles(ra, start, k):
        if (ra, start, k) not in rows:
            ids = []
            for tl in Q.chunks(p, srt[ra][start * tile:(start + k) * tile], 3 - sa - ra, [1] * k, tile): U.append(tl); ids.append(len(U) - 1)
            rows[(ra, start, k)] = ids
        return rows[(ra, start, k)]

    def add(name, ra, rc):
        ids, st = [], 0
        for k in rc: ids += row_tiles(ra, st, k); st += k
        key = frozenset(np.sort(U[i]).tobytes() for i in ids)
        if key not in seen: seen.add(key); out.append(dict(name=name, ids=ids))

    for ra in ras:
        r0 = max(1, int(round(ext[ra] / c)))
        for r in sorted({r0 - 1, r0, r0 + 1}):
            if 1 <= r <= t:
                for rc in Q.even_capped(t, r): add(f'rows{"xyz"[ra]}{list(rc)}', ra, rc)
        for g in GAMMAS:
            rc = _split3(p, srt[ra], ra, 3 - sa - ra, t, tile, g); add(f'split{"xyz"[ra]}{g}{list(rc)}', ra, rc)
    lo, hi = Q.boxes(p, U); A = np.zeros((len(out), len(U)))
    for k, o in enumerate(out): o['tiles'] = [U[i] for i in o['ids']]; A[k, o['ids']] = 1
    return dict(opts=out, lo=lo, hi=hi, A=A)


# ---------------- QSR inside one block ----------------
def block_qsr(p, idx, tile, q):
    """(tiles, names): slab-row layout of one block, exact for the chain of its slabs under powl-q"""
    t = len(idx) // tile; d = p.shape[1]
    if t == 1: return [idx], ['single']
    ext = np.ptp(p[idx], axis=0); c = (ext.prod() / t) ** (1 / d); sa = int(np.argmax(ext)); K = 2 if d == 2 else 1
    ns = min(t, max(1, int(round(ext[sa] / (K * c))))); counts = [t // ns + (1 if i < t % ns else 0) for i in range(ns)]
    parts = Q.chunks(p, idx, sa, counts, tile)
    slabs = [Q.slab_options(p, s, k, c, tile, True) if d == 2 else slab_options3(p, s, sa, k, c, tile) for s, k in zip(parts, counts)]
    cf = lambda *a: powl(*a, q=q); lin = []
    for s in slabs:
        C = cf(s['lo'][:, None], s['hi'][:, None], s['lo'][None], s['hi'][None]); np.fill_diagonal(C, 0); lin.append(0.5 * ((s['A'] @ C) * s['A']).sum(1))
    f = lin[0].copy(); back = []
    for g in range(1, ns):
        X = slabs[g - 1]['A'] @ cf(slabs[g - 1]['lo'][:, None], slabs[g - 1]['hi'][:, None], slabs[g]['lo'][None], slabs[g]['hi'][None]) @ slabs[g]['A'].T
        T = f[:, None] + X; back.append(T.argmin(0)); f = lin[g] + T.min(0)
    ch = [int(f.argmin())]
    for bk in reversed(back): ch.insert(0, int(bk[ch[0]]))
    return [tl for s, o in zip(slabs, ch) for tl in s['opts'][o]['tiles']], [f'{"xyz"[sa]}:' + s['opts'][o]['name'] for s, o in zip(slabs, ch)]


def hqsr(p, tile, taus=(np.inf, 3.0, 2.0, 1.5), q=8.0):
    n = len(p); assert n % tile == 0; rec = dict(n=n, d=p.shape[1], tile=tile, tiles=n // tile, q=q, runs={}); res = {}
    t0 = time.perf_counter(); T = kd_tiles(p, tile); res['kd'] = T
    rec['runs']['kd'] = dict(energy=energy(p, T, q), seconds=time.perf_counter() - t0)
    for tau in taus:
        t0 = time.perf_counter(); B = blocks(p, np.arange(n), tile, tau, []); T, names = [], []
        for b in B: tl, nm = block_qsr(p, b, tile, q); T += tl; names.append(nm)
        key = f'tau{tau:g}'; res[key] = T
        rec['runs'][key] = dict(energy=energy(p, T, q), blocks=[len(b) // tile for b in B], layouts=names, seconds=time.perf_counter() - t0)
    best = min(rec['runs'], key=lambda k: rec['runs'][k]['energy']); rec['auto'] = best; res['auto'] = res[best]
    return {k: np.concatenate(v) for k, v in res.items()}, rec
