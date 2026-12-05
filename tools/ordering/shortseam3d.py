#!/usr/bin/env python3
"""ShortSeam ordering for 3D locations: the method of shortseam.py one dimension up.

  tiles      cells of a power diagram of nt sites in the data box (convex polyhedra); a location belongs to the site with
             the smallest |location - site|^2 - w
  objective  the largest face shared by two tiles as small as possible, all tiles the same volume: soft-max of the face
             areas + LAM * sum (volume - 1)^2 over sites and weights, analytic gradient, L-BFGS-B down a temperature
             ladder, then Newton on the weights for exactly equal volumes               (site level; no locations involved)
  points     power weights balanced on the real counts, then a transportation LP on the locations nearest to a face:
             exactly b locations per tile                                 (ccvt_nu.balance / exact, as shortseam.py --density)
  order      tiles by the Fiedler vector of the tile adjacency graph (Delaunay edges between tiles), locations inside a
             tile in Morton order
Power diagram: one 4D hull of the lifted sites; the box sides come from mirror sites (every site within MD ideal tile
sides of a side is mirrored in it). Along every edge of a tile on a box side four cells meet (two tiles and their
mirror images), so the triangulation always holds flat tetrahedra there; such a tetrahedron takes the power vertex of
a proper tetrahedron of the same hull facet (the same point). A face between sites i and j is the polygon of the power
vertices of the tetrahedra around the Delaunay edge (i, j); its area is summed from the triangles (face centre,
segment) of its boundary segments, the volume of a cell from the pyramids (site, face).
Starts: layered row lattices (layers along one axis, a 2D row lattice in every layer, three ways of stacking the layers)
over a small grid of layer and row counts, and k-means sites of uniform samples; every start is pushed down the whole
ladder and the one with the smallest largest face is kept.

--density (for locations whose density varies; the 3D counterpart of shortseam.py --density): same model with
    cell volume V_i      ->  mass M_i   = integral of rho over the cell             (rho: locations per tile and unit volume)
    face area A_ij       ->  lam_ij     = integral of rho^(2/3) over the shared face (= the area in local tile sides)
For constant rho both are the default quantities. rho = histogram of the locations on a G^3 grid of the box
(G = (n / 8)^(1/3)), Gaussian-smoothed over 1.5 cells, floored at 2% of the mean, trilinear in between. Integrals by
quadrature: 7 points per triangle (face centre, boundary segment) of a face, 14 points per tetrahedron (site, face
centre, boundary segment) of a cell. Starts follow the density: the tile centroids of two tilings computed on the
locations (a KD-tree with the min-box rule, and the hierarchical slab-row tiling of hqsr.py), and for each the sites of
an equal-count centroidal power diagram started from it; every start is optimized and the one with the smallest
largest lam is kept.

Deterministic; --procs (processes for the starts, threads for the per-location work) does not change the permutation.

usage: shortseam3d.py LOCATIONS.csv OUT.order [--tile 4096] [--density] [--procs N]"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'shortseam_core'))
import common

MD = 3.0                                             # mirror a site in a box side if it is within MD ideal tile sides of it
LAM = 30.0                                           # weight of the volume errors (as in 2D)
TAUS = (0.05, 0.02, 0.01, 0.005)                     # soft-max temperatures (as in 2D)
ITERS = 300                                          # L-BFGS iterations per temperature (as in 2D)


def _bc(idx, val, n):
    """scatter-add (rows of val) by idx into n slots"""
    if val.ndim == 1: return np.bincount(idx, val, n)
    return np.stack([np.bincount(idx, val[:, k], n) for k in range(val.shape[1])], 1)


def diagram(c, w, box):
    """power diagram of the sites c (nt x 3, inside the box [0, box]) with weights w. Returns None if the triangulation is
    degenerate, else: faces (fi, fj: site indices with mirrors, fi real; rr: fj real too), areas A, site distances d,
    cell volumes vol, number of hidden sites; internal arrays for backward()."""
    nt = len(c); S, own, sg = [c], [np.arange(nt)], [np.ones((nt, 3))]
    for k in range(3):
        for m, b2 in ((c[:, k] < MD, 0.0), (c[:, k] > box[k] - MD, 2 * box[k])):
            i = np.where(m)[0]; q = c[i].copy(); q[:, k] = b2 - q[:, k]; s = np.ones((len(i), 3)); s[:, k] = -1
            S.append(q); own.append(i); sg.append(s)
    S = np.concatenate(S); own = np.concatenate(own); sg = np.concatenate(sg); ws = w[own]; ns = len(S); lift = (S ** 2).sum(1) - ws
    try: hull = ConvexHull(np.c_[S, lift], qhull_options='Qt')
    except Exception: return None
    low = hull.equations[:, 3] < -1e-9; T = np.sort(hull.simplices[low], 1); ntet = len(T)   # lower hull = regular triangulation
    if not ntet: return None
    M = 2 * (S[T[:, 1:]] - S[T[:, :1]]); r = lift[T[:, 1:]] - lift[T[:, :1]]; flat = np.abs(np.linalg.det(M)) < 1e-9; rep = np.arange(ntet)
    if flat.any():                                                                # a flat tetrahedron takes the vertex of a proper one of its facet
        _, grp = np.unique(hull.equations[low], axis=0, return_inverse=True); grp = grp.ravel(); o = np.lexsort((flat, grp))
        first = o[np.r_[True, grp[o][1:] != grp[o][:-1]]]; rep = first[grp]       # first[g] = a proper tetrahedron of group g if it has one
        if flat[rep].any(): return None
        M = np.where(flat[:, None, None], np.eye(3), M)
    V = np.linalg.solve(M, r[..., None])[..., 0][rep]                             # power vertices
    tri = np.concatenate([T[:, [1, 2, 3]], T[:, [0, 2, 3]], T[:, [0, 1, 3]], T[:, [0, 1, 2]]]); fid = np.tile(np.arange(ntet), 4)
    key = (tri[:, 0] * ns + tri[:, 1]) * ns + tri[:, 2]; o = np.argsort(key, kind='stable'); key = key[o]
    k = np.where(key[1:] == key[:-1])[0]; t3 = tri[o[k]]; f1 = fid[o[k]]; f2 = fid[o[k + 1]]     # triangle shared by two tetrahedra = a segment
    ei = np.r_[t3[:, 0], t3[:, 0], t3[:, 1]]; ej = np.r_[t3[:, 1], t3[:, 2], t3[:, 2]]; g1 = np.tile(f1, 3); g2 = np.tile(f2, 3)
    keep = (ei < nt) & ((ej < nt) | (own[ej] == ei)); ei, ej, g1, g2 = ei[keep], ej[keep], g1[keep], g2[keep]     # real-real, real-own mirror (box side)
    uq, fe = np.unique(ei * ns + ej, return_inverse=True); nf = len(uq); fi, fj = uq // ns, uq % ns
    a, b = V[g1], V[g2]; sl = np.sqrt(((b - a) ** 2).sum(1)); ls = np.bincount(fe, sl, nf)                # face centre = centroid of its boundary:
    c0 = np.where((ls > 1e-12)[:, None], _bc(fe, (a + b) * (0.5 * sl)[:, None], nf) / np.maximum(ls, 1e-12)[:, None],  # segments of zero length (flat
                  _bc(fe, a + b, nf) / (2 * np.bincount(fe, minlength=nf))[:, None])                        # tetrahedra) do not move it
    u, v = a - c0[fe], b - c0[fe]; cr = np.cross(u, v); nr = np.sqrt((cr ** 2).sum(1)); A = np.bincount(fe, 0.5 * nr, nf)
    dS = S[fj] - S[fi]; d = np.sqrt((dS ** 2).sum(1)); hi = (d * d + ws[fi] - ws[fj]) / (2 * d); hj = d - hi; rr = fj < nt
    vol = np.bincount(fi, A * hi / 3, nt) + np.bincount(fj[rr], A[rr] * hj[rr] / 3, nt)
    return dict(fi=fi, fj=fj, rr=rr, A=A, d=d, vol=vol, sl=sl, ls=ls, hidden=nt - len(np.unique(T[T < nt])),
                _=(nt, ns, own, sg, S, ws, T, M, V, rep[g1], rep[g2], fe, u, v, cr, nr, dS, hi, hj))


def backward(D, gA_rr, gvol):
    """gradient wrt (c, w) of Phi given dPhi/dA on the real-real faces (in D order) and dPhi/dvol"""
    nt, ns, own, sg, S, ws, T, M, V, g1, g2, fe, u, v, cr, nr, dS, hi, hj = D['_']; fi, fj, rr, A, d = D['fi'], D['fj'], D['rr'], D['A'], D['d']
    gA = np.zeros(len(A)); gA[rr] += gA_rr; gi = gvol[fi]; gj = np.where(rr, gvol[np.minimum(fj, nt - 1)], 0.0)
    gA += (gi * hi + gj * hj) / 3                                                 # vol_side += A h_side / 3
    gS, gW = grad_h(D, gi * A / 3, gj * A / 3)
    mh = cr / np.maximum(nr, 1e-300)[:, None]; gt = 0.5 * gA[fe][:, None]         # triangle area = |u x v| / 2
    return grad_v(D, _bc(g1, gt * np.cross(v, mh), len(T)) + _bc(g2, gt * np.cross(mh, u), len(T)), gS, gW)


def grad_h(D, ci, cj):
    """gradient wrt the sites with mirrors (gS, gW) through the distances of the two sites from a face, given
    ci = dPhi/dh_i and cj = dPhi/dh_j per face (cj zero on the box-side faces)"""
    nt, ns, own, sg, S, ws, T, M, V, g1, g2, fe, u, v, cr, nr, dS, hi, hj = D['_']; fi, fj, d = D['fi'], D['fj'], D['d']
    n = dS / d[:, None]; dw = (ws[fi] - ws[fj]) / (2 * d * d)                     # dh_i/dd = 1/2 - dw, dh_j/dd = 1/2 + dw
    q = (ci * (0.5 - dw) + cj * (0.5 + dw))[:, None] * n; k = (ci - cj) / (2 * d)
    return _bc(fj, q, ns) - _bc(fi, q, ns), _bc(fi, k, ns) - _bc(fj, k, ns)


def grad_v(D, GV, gS, gW):
    """adds the gradient through the power vertices (GV = dPhi/dV per tetrahedron) and maps mirrors to their sites"""
    nt, ns, own, sg, S, ws, T, M, V, g1, g2, fe, u, v, cr, nr, dS, hi, hj = D['_']
    U = np.linalg.solve(np.transpose(M, (0, 2, 1)), GV[..., None])[..., 0]; us = U.sum(1)
    gS = gS + _bc(T[:, 0], 2 * (V - S[T[:, 0]]) * us[:, None], ns); gW = gW + _bc(T[:, 0], us, ns)
    for k in range(3):
        gS += _bc(T[:, k + 1], 2 * (S[T[:, k + 1]] - V) * U[:, k:k + 1], ns); gW -= _bc(T[:, k + 1], U[:, k], ns)
    return _bc(own, gS * sg, nt), _bc(own, gW, nt)


def lap(D, nt):
    """dvol/dw (symmetric Laplacian; raising w_i grows cell i)"""
    m = D['rr']; g = D['A'][m] / (2 * D['d'][m]); Lp = np.zeros((nt, nt))
    np.add.at(Lp, (D['fi'][m], D['fj'][m]), -g); np.add.at(Lp, (D['fj'][m], D['fi'][m]), -g); Lp[np.diag_indices(nt)] = -Lp.sum(1)
    return Lp


def gsolve(Lp, rhs):
    n = len(rhs); x = np.linalg.solve(Lp + np.ones((n, n)) / n, rhs - rhs.mean()); return x - x.mean()


def equalise(c, w, box, tol=1e-9, iters=20):
    """Newton on the weights: every cell volume -> 1 (site units), sites fixed. Returns w, diagram (None on failure)"""
    nt = len(c)
    for _ in range(iters):
        D = diagram(c, w, box)
        if D is None or D['hidden'] or not np.isfinite(D['vol']).all(): return w, None
        err = D['vol'] - 1.0
        if np.abs(err).max() < tol: return w, D
        dw = gsolve(lap(D, nt), -err)
        if np.abs(dw).max() > 0.25: dw *= 0.25 / np.abs(dw).max()
        w = w + dw
    D = diagram(c, w, box)
    return w, (D if D is not None and not D['hidden'] and np.abs(D['vol'] - 1).max() < 1e-6 else None)


def penalty(x, nt, box, tau):
    """soft-max of the shared face areas + LAM * sum (vol - 1)^2 over (c, w)"""
    D = diagram(x[:3 * nt].reshape(nt, 3), x[3 * nt:], box)
    if D is None or not D['rr'].any() or not (np.isfinite(D['A']).all() and np.isfinite(D['vol']).all()): return 1e3, np.zeros_like(x)
    A = D['A'][D['rr']]; z = A / tau; mx = z.max(); e = np.exp(z - mx); s = e.sum(); ev = D['vol'] - 1.0
    f = tau * (mx + np.log(s)) + LAM * (ev ** 2).sum() + 50.0 * D['hidden']
    gc, gw = backward(D, e / s, 2 * LAM * ev)
    return f, np.r_[gc.ravel(), gw]


def summary(D):
    A = np.sort(D['A'][D['rr']]); nt = len(D['vol'])
    return dict(amax=float(A[-1]), top10=float(A[-10:].mean()), faces=int((A > 1e-6).sum()), neighbours=float(2 * (A > 1e-6).sum() / nt))


def optimise(args):
    c0, box = np.asarray(args[0], float), np.asarray(args[1], float); taus = args[2] if len(args) > 2 else TAUS; its = args[3] if len(args) > 3 else ITERS
    nt = len(c0); x = np.r_[c0.ravel(), np.zeros(nt)]; eps = 1e-3; t0 = time.perf_counter()
    bnds = [(eps, box[k] - eps) for _ in range(nt) for k in range(3)] + [(None, None)] * nt
    for tau in taus:
        x = minimize(penalty, x, args=(nt, box, tau), jac=True, method='L-BFGS-B', bounds=bnds, options=dict(maxiter=its, maxcor=30, ftol=1e-13, gtol=1e-10)).x
    c = x[:3 * nt].reshape(nt, 3); w, D = equalise(c, x[3 * nt:], box)
    if D is None: w, D = equalise(c, np.zeros(nt), box, iters=40)
    if D is None: return dict(c=c, w=w, amax=9.9, top10=9.9, ok=False, seconds=time.perf_counter() - t0)
    return dict(c=c, w=w, ok=True, seconds=time.perf_counter() - t0, **summary(D))


# ---------------- starts ----------------
def _split(n, R):
    """n into R near-even counts, the larger ones spread out (position i takes count (i * step) mod R of the sorted list, as
    the 2D row lattice with step 7; another step where 7 divides R)"""
    import math
    ks = [n // R + (1 if i < n % R else 0) for i in range(R)]; step = next(s for s in (7, 5, 3, 11, 13, 1) if math.gcd(s, R) == 1)
    return [ks[(i * step) % R] for i in range(R)]


def _rows(n, wx, wy, R):
    """n sites in R rows in the rectangle wx x wy (near-even counts, the longer rows spread out), alternate rows half offset"""
    R = max(1, min(R, n)); ks = _split(n, R); out = []
    for r, k in enumerate(ks):
        off = 0.25 if r % 2 == 0 else 0.75; out += [((i + off) * wx / k, (r + 0.5) * wy / R) for i in range(k)]
    return np.array(out)


def layered(nt, box, axis, L, dR, stack):
    """nt sites in L layers along `axis`; every layer is a row lattice with the hexagonal row count + dR;
    stack: 'A' all layers alike, 'M' odd layers mirrored along the rows, 'T' odd layers with the rows along the other axis"""
    p, q = [k for k in range(3) if k != axis]; ks = _split(nt, L); out = []
    for l, k in enumerate(ks):
        tr = stack == 'T' and l % 2 == 1; wx, wy = (box[q], box[p]) if tr else (box[p], box[q])
        xy = _rows(k, wx, wy, int(round(np.sqrt(k * wy / wx * 2 / np.sqrt(3)))) + dR)
        if tr: xy = xy[:, ::-1]
        if stack == 'M' and l % 2 == 1: xy = np.c_[box[p] - xy[:, 0], xy[:, 1]]
        s = np.empty((k, 3)); s[:, p], s[:, q], s[:, axis] = xy[:, 0], xy[:, 1], (l + 0.5) * box[axis] / L; out.append(s)
    return np.concatenate(out)


def starts(nt, box, kmeans=8):
    """(name, sites): layered lattices over layer counts (layer thickness 0.85 .. 1.5 ideal sides), row counts and stackings, along
    every axis (one axis if the box is a cube within 5%); k-means sites of uniform samples. A tiny deterministic jitter
    removes the exact symmetries of the lattices."""
    out = []; cube = np.ptp(box) < 0.05 * box.mean()
    for axis in ((2,) if cube else (0, 1, 2)):
        for L in range(max(1, int(np.floor(box[axis] / 1.5))), int(np.ceil(box[axis] / 0.85)) + 1):
            if L > nt: continue
            for dR in (-1, 0, 1):
                for stack in 'AMT':
                    out.append((f'lay{"xyz"[axis]} L{L} R{dR:+d} {stack}', layered(nt, box, axis, L, dR, stack)))
    from scipy.cluster.vq import kmeans2
    for s in range(kmeans):
        rng = np.random.default_rng(s); out.append((f'kmeans{s}', kmeans2(rng.uniform(0, 1, (200 * nt, 3)) * box, nt, iter=30, minit='++', seed=s)[0]))
    seen, uniq = set(), []
    for k, (nm, c) in enumerate(out):
        key = np.round(c, 9).tobytes()
        if key in seen: continue
        seen.add(key); c = c + 1e-4 * np.random.default_rng(1000 + k).standard_normal(c.shape); uniq.append((nm, np.clip(c, 0.01, box - 0.01)))
    return uniq


def site_search(nt, box, procs=None, names=None, iters=ITERS, log=None):
    """every start down the whole ladder; returns best index, starts, results"""
    from multiprocessing import Pool
    st = starts(nt, box)
    if names: st = [s for s in st if s[0] in names]
    procs = min(len(st), procs or max(1, os.cpu_count() // 2))
    with Pool(procs) as pool: res = pool.map(optimise, [(c, box, TAUS, iters) for _, c in st], chunksize=1)
    best = min(range(len(st)), key=lambda k: (not res[k]['ok'], round(res[k]['amax'], 6), round(res[k]['top10'], 6), k))
    if log:
        for k in sorted(range(len(st)), key=lambda k: res[k]['amax']): log(f'  {st[k][0]:18s} amax {res[k]["amax"]:.4f} top10 {res[k]["top10"]:.4f} {res[k]["seconds"]:.0f} s')
    return best, st, res


# ---------------- points and order ----------------
def assign(p, cs, ws, lo, s0, tile, threads=1):
    """exactly `tile` locations per tile: weights balanced on the real counts, then the transportation LP (ccvt_nu)"""
    import ccvt_nu
    ccvt_nu.THREADS = threads; c = lo + cs * s0
    w, err, _ = ccvt_nu.balance(p, c, ws * s0 ** 2, tile, iters=40, tol=2)
    return ccvt_nu.exact(p, c, w, tile), err


def morton3(p, bits=20):
    lo, hi = p.min(0), p.max(0); u = np.clip(((p - lo) / np.maximum(hi - lo, 1e-300) * ((1 << bits) - 1)).astype(np.uint64), 0, (1 << bits) - 1); key = np.zeros(len(p), np.uint64)
    for b in range(bits):
        for k in range(3): key |= ((u[:, k] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + k)
    return key


def tile_order(p, lab, nt):
    """tiles sorted by the Fiedler vector of the tile adjacency graph (edge weight = number of Delaunay edges between the two
    tiles); tiles first numbered in Morton order of their centroids, which fixes the sign of the vector and breaks ties"""
    from scipy.spatial import Delaunay
    cen = np.stack([np.bincount(lab, p[:, k], nt) for k in range(3)], 1) / np.bincount(lab, minlength=nt)[:, None]
    base = np.argsort(morton3(np.r_[cen, p.min(0)[None], p.max(0)[None]])[:nt], kind='stable'); rank = np.empty(nt, int); rank[base] = np.arange(nt); h = rank[lab]
    ptr, nbr = Delaunay(p).vertex_neighbor_vertices; i = np.repeat(np.arange(len(p)), np.diff(ptr)); e = i < nbr
    a, b = h[i[e]], h[nbr[e]]; x = a != b
    W = np.bincount(a[x] * nt + b[x], minlength=nt * nt).reshape(nt, nt).astype(float); W = W + W.T
    v = np.linalg.eigh(np.diag(W.sum(1)) - W)[1][:, 1]
    if v[0] > 0: v = -v
    return base[np.argsort(v, kind='stable')]


def order_from_tiles(p, lab, tord):
    pos = np.empty(len(tord), int); pos[tord] = np.arange(len(tord))
    return np.lexsort((morton3(p), pos[lab]))

def _check(p, tile):
    if p.shape[1] != 3: raise SystemExit('shortseam3d.py handles 3D locations only (2D: shortseam.py)')
    if len(p) % tile: raise SystemExit(f'{len(p)} locations is not a multiple of the tile size {tile}')


def shortseam3d(p, tile, procs=None, names=None, iters=ITERS, log=print):
    n = len(p); _check(p, tile); nt = n // tile
    t0 = time.perf_counter(); lo, hi = p.min(0), p.max(0); s0 = ((hi - lo).prod() / nt) ** (1 / 3); box = (hi - lo) / s0
    best, st, res = site_search(nt, box, procs, names, iters, log); win = res[best]; t1 = time.perf_counter()
    lab, err = assign(p, win['c'], win['w'], lo, s0, tile, threads=procs or 8); t2 = time.perf_counter()
    order = order_from_tiles(p, lab, tile_order(p, lab, nt)); t3 = time.perf_counter()
    assert np.array_equal(np.sort(order), np.arange(n)) and (np.bincount(lab, minlength=nt) == tile).all()
    rec = dict(n=n, tile=tile, tiles=nt, density=False, box=box.tolist(), start=st[best][0], site_amax=win['amax'], site_top10=win['top10'], neighbours=win['neighbours'],
               count_error_before_lp=err, sites=(lo + win['c'] * s0).tolist(), weights=(win['w'] * s0 ** 2).tolist(),
               starts=[dict(name=s[0], amax=r['amax'], top10=r['top10'], ok=r['ok'], seconds=r['seconds']) for s, r in zip(st, res)],
               seconds=dict(sites=t1 - t0, points=t2 - t1, order=t3 - t2, total=t3 - t0))
    return order, lab, rec


# ---------------- density: quadrature, masses and weighted faces ----------------
ITERS_RHO = 200                                      # L-BFGS iterations per temperature with --density (as mmi_rho.py)
# triangle rule, degree 5 (7 points): barycentric weights of (face centre, a, b) are (1 - s - t, s, t)
_a1, _a2 = (6 - np.sqrt(15)) / 21, (6 + np.sqrt(15)) / 21
_TS = np.array([1 / 3, _a1, 1 - 2 * _a1, _a1, _a2, 1 - 2 * _a2, _a2]); _TT = np.array([1 / 3, _a1, _a1, 1 - 2 * _a1, _a2, _a2, 1 - 2 * _a2])
_TW = np.array([9 / 40] + [(155 - np.sqrt(15)) / 1200] * 3 + [(155 + np.sqrt(15)) / 1200] * 3)
# tetrahedron rule, degree 5 (14 points): barycentric weights of (site, face centre, a, b) are (1 - q0 - q1 - q2, q0, q1, q2)
def _tet_rule():
    pts, wts = [], []
    for a, w in ((0.31088591926330060980, 0.11268792571801585080), (0.09273525031089122640, 0.07349304311636194954)):
        for k in range(4): b = [a] * 4; b[k] = 1 - 3 * a; pts.append(b); wts.append(w)
    a = 0.04550370412564964949
    for i in range(4):
        for j in range(i + 1, 4): b = [0.5 - a] * 4; b[i] = b[j] = a; pts.append(b); wts.append(0.04254602077708146644)
    return np.array(pts), np.array(wts)
_QB, _QW = _tet_rule(); _Q0, _Q1, _Q2 = _QB[:, 1], _QB[:, 2], _QB[:, 3]


class Density:
    def __init__(self, p, tile, box, lo, s0, per_cell=8.0, sigma=1.5, floor=0.02):
        n = len(p); G = max(8, int(round((n / per_cell) ** (1 / 3)))); u = (p - lo) / s0
        H = np.histogramdd(u, bins=G, range=[(0.0, b) for b in box])[0]
        r = gaussian_filter(H, sigma, mode='nearest'); r = np.maximum(r, floor * r.mean())
        self.r = r * (n / tile / (r.sum() * box.prod() / G ** 3)); self.G = G; self.box = np.asarray(box, float)      # integral over the box = number of tiles

    def __call__(self, x):
        """rho and its gradient at points x (..., 3): trilinear between the cell centres, constant beyond the outer centres"""
        G, r = self.G, self.r; raw = x / self.box * G - 0.5; g = np.clip(raw, 0, G - 1 - 1e-9); i = g.astype(int); f = g - i; ins = (raw > 0) & (raw < G - 1 - 1e-9)
        i0, i1, i2 = i[..., 0], i[..., 1], i[..., 2]; f0, f1, f2 = f[..., 0], f[..., 1], f[..., 2]
        c = [[[r[i0 + a, i1 + b, i2 + cc] for cc in (0, 1)] for b in (0, 1)] for a in (0, 1)]
        w0, w1, w2 = (1 - f0, f0), (1 - f1, f1), (1 - f2, f2)
        v = sum(w0[a] * w1[b] * w2[cc] * c[a][b][cc] for a in (0, 1) for b in (0, 1) for cc in (0, 1))
        d0 = sum(w1[b] * w2[cc] * (c[1][b][cc] - c[0][b][cc]) for b in (0, 1) for cc in (0, 1)) * (G / self.box[0])
        d1 = sum(w0[a] * w2[cc] * (c[a][1][cc] - c[a][0][cc]) for a in (0, 1) for cc in (0, 1)) * (G / self.box[1])
        d2 = sum(w0[a] * w1[b] * (c[a][b][1] - c[a][b][0]) for a in (0, 1) for b in (0, 1)) * (G / self.box[2])
        return v, np.stack([d0, d1, d2], -1) * ins


def evaluate(c, w, box, rho):
    """masses, weighted faces (all faces of the diagram; use D['rr'] for the shared ones) and what the gradient needs"""
    D = diagram(c, w, box)
    if D is None: return None
    nt, ns, own, sg, S, ws, T, M, V, g1, g2, fe, u, v, cr, nr, dS, hi, hj = D['_']; fi, fj, rr = D['fi'], D['fj'], D['rr']; nf = len(fi)
    a = V[g1]; b = V[g2]; c0 = a - u; t = 0.5 * nr
    X = c0[:, None, :] + _TS[None, :, None] * u[:, None, :] + _TT[None, :, None] * v[:, None, :]; r, gr = rho(X)
    r13 = np.cbrt(r); R = (r13 * r13 * _TW).sum(1); lam = np.bincount(fe, t * R, nf); rbar = np.bincount(fe, t * (r * _TW).sum(1), nf)
    mass = np.zeros(nt); sides = []
    for side, h_, km in ((fi, hi, np.ones(len(fe), bool)), (fj, hj, rr[fe])):
        e = fe[km]; si = side[e]; s_ = S[si]; e1, e2, e3 = c0[km] - s_, a[km] - s_, b[km] - s_
        Y = s_[:, None, :] + _Q0[None, :, None] * e1[:, None, :] + _Q1[None, :, None] * e2[:, None, :] + _Q2[None, :, None] * e3[:, None, :]
        ry, gy = rho(Y); P = (ry * _QW).sum(1); mass += np.bincount(si, t[km] * h_[e] / 3 * P, nt); sides.append((km, e, si, P, gy))
    return dict(D=D, lam=lam, mass=mass, rbar=rbar, t=t, R=R, r13=r13, gr=gr, sides=sides)


def gradient(Ev, g_lam, g_mass):
    """gradient wrt (c, w) given dPhi/d lam (all faces; zero outside the shared ones) and dPhi/d mass (nt)"""
    D = Ev['D']; nt, ns, own, sg, S, ws, T, M, V, g1, g2, fe, u, v, cr, nr, dS, hi, hj = D['_']; nf = len(D['fi']); t = Ev['t']
    Gt = g_lam[fe] * Ev['R']                                                       # dPhi / d(triangle area)
    GX = (g_lam[fe] * t)[:, None, None] * (_TW[None, :, None] * (2 / 3) * Ev['gr'] / Ev['r13'][..., None])   # rho^(2/3) varies over the triangle
    Ga = (GX * _TS[None, :, None]).sum(1); Gb = (GX * _TT[None, :, None]).sum(1); Gc = GX.sum(1) - Ga - Gb
    gS = np.zeros_like(S); ch = []
    for (km, e, si, P, gy), h_ in zip(Ev['sides'], (hi, hj)):
        gm = g_mass[si]; Gt[km] += gm * h_[e] / 3 * P; ch.append(np.bincount(e, gm * t[km] / 3 * P, nf))     # dPhi/dh per face
        GY = (gm * t[km] * h_[e] / 3)[:, None, None] * (_QW[None, :, None] * gy)                           # rho varies inside the tetrahedron
        y0 = (GY * _Q0[None, :, None]).sum(1); y1 = (GY * _Q1[None, :, None]).sum(1); y2 = (GY * _Q2[None, :, None]).sum(1)
        gS += _bc(si, GY.sum(1) - y0 - y1 - y2, ns); Gc[km] += y0; Ga[km] += y1; Gb[km] += y2
    mh = cr / np.maximum(nr, 1e-300)[:, None]; du = 0.5 * np.cross(v, mh); dv = 0.5 * np.cross(mh, u)        # d(area)/du, /dv; u = a - c0, v = b - c0
    Ga += Gt[:, None] * du; Gb += Gt[:, None] * dv; Gc -= Gt[:, None] * (du + dv)
    sl, ls = D['sl'], D['ls']; G = np.where((ls > 1e-12)[:, None], _bc(fe, Gc, nf) / np.maximum(ls, 1e-12)[:, None], 0.0)[fe]   # face centre = centroid of the boundary
    eh = (V[g2] - V[g1]) / np.maximum(sl, 1e-12)[:, None] * (sl > 1e-12)[:, None]; pr = ((0.5 * (V[g1] + V[g2]) - (V[g1] - u)) * G).sum(1)[:, None]
    Ga += 0.5 * sl[:, None] * G - eh * pr; Gb += 0.5 * sl[:, None] * G + eh * pr
    hS, hW = grad_h(D, ch[0], ch[1])
    return grad_v(D, _bc(g1, Ga, len(T)) + _bc(g2, Gb, len(T)), gS + hS, hW)


def penalty_rho(x, nt, box, tau, rho):
    Ev = evaluate(x[:3 * nt].reshape(nt, 3), x[3 * nt:], box, rho)
    if Ev is None or not Ev['D']['rr'].any() or not (np.isfinite(Ev['lam']).all() and np.isfinite(Ev['mass']).all()): return 1e3, np.zeros_like(x)
    rr = Ev['D']['rr']; lam = Ev['lam'][rr]; z = lam / tau; mx = z.max(); e = np.exp(z - mx); s = e.sum(); em = Ev['mass'] - 1.0
    f = tau * (mx + np.log(s)) + LAM * (em ** 2).sum() + 50.0 * Ev['D']['hidden']
    g_lam = np.zeros(len(Ev['lam'])); g_lam[rr] = e / s
    gc, gw = gradient(Ev, g_lam, 2 * LAM * em)
    return f, np.r_[gc.ravel(), gw]


def equalise_rho(c, w, box, rho, tol=1e-6, iters=40):
    """Newton on the weights: every cell mass -> 1"""
    nt = len(c)
    for _ in range(iters):
        Ev = evaluate(c, w, box, rho)
        if Ev is None or Ev['D']['hidden'] or not np.isfinite(Ev['mass']).all(): return w, None
        err = Ev['mass'] - 1.0
        if np.abs(err).max() < tol: return w, Ev
        D = Ev['D']; m = D['rr']; g = Ev['rbar'][m] / (2 * D['d'][m]); Lp = np.zeros((nt, nt))
        np.add.at(Lp, (D['fi'][m], D['fj'][m]), -g); np.add.at(Lp, (D['fj'][m], D['fi'][m]), -g); Lp[np.diag_indices(nt)] = -Lp.sum(1)
        dw = gsolve(Lp, -err); lim = 0.25 * (D['d'][m] ** 2).min()
        if np.abs(dw).max() > lim: dw *= lim / np.abs(dw).max()
        w = w + dw
    Ev = evaluate(c, w, box, rho)
    return w, (Ev if Ev is not None and not Ev['D']['hidden'] and np.abs(Ev['mass'] - 1).max() < 1e-3 else None)


def _lmax(Ev): return float(Ev['lam'][Ev['D']['rr']].max())


def optimise_rho(args):
    """site level from start sites c0 (site units): returns sites, weights, largest lam before / after"""
    c0, box, rho, its = args; nt = len(c0); t0 = time.perf_counter(); eps = 1e-3
    c = np.clip(c0, eps, box - eps); w, Ev = equalise_rho(c, np.zeros(nt), box, rho); start = _lmax(Ev) if Ev is not None else float('nan')
    x = np.r_[c.ravel(), w if Ev is not None else np.zeros(nt)]; bnds = [(eps, box[k] - eps) for _ in range(nt) for k in range(3)] + [(None, None)] * nt
    for tau in TAUS:
        x = minimize(penalty_rho, x, args=(nt, box, tau, rho), jac=True, method='L-BFGS-B', bounds=bnds, options=dict(maxiter=its, maxcor=30, ftol=1e-13, gtol=1e-10)).x
    c = x[:3 * nt].reshape(nt, 3); w, Ev = equalise_rho(c, x[3 * nt:], box, rho); exact = Ev is not None
    if Ev is None: w = x[3 * nt:]; Ev = evaluate(c, w, box, rho)                   # masses only approximately equal; the point level fixes the counts
    if Ev is None: return dict(c=c, w=w, ok=False, lmax=9.9, start=start, seconds=time.perf_counter() - t0)
    lam = np.sort(Ev['lam'][Ev['D']['rr']])
    return dict(c=c, w=w, ok=True, lmax=float(lam[-1]), top10=float(lam[-10:].mean()), start=start, mass_error=float(np.abs(Ev['mass'] - 1).max()), masses_equalised=exact,
                neighbours=float(2 * (lam > 1e-6).sum() / nt), seconds=time.perf_counter() - t0)


# ---------------- density: starts ----------------
def centroids(p, lab, nt):
    return np.stack([np.bincount(lab, p[:, k], nt) for k in range(3)], 1) / np.maximum(np.bincount(lab, minlength=nt), 1)[:, None]


def ccvt(p, tile, c0, lloyd=40, seed=0):
    """equal-count centroidal power diagram on the locations (capacity-constrained Lloyd from the sites c0; ccvt_nu.balance)"""
    import ccvt_nu
    n = len(p); nt = n // tile; sub = max(1, n // 120000); s = p[np.random.default_rng(seed).permutation(n)[:n // sub]]; c = c0.copy(); w = np.zeros(nt)
    for it in range(lloyd):
        w, err, a = ccvt_nu.balance(s, c, w, len(s) / nt, iters=30 if it == 0 else 4, tol=max(2, 0.01 * len(s) / nt))
        cn = centroids(s, a, nt); c = np.where((np.bincount(a, minlength=nt) > 0)[:, None], cn, c)
    return c


def start_sites(p, tile, names):
    """(name, sites in the coordinates of p)"""
    import hqsr
    n = len(p); nt = n // tile; out = []; lab = np.empty(n, int)
    def cen(tiles):
        for k, t in enumerate(tiles): lab[t] = k
        return centroids(p, lab, nt)
    base = {}
    if any(s.startswith('kd') for s in names): base['kd'] = cen(hqsr.kd_tiles(p, tile))
    if any(s.startswith('hq') for s in names): o = hqsr.hqsr(p, tile)[0]['auto']; base['hq'] = cen([o[i:i + tile] for i in range(0, n, tile)])
    for s in names:
        b = base[s.split('-')[0]]; out.append((s, ccvt(p, tile, b) if s.endswith('-cvt') else b))
    return out


def shortseam3d_density(p, tile, procs=None, names=('kd', 'hq', 'kd-cvt', 'hq-cvt'), iters=ITERS_RHO, log=print):
    from multiprocessing import Pool
    n = len(p); _check(p, tile); nt = n // tile; procs = procs or 12
    t0 = time.perf_counter(); lo, hi = p.min(0), p.max(0); s0 = ((hi - lo).prod() / nt) ** (1 / 3); box = (hi - lo) / s0
    rho = Density(p, tile, box, lo, s0); st = start_sites(p, tile, names); ta = time.perf_counter()
    with Pool(min(procs, len(st))) as pool: res = pool.map(optimise_rho, [((c - lo) / s0, box, rho, iters) for _, c in st], chunksize=1)
    for (nm, _), r in zip(st, res): log(f'  {nm:8s} lam_max {r["start"]:.4f} -> {r["lmax"]:.4f}  mass error {r.get("mass_error", float("nan")):.1e}  {r["seconds"]:.0f} s')
    order_k = sorted(range(len(st)), key=lambda k: (not res[k]['ok'], round(res[k]['lmax'], 6), k)); t1 = time.perf_counter(); lab = None
    for k in order_k:                                                              # the best start whose counts can be met
        if not res[k]['ok']: continue
        try: lab, err = assign(p, res[k]['c'], res[k]['w'], lo, s0, tile, threads=procs); best = k; break
        except RuntimeError as e: log(f'  {st[k][0]}: point level failed ({e})')
    if lab is None: raise SystemExit('no start could be assigned')
    t2 = time.perf_counter(); order = order_from_tiles(p, lab, tile_order(p, lab, nt)); t3 = time.perf_counter()
    assert np.array_equal(np.sort(order), np.arange(n)) and (np.bincount(lab, minlength=nt) == tile).all()
    win = res[best]
    rec = dict(n=n, tile=tile, tiles=nt, density=True, box=box.tolist(), density_grid=rho.G, start=st[best][0], site_lam_max=win['lmax'], site_lam_max_start=win['start'],
               site_mass_error=win['mass_error'], neighbours=win['neighbours'], count_error_before_lp=err, sites=(lo + win['c'] * s0).tolist(), weights=(win['w'] * s0 ** 2).tolist(),
               starts=[dict(name=s[0], lam_max_start=r['start'], lam_max=r['lmax'], ok=r['ok'], seconds=r['seconds']) for s, r in zip(st, res)],
               seconds=dict(starts=ta - t0, sites=t1 - ta, points=t2 - t1, order=t3 - t2, total=t3 - t0))
    return order, lab, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('locations'); ap.add_argument('out')
    ap.add_argument('--tile', type=int, default=4096); ap.add_argument('--density', action='store_true'); ap.add_argument('--procs', type=int, default=None)
    a = ap.parse_args()
    p = common.read_locations(a.locations)
    order, _, rec = (shortseam3d_density if a.density else shortseam3d)(p, a.tile, a.procs, log=lambda s: print(s, file=sys.stderr, flush=True))
    common.write_order(a.out, order, p, a.tile, 'shortseam3d' + (' density' if a.density else ''), extra=[f'start {rec["start"]}'])
    print(json.dumps({k: v for k, v in rec.items() if k not in ('starts', 'sites', 'weights')}, default=float))


if __name__ == '__main__':
    main()
