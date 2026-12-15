#!/usr/bin/env python3
"""ShortSeam ordering for 2D locations: equal-count tiles whose longest shared boundary (seam) is as short as possible.

Tiles are the cells of a power diagram (convex polygons). Site level (no locations involved): at most twelve
integer start designs (a ring of thin wall tiles plus hexagonal rows inside) are each optimized over sites and
weights, minimizing a soft-max of all seam lengths with equal tile areas, through a temperature ladder; tiles left
with too few neighbours get one edge swap between temperatures; the design with the shortest longest seam wins.
Point level: Newton steps on the power weights with the real counts, then a transportation LP on a narrow band of
boundary locations gives exactly b locations per tile. Deterministic.

Tile order (only the order of whole tiles changes; the tiles and all initial tile ranks stay the same):
  greedy (default)    greedy elimination order on tile-pair ranks predicted from centroid distances (coordinates only)
  spectral            tiles sorted by the Fiedler vector of the tile adjacency graph (Delaunay edges between tiles)
  hilbert             Hilbert order of tile centroids
Locations inside a tile follow Hilbert order. The triangulation for the spectral order depends on the locations only
and is computed in a process of its own while the tiles are made.

The algorithm is in shortseam_core/ (research name MMI: mmi_v2.py = start designs and edge swaps, mmi.py = power
diagram, objective, optimizer and point assignment, ccvt.py = helpers); the default output is that of the research code.

--density (for locations whose density varies; off by default, so the default output is unchanged): the site level
measures every tile by the integral of the point density over it (mass 1 per tile) instead of its area, and every seam
by the integral of sqrt(density) along it instead of its length (mmi_rho.py; same power diagram, soft-max objective,
temperature ladder and optimizer; equal to the default quantities for constant density). The integer start designs
assume uniform density, so the site level is started from two sets of sites, both taken from a subsample of about
120k locations: the sites of an equal-count centroidal power diagram of the subsample (ccvt_nu.py), and the centroids
of the subsample in the tiles of the default ShortSeam site search on density-equalized coordinates (warp.py). Both
are optimized (one process each) and the one with the shorter longest seam at site level is kept; only that one goes
through the point level. A start that fails is skipped; so is a start whose balancing leaves a count error above GUARD
of the tile size (its tiles after the assignment would not be the ones the site level designed), unless no other
start is left. The start that is done first begins its point level in a further process while the other one is still
running; the result is used if that start is the one kept, and the process is stopped otherwise (same permutation
either way). Point level: weights balanced relative to the local site spacing, then the transportation LP
(ccvt_nu.py). --procs is also the number of threads for the per-location work (up to twice as many are busy while the
early point level overlaps the other start); the permutation does not depend on it.

usage: shortseam.py LOCATIONS.csv OUT.order [--tile 4096] [--density] [--tile-order greedy|spectral|hilbert] [--procs N]"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'shortseam_core'))
import common
import mmi, mmi_v2, ccvt


def _neighbours(p, tile_order):
    """the triangulation the spectral tile order needs depends on the locations only: computed while the tiles are made"""
    return common.Fork(common.delaunay_neighbours, p) if tile_order == 'spectral' and hasattr(os, 'fork') else None


def _tile_order(p, labels, nt, tile_order, nb):
    if tile_order == 'greedy': return common.greedy_tile_order(p, labels, nt)
    if tile_order == 'spectral': return common.spectral_tile_order(p, labels, nt, nb and nb.get())
    return common.hilbert_tile_order(p, labels, nt)


def _check(p, tile):
    if p.shape[1] != 2: raise SystemExit('shortseam.py handles 2D locations only (3D: shortseam3d.py)')
    if len(p) % tile: raise SystemExit(f'{len(p)} locations is not a multiple of the tile size {tile}')


def shortseam(p, tile, tile_order='greedy', procs=None):
    n = len(p); _check(p, tile)
    ccvt.B = mmi.B = tile
    t0 = time.perf_counter(); nt = n // tile; nb = _neighbours(p, tile_order)
    lo, hi = p.min(0), p.max(0); unit = np.sqrt((hi - lo).prod() / nt); W, H = (hi - lo) / unit
    best, cand, results = mmi_v2.site_search(nt, W, H, procs); win = results[best]; t1 = time.perf_counter()
    labels, weights, count_error = mmi.assign_points(p, win['c'], win['w'], lo, unit, W, H); t2 = time.perf_counter()
    order = common.order_from_tiles(p, labels, _tile_order(p, labels, nt, tile_order, nb)); t3 = time.perf_counter()
    assert np.array_equal(np.sort(order), np.arange(n)) and (np.bincount(labels, minlength=nt) == tile).all()
    rec = dict(n=n, tile=tile, tiles=nt, design=cand[best][0], site_lmax=win['lmax'], bound=mmi_v2.BOUND,
               gap_to_bound=win['lmax'] / mmi_v2.BOUND - 1, tile_order=tile_order,
               seconds=dict(sites=t1 - t0, points=t2 - t1, order=t3 - t2, total=t3 - t0))
    return order, labels, rec


GUARD = 0.05      # --density: largest count error after the balancing, as a share of the tile size, for a start to be accepted


def _density_start(job):
    """one start of --density, in its own process: start sites from a subsample of the locations, then the density site level"""
    name, p, tile, procs, threads = job
    import mmi_rho, ccvt_nu, warp
    ccvt_nu.THREADS = warp.THREADS = threads; mmi.REUSE = True; n = len(p); nt = n // tile; t0 = time.perf_counter()
    try:
        if name == 'count-cvt': c0 = ccvt_nu.sites(p, tile)
        else:                                                       # the design that wins on density-equalized coordinates
            from scipy.spatial import cKDTree
            u = warp.transform(p); ccvt.B = mmi.B = tile; lo, hi = u.min(0), u.max(0); unit = np.sqrt((hi - lo).prod() / nt); W, H = (hi - lo) / unit
            best, cand, results = mmi_v2.site_search(nt, W, H, procs); win = results[best]; cs = lo + win['c'] * unit
            idx, _ = ccvt_nu.subsample(n); us = u[idx]; _, cnd = cKDTree(cs).query(us, k=min(nt, 12))
            a = cnd[np.arange(len(us)), (((us[:, None, :] - cs[cnd]) ** 2).sum(-1) - win['w'][cnd] * unit ** 2).argmin(1)]    # power cell
            cnt = np.bincount(a, minlength=nt)
            if cnt.min() == 0: raise RuntimeError('a tile of the warped design holds no location of the subsample')
            c0 = np.c_[np.bincount(a, p[idx, 0], nt), np.bincount(a, p[idx, 1], nt)] / cnt[:, None]       # centroids, original coordinates
    except Exception as e:
        return name, f'{type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ""}'[:120]
    t1 = time.perf_counter(); st = {}; cp, ws = mmi_rho.sites(p, tile, c0, info=st)
    return name, cp, ws, st, dict(start=t1 - t0, sites=time.perf_counter() - t1)


def _density_points(job):
    """point level of one start of --density, in its own process"""
    p, tile, cp, ws, threads = job
    import mmi_rho, ccvt_nu
    ccvt_nu.THREADS = threads; return mmi_rho.points(p, tile, cp, ws, GUARD * tile)


def shortseam_density(p, tile, tile_order='greedy', procs=None):
    from multiprocessing.connection import wait
    import mmi_rho, ccvt_nu
    n = len(p); _check(p, tile); nt = n // tile; t0 = time.perf_counter(); skipped = {}; threads = procs or min(8, os.cpu_count() or 1)
    nb = _neighbours(p, tile_order)
    names = ('count-cvt', 'warped')                                 # the two starts are independent: one process each
    jobs = [common.Fork(_density_start, (name, p, tile, procs, threads)) for name in names]
    first = next(j for j in jobs if j.conn in wait([j.conn for j in jobs])); head = first.get()
    early = common.Fork(_density_points, (p, tile, head[1], head[2], threads)) if len(head) > 2 else None    # the start that is
    res = [head if j is first else j.get() for j in jobs]           # done first begins its point level while the other runs
    runs = [r for r in res if len(r) > 2]; skipped.update({r[0]: r[1] for r in res if len(r) == 2}); t1 = time.perf_counter()
    if not runs: raise SystemExit(f'shortseam.py --density: no start could be completed ({skipped})')
    ccvt_nu.THREADS = threads; done = None; held = []
    for name, cp, ws, st, _ in sorted(runs, key=lambda r: r[3]['site_lam_max']):    # shortest longest seam at site level first;
        try:                                                                        # the next one only if this one is not accepted
            if early is not None and name == head[0]: labels, err = early.get(); early = None
            else:
                if early is not None: early.stop(); early = None                    # the early point level is not the one needed
                labels, err = mmi_rho.points(p, tile, cp, ws, GUARD * tile)
        except RuntimeError as e: skipped[name] = f'point level: {e}'[:120]; early = None; continue
        if labels is None: skipped[name] = f'point level: count error {err} after balancing'; held.append((err, name, cp, ws, st)); continue
        done = (err, name, st, labels); break
    if early is not None: early.stop()
    for err, name, cp, ws, st in sorted(held, key=lambda h: h[0]) if done is None else ():      # no start was accepted: the smallest
        try: done = (err, name, st, mmi_rho.points(p, tile, cp, ws)[0]); break                  # count error, without the limit
        except RuntimeError as e: skipped[name] = f'point level: {e}'[:120]
    if done is None: raise SystemExit(f'shortseam.py --density: no start could be completed ({skipped})')
    err, name, st, labels = done; t2 = time.perf_counter()
    order = common.order_from_tiles(p, labels, _tile_order(p, labels, nt, tile_order, nb))
    assert np.array_equal(np.sort(order), np.arange(n)) and (np.bincount(labels, minlength=nt) == tile).all()
    rec = dict(n=n, tile=tile, tiles=nt, density=True, design=f'density start={name}', site_lmax=st['site_lam_max'],
               site_lmax_per_start={r[0]: r[3]['site_lam_max'] for r in runs}, skipped_starts=skipped, count_error_before_lp=err,
               tile_order=tile_order,
               seconds=dict(starts={r[0]: r[4] for r in runs}, starts_wall=t1 - t0, points=t2 - t1, order=time.perf_counter() - t2,
                            total=time.perf_counter() - t0))
    return order, labels, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('locations'); ap.add_argument('out')
    ap.add_argument('--tile', type=int, default=4096); ap.add_argument('--density', action='store_true')
    ap.add_argument('--tile-order', choices=('greedy', 'spectral', 'hilbert'), default='greedy')
    ap.add_argument('--procs', type=int, default=None)
    a = ap.parse_args()
    p = common.read_locations(a.locations)
    order, _, rec = (shortseam_density if a.density else shortseam)(p, a.tile, a.tile_order, a.procs)
    common.write_order(a.out, order, p, a.tile, f'shortseam tile-order={a.tile_order}' + (' density' if a.density else ''),
                       extra=[f'design {rec["design"]}', f'site_lmax {rec["site_lmax"]:.6f}'])
    print(json.dumps(rec, default=float))


if __name__ == '__main__':
    main()
