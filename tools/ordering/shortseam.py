#!/usr/bin/env python3
"""ShortSeam ordering for 2D locations: equal-count tiles whose longest shared boundary (seam) is as short as possible.

Tiles are the cells of a power diagram (convex polygons). Site level (no locations involved): at most twelve
integer start designs (a ring of thin wall tiles plus hexagonal rows inside) are each optimized over sites and
weights, minimizing a soft-max of all seam lengths with equal tile areas, through a temperature ladder; tiles left
with too few neighbours get one edge swap between temperatures; the design with the shortest longest seam wins.
Point level: Newton steps on the power weights with the real counts, then a transportation LP on a narrow band of
boundary locations gives exactly b locations per tile. Deterministic.

Tile order (only the order of whole tiles changes; the tiles and all initial tile ranks stay the same):
  spectral (default)  tiles sorted by the Fiedler vector of the tile adjacency graph (Delaunay edges between tiles)
  hilbert             Hilbert order of tile centroids
Locations inside a tile follow Hilbert order. The triangulation for the spectral order depends on the locations only
and is computed in a process of its own while the tiles are made.

The algorithm is in shortseam_core/ (research name MMI: mmi_v2.py = start designs and edge swaps, mmi.py = power
diagram, objective, optimizer and point assignment, ccvt.py = helpers), unchanged.

--density (for locations whose density varies; off by default, so the default output is unchanged): the site level
measures every tile by the integral of the point density over it (mass 1 per tile) instead of its area, and every seam
by the integral of sqrt(density) along it instead of its length (mmi_rho.py; same power diagram, soft-max objective,
temperature ladder and optimizer; equal to the default quantities for constant density). The integer start designs
assume uniform density, so the start sites are the tile centroids of two tilings computed first: an equal-count
centroidal power diagram on the locations (ccvt_nu.py) and the default ShortSeam run on density-equalized coordinates
(warp.py); both are optimized (one process each) and the one with the shorter longest seam at site level is kept; only
that one goes through the point level (the other one only if the counts cannot be met). A start that fails is skipped.
The start that is done first begins its point level in a further process while the other one is still running; the
result is used if that start is the one kept, and the process is stopped otherwise (same permutation either way).
Point level: weights balanced relative to the local site spacing, then the transportation LP (ccvt_nu.py). --procs is
also the number of threads for the per-location work (up to twice as many are busy while the early point level
overlaps the other start); the permutation does not depend on it.

usage: shortseam.py LOCATIONS.csv OUT.order [--tile 4096] [--density] [--tile-order spectral|hilbert] [--procs N]"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'shortseam_core'))
import common
import mmi, mmi_v2, ccvt


class _Fork:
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


def _neighbours(p, tile_order):
    """the triangulation the spectral tile order needs depends on the locations only: computed while the tiles are made"""
    return _Fork(common.delaunay_neighbours, p) if tile_order == 'spectral' and hasattr(os, 'fork') else None


def shortseam(p, tile, tile_order='spectral', procs=None):
    n = len(p)
    if p.shape[1] != 2: raise SystemExit('shortseam.py handles 2D locations only')
    if n % tile: raise SystemExit(f'{n} locations is not a multiple of the tile size {tile}')
    ccvt.B = mmi.B = tile
    t0 = time.perf_counter(); nt = n // tile; nb = _neighbours(p, tile_order)
    lo, hi = p.min(0), p.max(0); unit = np.sqrt((hi - lo).prod() / nt); W, H = (hi - lo) / unit
    best, cand, results = mmi_v2.site_search(nt, W, H, procs); win = results[best]; t1 = time.perf_counter()
    labels, weights, count_error = mmi.assign_points(p, win['c'], win['w'], lo, unit, W, H); t2 = time.perf_counter()
    if tile_order == 'spectral': tord = common.spectral_tile_order(p, labels, nt, nb and nb.get())
    else: tord = common.hilbert_tile_order(p, labels, nt)
    order = common.order_from_tiles(p, labels, tord); t3 = time.perf_counter()
    assert np.array_equal(np.sort(order), np.arange(n)) and (np.bincount(labels, minlength=nt) == tile).all()
    rec = dict(n=n, tile=tile, tiles=nt, design=cand[best][0], site_lmax=win['lmax'], bound=mmi_v2.BOUND,
               gap_to_bound=win['lmax'] / mmi_v2.BOUND - 1, tile_order=tile_order,
               seconds=dict(sites=t1 - t0, points=t2 - t1, order=t3 - t2, total=t3 - t0))
    return order, labels, rec


def _density_start(job):
    """one start of --density, in its own process: the start tiling, then the density site level from its tile centroids"""
    name, p, tile, procs, threads = job
    import mmi_rho, ccvt_nu, warp
    ccvt_nu.THREADS = warp.THREADS = threads; n = len(p); nt = n // tile; t0 = time.perf_counter()
    try:
        if name == 'count-cvt': lab = ccvt_nu.tiles(p, tile); order = common.order_from_tiles(p, lab, common.hilbert_tile_order(p, lab, nt))
        else: order = shortseam(warp.transform(p), tile, 'hilbert', procs)[0]
    except Exception as e:
        return name, f'{type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ""}'[:120]
    lab0 = np.empty(n, np.int64); lab0[order] = np.arange(n) // tile; t1 = time.perf_counter()
    st = {}; cp, ws = mmi_rho.sites(p, tile, lab0, info=st)
    return name, cp, ws, st, dict(start=t1 - t0, sites=time.perf_counter() - t1)


def _density_points(job):
    """point level of one start of --density, in its own process"""
    p, tile, cp, ws, threads = job
    import mmi_rho, ccvt_nu
    ccvt_nu.THREADS = threads; return mmi_rho.points(p, tile, cp, ws)


def shortseam_density(p, tile, tile_order='spectral', procs=None):
    from multiprocessing.connection import wait
    import mmi_rho, ccvt_nu
    n = len(p); nt = n // tile; t0 = time.perf_counter(); skipped = {}; threads = procs or min(8, os.cpu_count() or 1)
    nb = _neighbours(p, tile_order)
    names = ('count-cvt', 'warped')                                 # the two starts are independent: one process each
    jobs = [_Fork(_density_start, (name, p, tile, procs, threads)) for name in names]
    first = next(j for j in jobs if j.conn in wait([j.conn for j in jobs])); head = first.get()
    early = _Fork(_density_points, (p, tile, head[1], head[2], threads)) if len(head) > 2 else None    # the start that is
    res = [head if j is first else j.get() for j in jobs]           # done first begins its point level while the other runs
    runs = [r for r in res if len(r) > 2]; skipped.update({r[0]: r[1] for r in res if len(r) == 2}); t1 = time.perf_counter()
    if not runs: raise SystemExit(f'shortseam.py --density: no start could be completed ({skipped})')
    ccvt_nu.THREADS = threads; labels = None
    for name, cp, ws, st, _ in sorted(runs, key=lambda r: r[3]['site_lam_max']):    # shortest longest seam at site level first;
        try:                                                                        # the next one only if its counts cannot be met
            if early is not None and name == head[0]: labels = early.get()
            else:
                if early is not None: early.stop(); early = None                    # the early point level is not the one needed
                labels = mmi_rho.points(p, tile, cp, ws)
            break
        except RuntimeError as e: skipped[name] = f'point level: {e}'[:120]; early = None
    if labels is None: raise SystemExit(f'shortseam.py --density: no start could be completed ({skipped})')
    t2 = time.perf_counter()
    tord = common.spectral_tile_order(p, labels, nt, nb and nb.get()) if tile_order == 'spectral' else common.hilbert_tile_order(p, labels, nt)
    order = common.order_from_tiles(p, labels, tord)
    assert np.array_equal(np.sort(order), np.arange(n)) and (np.bincount(labels, minlength=nt) == tile).all()
    rec = dict(n=n, tile=tile, tiles=nt, density=True, design=f'density start={name}', site_lmax=st['site_lam_max'],
               site_lmax_per_start={r[0]: r[3]['site_lam_max'] for r in runs}, skipped_starts=skipped, tile_order=tile_order,
               seconds=dict(starts={r[0]: r[4] for r in runs}, starts_wall=t1 - t0, points=t2 - t1, order=time.perf_counter() - t2,
                            total=time.perf_counter() - t0))
    return order, labels, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('locations'); ap.add_argument('out')
    ap.add_argument('--tile', type=int, default=4096); ap.add_argument('--density', action='store_true')
    ap.add_argument('--tile-order', choices=('spectral', 'hilbert'), default='spectral')
    ap.add_argument('--procs', type=int, default=None)
    a = ap.parse_args()
    p = common.read_locations(a.locations)
    order, _, rec = (shortseam_density if a.density else shortseam)(p, a.tile, a.tile_order, a.procs)
    common.write_order(a.out, order, p, a.tile, f'shortseam tile-order={a.tile_order}' + (' density' if a.density else ''),
                       extra=[f'design {rec["design"]}', f'site_lmax {rec["site_lmax"]:.6f}'])
    print(json.dumps(rec, default=float))


if __name__ == '__main__':
    main()
