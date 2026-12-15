# Tile-aware orderings for TLR: QSR and ShortSeam

Two spatial orderings for tile low-rank (TLR) geostatistics, computed in Python and applied by ExaGeoStatCPP with
`--ordering=file`. Both choose which locations share a tile (exactly `b` per tile) so that the longest boundary
shared by two tiles, and with it the largest off-diagonal tile rank, is small.

| Tool | Tiles | Solver | Typical time (2D: tile 4096) |
|---|---|---|---|
| `qsr.py` | axis-aligned rectangles: slabs along the longest axis, each with one of an enumerated set of row layouts | exact search by default; optional domain-wall QUBO on a D-Wave QPU or simulated annealing | 0.2-3.1 s for 61,440-983,040 locations (exact solver, 2 processes) |
| `shortseam.py` | convex polygons of a power diagram, longest shared edge minimized | continuous optimization over sites and weights, then an exact-count assignment | 3-12 s for 61,440-983,040 locations (12 processes) |
| `shortseam3d.py` | 3D: convex polyhedra of a power diagram, largest shared face minimized | as `shortseam.py`, one dimension up | 24-36 s for 61,440 locations (tile 2048), 84 s for 491,520 (tile 4096, 24 processes) |

`qsr.py` and `shortseam.py` take 2D locations, `shortseam3d.py` 3D locations. The number of locations must be a
multiple of the tile size.

`qsr_qa/` holds QSR's quantum annealing path on its own (the layout choice over a grid of blocks as one QUBO on more
than 1,000 qubits, an embedding built for it, the run on a D-Wave QPU and the measurements): see `qsr_qa/README.md`.

## Requirements

`numpy` and `scipy` (see `requirements.txt`). Only `qsr.py --solver qpu|sa` and `qsr_qa/` need the D-Wave Ocean SDK
(`dwave-ocean-sdk`; runs on the QPU also need a configured D-Wave API token, which is never stored in this repository).

## Usage

```bash
# locations: CSV with a header line and one location per row (x,y; x,y,z for shortseam3d.py), in the order
# ExaGeoStat holds them
python3 tools/ordering/qsr.py       locations.csv qsr.order       --tile 4096
python3 tools/ordering/shortseam.py locations.csv shortseam.order --tile 4096

# locations whose density varies (clusters, gaps, gradients): see "Non-uniform locations" below
python3 tools/ordering/qsr.py       locations.csv qsr.order       --tile 4096 --nonuniform
python3 tools/ordering/shortseam.py locations.csv shortseam.order --tile 4096 --density

# 3D locations
python3 tools/ordering/shortseam3d.py locations.csv shortseam3d.order --tile 2048
python3 tools/ordering/shortseam3d.py locations.csv shortseam3d.order --tile 2048 --density   # density varies

# QSR through the QUBO path
python3 tools/ordering/qsr.py locations.csv qsr.order --qubo qsr_qubo.json   # exact solve, also write the QUBO
python3 tools/ordering/qsr.py locations.csv qsr.order --solver sa            # simulated annealing on the QUBO
python3 tools/ordering/qsr.py locations.csv qsr.order --solver qpu           # D-Wave Advantage2 QPU

# ExaGeoStatCPP: synthetic locations (same --N and --seed as the CSV) or loaded data (same row order)
bin/examples/end-to-end/Example_Data_Generation_Modeling_and_Prediction --N=61440 --seed=42 ... \
    --ordering=file --ordering_file=shortseam.order
```

Each tool prints a JSON record as the last line of its output (SciPy's optimizer may print warnings before it).

### Which row order the permutation refers to

Line `i` of the permutation (after the `#` headers) is the input row that goes to position `i`; consecutive groups
of `b` positions are the tiles. With `--ordering=file`, synthetic locations are used in generation order (they
are not Morton-sorted first) and loaded data in file order. ExaGeoStatCPP checks the headers and stops with an
error if the permutation was made for another number of locations (`# n`), another point set (`# coordsum`) or
the same points in another row order (`# coordwsum`). The seed-42 2D sets distributed for the experiments
(`exageostat-N<n>-seed42-xy.csv`) are in generation order: a permutation computed from such a file is accepted for
`--N=<n> --seed=42` (checked for 61,440).

## QSR (Quantum Slab-Row)

1. Cut the domain into slabs along its longest axis, about two tiles thick, each holding a whole number of tiles.
2. For every slab enumerate its row layouts: rows along x or y, r0-1..r0+1 rows (r0 = slab extent / tile side), every
   near-even split of its tiles over the rows. Rows and tiles are cut by point count, so every tile has `b` locations.
3. Score a choice of layouts by a sum over tile pairs of a penalty on a geometric rank surrogate (shared-edge length
   and tile thickness, fitted once on exact ranks; `qsr_model.json`). The penalty puts the largest predicted ranks
   first, then the sum of squared ranks, then the mean, and is averaged over the Matern ranges 0.03, 0.1, 0.3, so
   one ordering serves all three. Its scale is set by the min-bbox tiles of the same locations (`minbbox.py`).
4. The cost has one term per slab and one per pair of slabs. Exact dominance pruning removes options that are worse
   in every context; the rest is searched exhaustively (`--solver exact`), or written as a domain-wall QUBO
   (`d_i = [choice >= i]` per slab) and sampled (`--solver qpu|sa`). Sampled solutions are compared with the exact
   optimum (`sampler_gap_to_exact` in the record). With the exact solver and no `--qubo`, the min-bbox tiling that sets
   the scale and every slab cut are computed in processes of their own, side by side (three with `--nonuniform`); the
   computations and the permutation are the same as in one process.

Output: tiles in slab and row order, locations inside a tile in cut order, i.e. the convention of the QSR orderings
measured on Shaheen III.

## ShortSeam

1. Tiles are power-diagram cells (convex polygons). At most twelve integer start designs (a ring of thin tiles along
   the domain sides plus hexagonal rows inside) are each optimized over sites and weights: a soft-max of all shared
   edge lengths plus an equal-area penalty, through a temperature ladder (L-BFGS-B), with exactly equal areas after
   every temperature. Tiles with too few neighbours get one edge swap between temperatures. The design with the
   shortest longest edge wins; its distance to the straight-edge lower bound 0.7624 (tile side units) is reported.
2. Locations are assigned to tiles by Newton steps on the power weights with the real counts, then a
   transportation LP on a narrow band of boundary locations gives exactly `b` locations per tile.
3. Tile order (`--tile-order`): `greedy` (default) is a greedy elimination order: the next tile is the one whose
   elimination now has the smallest update cost sum over remaining pairs (r_ik + r_jk)^2, with the rank of a tile
   pair predicted from the distance d of the centroids in mean tile sides, log r = 4.572 - 0.567 d (coordinates only;
   under 0.1 s for 120 tiles, 0.4 s for 732). `spectral` sorts tiles by the Fiedler vector of the tile adjacency
   graph (Delaunay edges between tiles); its triangulation depends on the locations only and is computed in a process
   of its own while the tiles are made. `hilbert` uses the Hilbert order of the tile centroids. Only the order of
   whole tiles changes, so every initial tile rank is the same for all three. Locations inside a tile follow Hilbert
   order.

The algorithm code is in `shortseam_core/` (research name MMI: `mmi_v2.py` start designs and edge swaps, `mmi.py`
power diagram, objective, optimizer and point assignment, `ccvt.py` helpers); what it computes is unchanged from the
research version (`mmi.diagram` can keep its triangulation between calls, which only `--density` turns on).

## Non-uniform locations (`qsr.py --nonuniform`, `shortseam.py --density`)

Both options are off by default; without them the tools give exactly the orderings described above. They keep each
method's structure, cost and solver and make the geometric quantities follow the local point density.

**`qsr.py --nonuniform`** (in `qsr.py`)
- Every slab gets six more layouts whose rows hold different numbers of tiles: rows along x or y, tiles per row from a
  small dynamic program that brings each row's tiles close to a target aspect ratio (0.7, 1, 1.4) in that row's own
  extent. With near-even rows, a slab that crosses a density change has to cut thin tiles on its dense side.
- The problem is solved for two slab cuts: equal tile counts (as before) and slabs about two tile sides thick in their
  own density (boundaries from a dynamic program; the row counts of such a slab are centred with its own tile side).
  The energies are comparable (same surrogate); the cut with the lower energy is kept (`slab_cut` in the record).
- Surrogate, penalty, pruning, exact search and the QUBO encoding are unchanged. When a slab would have more than 5000
  near-even splits for one row count, only the splits with contiguous or evenly spread longer rows are enumerated.

**`shortseam.py --density`** (`shortseam_core/mmi_rho.py`, `ccvt_nu.py`, `warp.py`)
- Site level: a tile is measured by the integral of the point density over it (mass 1 per tile) instead of its area,
  a seam by the integral of sqrt(density) along it instead of its length. Density = smoothed histogram of the
  locations. Power diagram, soft-max objective, temperature ladder and optimizer are the same; for constant density
  the two quantities equal area and length.
- Start sites: the integer start designs assume uniform density, so the site level is started from two sets of sites,
  both taken from a subsample of about 120k locations: the sites of an equal-count centroidal power diagram of the
  subsample, and the centroids of the subsample in the tiles of the default ShortSeam site search on
  density-equalized coordinates (diffusion cartogram). No location is assigned to a tile for a start. Both are
  optimized, one process each; the one with the shorter longest seam at site level is kept, and only that one goes
  through the point level. A start that fails is skipped (`skipped_starts` in the record), and so is a start whose
  balancing leaves a count error above 5% of the tile size, unless no other start is left. The start that is done
  first begins its point level in a further process while the other one is still running; the result is used if that
  start is the one kept, and the process is stopped otherwise (same permutation either way).
- During the site level the triangulation behind the power diagram is kept from one evaluation to the next while it
  is still the regular triangulation of the moved sites (an O(tiles) check; the hull is rebuilt when it fails).
- Point level: power weights balanced with band and step sizes relative to the local site spacing, then the
  transportation LP. The balancing stops when the count error no longer comes down (it then wanders by a few
  locations per round) and returns the weights with the smallest error seen.
- Permutations of `--density` differ from those of commits up to `e5bcde3` (different start sites, hence another
  layout of the same kind); use that commit to reproduce earlier `--density` orderings. Seam lengths and ranks of the
  two versions are compared under "Checks done".

Measured on the five location designs of the 2023 KAUST competition on spatial statistics for large datasets
(Chessboard, Left-bottom, Satellite, Clusters, Regular), first 897,024 of the 900,000 training locations, tile 4096,
219 tiles. Score: longest seam between two tiles, counted as Delaunay edges of the locations crossing between them,
in units of the count for one side of a square tile at uniform density (shorter is better; no rank is computed):

| | Chessboard | Left-bottom | Satellite | Clusters | Regular |
|---|---|---|---|---|---|
| min-bbox | 2.86 | 1.79 | 1.68 | 2.52 | 1.69 |
| `qsr.py` | 1.92 | 3.75 | 1.43 | 3.04 | 1.24 |
| `qsr.py --nonuniform` | 1.39 | 2.52 | 1.48 | 1.77 | 1.24 |
| `shortseam.py` | fails | fails | 1.14 | fails | 0.94 |
| `shortseam.py --density` | 1.08 | 1.18 | 1.05 | 1.68 | 0.94 |

On the 90K sets of the same designs (first 89,280 locations, tile 960) the largest rank of adjacent tile pairs
(numerical rank of exp(-d/0.03), relative Frobenius tolerance 1e-7; an estimator, not HiCMA's ranks) is 89 / 100 /
87 / 96 / 85 for `shortseam.py --density` and 169 / 144 / 137 / 148 / 120 for min-bbox; on these sets the seam score
ranks orderings like this estimator in 238 of the 245 comparisons where the scores differ by more than 10%.
`qsr.py --nonuniform` was scored with the seam length only.

Limits of the two options:
- No HiCMA ranks and no timings were measured for them; the 900K numbers are seam scores only.
- `qsr.py --nonuniform` on Left-bottom is still longer than min-bbox (a slab has one thickness along its whole length,
  and the density changes by a factor of 100 along it). It does not change Satellite or Regular. The QUBO is written
  for the kept slab cut; `--solver qpu|sa` was not run with the new layouts.
- `shortseam.py --density` on Clusters at 900K: the site level started from the equal-count power diagram does not
  reach equal masses (one tile stays empty) and ends with the longer seam, so the other start is used. The integer
  start designs were not tried with the density-aware site level.
- Times of `shortseam.py --density`, 900K, `--procs 12` (seconds in the record, without reading and writing files):
  Chessboard 52, Left-bottom 89, Satellite 26, Clusters 62, Regular 23 s; 90K: 10-11 s. Most of it is the two starts
  (17-23 s for the equal-count one; 16-87 s for the one on density-equalized coordinates, longest on Left-bottom,
  where the density equalization and the site search on its coordinates take most of the time). With the start
  tilings computed on all locations (commit `e5bcde3`): 59, 99, 43, 103, 37 s; 90K: 14-16 s. Uniform locations,
  983,040, tile 2048: 31 s with `--density` (`e5bcde3`: 57 s), 16 s without.
- Times, 900K: `qsr.py --nonuniform` 5-8 s (default `qsr.py`: 3-7 s); in one process (`e5bcde3`): 11-17 s (5-9 s).
  Before the dominance pruning was made faster (same test, same permutations): 67-172 s, Clusters 1140 s (default:
  about 31 s, Clusters 1005 s).

## ShortSeam in 3D (`shortseam3d.py`)

The same method one dimension up. The code is in the one file; of the 2D code it uses only the point-level functions
(`shortseam_core/ccvt_nu.py`) and `common.py`.

1. Tiles are power-diagram cells (convex polyhedra). A soft-max of the areas of all faces shared by two tiles plus an
   equal-volume penalty is minimized over sites and weights down the same temperature ladder (L-BFGS-B, analytic
   gradient), with exactly equal volumes at the end. Starts: layered row lattices (layers along one axis, a row
   lattice in every layer, three ways of stacking the layers) over a small grid of layer and row counts, plus
   k-means sites of uniform samples (35 starts for 30 tiles, 44 for 120). Every start is optimized, in a process of
   its own, and the one with the smallest largest face is kept.
2. Locations are assigned as in `shortseam.py --density`: power weights balanced on the real counts, then the
   transportation LP on the locations nearest to a face; exactly `b` locations per tile.
3. Tiles are ordered by the Fiedler vector of the tile adjacency graph (3D Delaunay edges between tiles); locations
   inside a tile follow Morton order.

`--density` (locations whose density varies) replaces the volume of a cell by the integral of the location density
over it and the area of a face by the integral of density^(2/3) over it (the area in local tile sides); for constant
density these are the default quantities. Its four starts follow the density: the tile centroids of a KD-tree
(min-box rule) and of the hierarchical slab-row tiling in `hqsr.py`, and for each of the two the sites of an
equal-count centroidal power diagram started from it.

Checked on five 3D sets of 61,440 locations with tile 2048 (uniform and jittered grid in the default mode;
chessboard, lower corner and diffuse clusters with `--density`) and on 491,520 uniform locations with tile 4096:
every tile holds exactly `b` locations; 24-25 s (default, `--procs 24`) and 35-36 s (`--density`, `--procs 12`) per
61,440-location set, 84 s for 491,520. The permutation does not depend on `--procs`. Tile ranks of these orderings
were evaluated offline only (no HiCMA run yet).

## Checks done for this branch

- `qsr.py` (default exact solver) reproduces, bit for bit, the QSR orderings measured on Shaheen III for the
  seed-42 2D sets with 61,440, 122,880, 245,760, 491,520 and 983,040 locations (tile 4096). `minbbox.py` gives the
  same tiles as the C++ generator for all five.
- `qsr.py --solver sa` (500 reads) returns the exact optimum for 61,440-245,760 locations; QUBOs have 40-48 bits.
  `--solver qpu` follows the code used for the published QPU runs (clique embedding on Advantage2, chain strength
  relative to the largest coupling) but was not run for this branch; it uses no spin-reversal transforms.
- `shortseam.py --tile-order hilbert` reproduces, bit for bit, the research orderings for the same five sets;
  `spectral_tile_order` reproduces the spectral tile orders of the tile-order study for 122,880 and 245,760, and
  `greedy_tile_order` the greedy orders of that study for 61,440, 122,880 and 245,760.
- Greedy against spectral tile order, same tiles (TLR Cholesky flop model, tile 4096, exp(-d/0.03), every tile pair
  compressed at relative Frobenius tolerance 1e-7; not HiCMA): on the ShortSeam tiles of the seed-42 set of 491,520
  locations, the mean rank of the factor tiles is 13.28 against 14.21 (-6.6%), the sum of squared ranks -3.5% and the
  flop count -6.6%; the initial and peak largest rank are the same (134), the critical path is 1.4%
  longer. On research tilings of 61,440-245,760 locations the factor mean rank is 2.5-4.8 points lower than spectral
  (relative to Hilbert).
- `--nonuniform` / `--density`: without the options, `qsr.py` (five 90K competition sets, tile 960) and `shortseam.py`
  (Satellite and Regular, the two it can run) give the same permutations as before these options were added. With
  `--nonuniform`, the permutations of `qsr.py` on the five 900K sets equal those of the research prototype that
  produced the table above. `qsr.py --nonuniform --qubo` writes a 48-bit QUBO for the 90K Chessboard set; no sampler
  was run on it.
- The faster dominance pruning and the separate processes in `qsr.py`, and the process scheduling, the direct weight
  step and the reuse of candidate sites in `shortseam.py`, leave the output files unchanged: compared with the
  version before each change on the seed-42 sets (61,440-983,040 locations; tile 4096 without the options, tile 2048
  with them) and on the 90K and 900K competition sets. Default `shortseam.py` (no `--density`) is unchanged by every
  commit of this branch up to `a0d5f9c`; after it, the default tile order is `greedy` (same tiles, other tile order;
  `--tile-order spectral` gives the earlier files).
- `shortseam.py --density` with start sites from a subsample, the early stop of the balancing and the kept
  triangulation gives other permutations than `e5bcde3`. Compared on 18 point sets (six 61,440-location pattern sets
  and the seed-42 sets of 491,520 and 983,040 locations at tile 2048; the five 90K sets at tile 960; the five 900K sets
  at tile 4096): the longest seam (Delaunay count, as in the table above) is shorter on 8, equal on 2 and longer on 8,
  between -12.5% and +6.6%; the mean of the ten longest seams changes by -1.9% to +2.9%, and is longer on four of the
  five 900K sets (+0.2% to +2.9%). Largest and mean rank of the tile pairs before factorization (exact numerical rank
  of the Matern-0.5 block at Frobenius tolerance 1e-7 for the pattern sets and 983,040; the estimator above for the
  90K sets; ranges 0.03, 0.1, 0.3): largest rank lower in 8, equal in 18 and higher in 10 of 36 cases, by at most 2;
  mean rank within 0.3%. No rank was computed for the 900K sets, and none after factorization. Repeated runs and
  other `--procs` values give the same permutation (983,040 with 12 and 6; three smaller sets).
- End to end (StarPU build, 16,384 locations, tile 1024): ExaGeoStat's generated locations after
  `--ordering=file` equal the CSV rows in permutation order for both tools; wrong `n`, wrong point set and wrong
  row order are rejected. The 61,440-location QSR permutation is accepted for `--N=61440 --seed=42`.

## Limits

- `qsr.py` and `shortseam.py` are 2D only; 3D locations go to `shortseam3d.py`. There is no 3D QSR tool here
  (`hqsr.py` only supplies start tilings for `shortseam3d.py --density`).
- `shortseam3d.py`: the start family of the default mode is empirical, and there is no lower bound for the largest
  face in 3D. Its permutation files have not been run through ExaGeoStatCPP yet.
- The number of locations must be a multiple of the tile size.
- The QSR surrogate was calibrated at tile 4096 on locations in the unit square; other tile sizes use it unchanged.
- The tile orders were evaluated with a TLR Cholesky flop model, not with measured HiCMA runs. The rank model of
  the greedy order was fitted at tile 4096 for one correlation range on uniform locations; other settings use it
  unchanged.
- `--ordering=file` is wired into the StarPU synthetic-data path and the CSV loader; the PaRSEC generator is
  unchanged (apply the permutation to the locations there, or reorder the input file).
