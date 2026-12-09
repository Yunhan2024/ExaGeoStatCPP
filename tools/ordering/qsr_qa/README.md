# QSR with quantum annealing: one problem on more than 1,000 qubits

QSR cuts the domain into bands and picks one layout per band. Here every band is cut again, along its length and by
point count, into blocks of about K tiles, and every block picks its own layout. The blocks form a grid, so the joint
choice is a two-dimensional problem. This directory solves it on a D-Wave QPU, from the locations to the order file:
one problem, one embedding, no copies. Measured on `Advantage_system6` (Pegasus, 5,612 working qubits), 1,000 anneals
of 100 µs.

| File | Content |
|---|---|
| `block.py` | blocks, their candidate layouts and the cost tables; classical solvers used as references |
| `lattice.py` | the grid embedding (no search at run time) |
| `qsr_qa.py` | the whole run, one command: locations → blocks → QUBO → embedding → QPU → order |
| `mm_baseline.py` | minorminer on the same QUBO and on the one-hot formulation, for comparison |

Bands, candidate layouts and costs come from `../qsr.py`, which is unchanged. Every combination of block layouts is a
valid tiling (each tile holds exactly the tile size).

## Requirements

`numpy`, `scipy` and the D-Wave Ocean SDK (`dwave-ocean-sdk`). Runs on the QPU use the D-Wave API token of whoever
runs them, configured the usual way (`dwave config create` or `DWAVE_API_TOKEN`); no token is stored in this
repository.

## Usage

```bash
# locations: CSV with a header line and one 2D location per row; the number of locations a multiple of the tile size
python3 tools/ordering/qsr_qa/qsr_qa.py locations.csv 2000 qsr_qa.order --K 11
```

1. Classical: bands, blocks of about K tiles, the 4 cheapest layouts of every block, the cost tables.
2. QUBO: 3 domain-wall bits per block, couplings between neighbouring blocks of the grid only (every other pair of
   blocks enters as a mean), one wall penalty for all blocks.
3. Embedding: the grid is placed on the chip by `lattice.py`.
4. QPU: 1,000 anneals of the one problem.
5. Result: the samples are decoded and scored with the full cost; the best one is written as the order.

Output: `qsr_qa.order` (the format of the other tools, for `--ordering=file`) and `qsr_qa.json` (what was built,
sampled and found; seconds per step). After the timed run the script also computes the optimum of the same QUBO model
with HiGHS, and with `--qsr-order QSR.order` the scores of both tilings; neither is counted in the seconds.

Options: `--K` (tiles per block; every band must hold the same number of blocks), `--solver sa --chip CHIP.json`
(simulated annealing on this machine; `lattice.py chip CHIP.json` saves the QPU's working graph, no QPU time),
`--embedding FILE.json[:RUN]` (an embedding found by `mm_baseline.py`), `--wall`, `--chain`, `--reads`, `--anneal`,
`--qpu-name REGEX`, `--procs`.

## The embedding

Pegasus qubits come in groups of four parallel qubits with the same span. A run of collinear groups is a wire that
carries the bits of one block side by side; a vertical wire and a horizontal wire that cross have all 16 couplers.
Blocks are coloured like a chessboard: one colour becomes vertical wires, the other horizontal wires, so every pair of
neighbouring blocks is one crossing. Block (g, j) sits on line a·g + b·j + x0 or c·g + d·j + y0. The lattices
(a, b, c, d, x0, y0) that fit a grid shape on an ideal chip are computed once per shape (about a minute, kept in
`lattices_GxJ.json`); at run time the one that loses the fewest qubits to the chip's defects is taken. A block the
defects leave without a complete set of qubits would be fixed classically; this did not happen in the runs below.

## Measurements

Two uniform sets of locations (seed 42). Classical QSR is `../qsr.py --nonuniform` on the same machine.

| | 983,040 locations, tile 2,048, K = 4 | 3,000,000 locations, tile 2,000, K = 11 |
|---|---|---|
| grid, blocks | 11 × 11 = 121 | 19 × 7 = 133 |
| QUBO: bits / quadratic terms | 363 / 2,222 | 399 / 2,426 |
| physical qubits (one problem) / longest chain | **1,042** / 4 | **1,150** / 4 |
| QUBO + embedding | 0.6 s | 0.4-0.7 s |
| blocks and cost tables (12 processes) | 0.6-0.7 s | 3.0-3.1 s |
| total, locations to order file (4 runs) | 7.8-8.5 s | 17.3-17.7 s |
| classical QSR | 9.1 s | 70.9 s |
| best QPU sample above the optimum of the model | 0.010-0.026% | 0.116-0.131% |
| mean QPU sample above that optimum | 1.56-1.62% | 0.245-0.259% |
| every block on its own (no solver) above that optimum | 0.003% | 0.370% |
| samples with every block valid, of 1,000 | 933-948 | 994-996 |
| order against classical QSR: tool cost | +1.5% | +1.1-1.2% |
| predicted largest rank (the tool's geometric surrogate) | -1.9 to -2.1% | +6.5% |
| longest interface | -1.8% | +8.1-8.5% |

With K = 9 the 3,000,000 locations give 19 × 9 = 171 blocks, 513 bits and **1,476** physical qubits (17.7-18.8 s,
best sample 0.18-0.19% above the optimum); that order is 1.6-1.7% / 8.3% / 10.5% above classical QSR on the three
scores.

### 1. The QUBO needs fewer qubits

The same block problem written three ways; the comparison formulations were embedded with minorminer (3 seeds) and
were not sampled:

| Formulation | 11 × 11: bits / terms / qubits | 19 × 7 | 19 × 9 |
|---|---|---|---|
| domain-wall, neighbouring blocks coupled (this code) | 363 / 2,222 / 1,042 | 399 / 2,426 / 1,150 | 513 / 3,168 / 1,476 |
| one-hot, neighbouring blocks coupled | 484 / 4,246 / 2,074-2,834 | 532 / 4,638 / 2,332-2,946 | 684 / 6,050 / 3,145-3,577 |
| every pair of blocks coupled (either encoding) | does not fit | does not fit | does not fit |

One-hot needs 2.0-2.7 times the qubits, with longest chains of 9-23 against 4. With every pair of blocks coupled the
graph contains a complete graph on 242 / 266 / 342 variables; the largest one this chip can hold has 175.

### 2. The embedding

The grid embedding against minorminer (3 seeds) on the same QUBO, same submission:

| | 11 × 11 grid | minorminer | 19 × 7 grid | minorminer | 19 × 9 grid | minorminer |
|---|---|---|---|---|---|---|
| embedding time | 0.4-0.6 s | 6.9-24.5 s | 0.4-0.7 s | 7.1-27.3 s | 0.6 s | 16.3-74.1 s |
| physical qubits | 1,042 | 984-1,180 | 1,150 | 1,297-1,509 | 1,476 | 1,464-1,640 |
| longest chain | 4 | 5-12 | 4 | 7-12 | 4 | 6-7 |
| chain breaks | 0.06-0.08% | 0.25-0.36% | 0.02% | 0.11-0.27% | 0.02% | 0.07-0.14% |
| best sample above the optimum | 0.010-0.026% | 0.011-0.515% | 0.116-0.131% | 0.135-0.140% | 0.182-0.186% | 0.186-0.204% |
| mean sample above the optimum | 1.56-1.62% | 2.07-2.47% | 0.245-0.259% | 0.315-0.344% | 0.298-0.301% | 0.353-0.371% |
| samples with every block valid, of 1,000 | 933-948 | 901-978 | 994-996 | 990-999 | 995-999 | 994-995 |

The grid embedding is 11-120 times faster, has shorter chains and fewer chain breaks, and its mean sample is closer
to the optimum. The number of qubits is about the same (one minorminer seed on the 11 × 11 grid needs fewer, 984).

### 3. The QPU returns good solutions

See the first table: the best sample is 0.01-0.13% above the proved optimum of the model, and the order written is
within 10% of classical QSR on all three scores for both sets of locations.

### Scope

- Two sets of locations, three grid shapes; 2-4 runs per setting with the grid embedding, one run per minorminer seed.
- The QPU did not return the optimum of the model. HiGHS proves that optimum in 0.05-0.13 s, so nothing here says the
  QPU solves the model faster or better than a classical solver.
- On the 983,040 locations the model is easy: every block choosing on its own is 0.003% above the optimum, better than
  the best QPU sample. On the 3,000,000 locations the mean QPU sample is better than every block on its own.
- The block tilings are not QSR's tilings: the optimum of the block problem is itself 1.0-1.5% above QSR in tool cost.
- The predicted largest rank is the tool's surrogate, not a rank computed from the covariance matrix.
- The embedding is written for Pegasus and 4 layouts per block.

```bash
python3 tools/ordering/qsr_qa/lattice.py chip chip.json                    # the QPU's working graph (no QPU time)
python3 tools/ordering/qsr.py locations.csv qsr.order --tile 2000 --nonuniform
python3 tools/ordering/qsr_qa/qsr_qa.py locations.csv 2000 run1.order --K 11 --qsr-order qsr.order
python3 tools/ordering/qsr_qa/mm_baseline.py chip.json 19 7 mm_wall.json --form wall --seeds 3     # --form onehot
python3 tools/ordering/qsr_qa/qsr_qa.py locations.csv 2000 mm0.order --K 11 --embedding mm_wall.json:0 --qsr-order qsr.order
python3 tools/ordering/qsr_qa/qsr_qa.py locations.csv 2000 sa.order --K 11 --solver sa --chip chip.json
```
