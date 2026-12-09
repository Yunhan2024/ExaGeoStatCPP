# QSR with quantum annealing: QUBO, embedding, QPU, result

QSR cuts the domain into bands (slabs); every band takes one layout out of its candidates, and the layouts of all
bands together minimise the cost. This directory solves that joint choice on a D-Wave QPU, from the locations to the
order file. Measured on `Advantage_system6` (Pegasus, 5,612 working qubits), annealing time 100 µs.

| File | Content |
|---|---|
| `qubo.py` | which layouts go into the QUBO; the band-chain QUBO; the two usual formulations (compared for qubits only); decoding of samples |
| `embed.py` | the band-by-band embedding (no search); the chain rule; minorminer for comparison |
| `qsr_qa.py` | the whole run, one command |
| `claims.py` | the measurements behind the three statements below |

Bands, candidate layouts and costs come from `../qsr.py`, which is unchanged.

## Requirements

`numpy`, `scipy` and the D-Wave Ocean SDK (`dwave-ocean-sdk`). Runs on the QPU use the D-Wave API token of whoever
runs them, configured the usual way (`dwave config create` or `DWAVE_API_TOKEN`); no token is stored in this
repository. `--solver sa` and `claims.py qubits` / `embedding` need no token once the chip graph is saved.

## Usage

```bash
# locations: CSV with a header line and one 2D location per row; the number of locations a multiple of the tile size
python3 tools/ordering/qsr_qa/qsr_qa.py locations.csv 2000 qsr_qa.order --nonuniform
```

1. Classical: bands, candidate layouts of every band, costs; the exact optimum of the layout choice (exact pruning
   and enumeration) as the reference. It also picks between the two ways of cutting the bands.
2. QUBO: 4 layouts per band, domain-wall bits, couplings only between neighbouring bands, one wall penalty for all bands.
3. Embedding: 16 copies of the QUBO placed band by band, chain lengths by the chain rule.
4. QPU: 1,000 anneals, 16 samples each.
5. Result: the samples are decoded and scored with the full cost; the best valid one is written as the order.

Output: `qsr_qa.order` (the format of the other tools, for `--ordering=file`) and `qsr_qa.json` (what was built,
sampled and found; seconds per step).

Options: `--solver sa` (simulated annealing on this machine instead of the QPU), `--embedding minorminer` and
`--chains single` (the comparisons below), `--copies K`, `--reads N`, `--qpu-name REGEX`, `--qubo F.json` (write the
QUBO and the two comparison formulations). The embedding is written for Pegasus and at most 4 layouts per band.

## Measurements

Two uniform sets of locations (seed 42): 983,040 locations with tile 2,048 (11 bands, 33 bits) and 3,000,000
locations with tile 2,000 (19 bands, 57 bits). One QPU run is 1,000 anneals of 16 copies, 16,000 samples.

### 1. The QUBO needs fewer qubits

The same choice with the same candidates written three ways; physical qubits of one copy on the chip (per
formulation the smaller of minorminer and the clique embedding):

| Formulation | 983,040: bits / terms / qubits | 3,000,000: bits / terms / qubits |
|---|---|---|
| one-hot, every pair of bands coupled | 44 / 946 / 234 | 76 / 2,850 / 592 |
| domain-wall, every pair of bands coupled | 33 / 517 / 143 | 57 / 1,577 / 377 |
| band chain (this code) | 33 / 112 / 46 | 57 / 200 / 83 |

The band chain needs 3.1 / 4.5 times fewer qubits than the all-pairs QUBO and 5.1 / 7.1 times fewer than one-hot.
As run on the QPU, with two qubits per bit (below), a copy takes 66 / 115 qubits. The two comparison formulations
were written here for this count and were not sampled.

```bash
python3 tools/ordering/qsr_qa/claims.py chip chip.json                       # the QPU's working graph (no QPU time)
python3 tools/ordering/qsr_qa/qsr_qa.py locations.csv 2000 sa.order --nonuniform --solver sa --reads 200 --qubo qubo.json
python3 tools/ordering/qsr_qa/claims.py qubits chip.json qubo.json
```

### 2. The embedding

The graph of the band-chain QUBO is fixed: the 3 bits of a band form a path, and every bit of a band is coupled to
every bit of the next band. Pegasus is a grid of lines in which every vertical line crosses every horizontal line
once. A band is placed on three parallel qubits and bands alternate between vertical and horizontal, so the couplings
between two bands fall on the crossings: the placement needs no search.

Placement time and qubits (same working graph; minorminer's seconds are summed over the blocks of the chip):

| | band by band | minorminer |
|---|---|---|
| 16 copies, 11 bands | 0.03 s, 49.0 qubits per copy | 0.9-1.1 s, 48.6-49.9 |
| 16 copies, 19 bands | 0.11 s, 87.8 | 1.6-1.9 s, 86.9-88.8 |
| one chain of 110 bands (330 bits) | 0.01 s, 510 qubits, longest chain 2 | 2.0-7.7 s, 503-528, longest chain 4 |

Both use the same number of qubits. Inside the run the embedding step takes 0.23-0.30 s against 0.32-0.47 s
(minorminer in 16 processes).

Fraction of QPU samples equal to the exact optimum, two runs per setting:

| Embedding | Chains | 983,040 | 3,000,000 |
|---|---|---|---|
| band by band | chain rule | 25.1% / 25.3% | 83.1% / 82.0% |
| band by band | one qubit per bit | 17.2% / 16.9% | 72.9% / 67.8% |
| minorminer | as found | 23.0% / 21.9% | 76.1% / 72.4% |
| minorminer | filled up to the chain rule | 25.0% / 19.0% (15 of 16 copies) | 64.9% / 59.7% (6 of 16 copies) |

Chain rule: every bit gets at least 2 qubits, and a bit whose field exceeds 4 times the limit set by the couplings
gets more in proportion (no bit of these two sets needs 3). The band-by-band embedding reserves the qubits when a
copy is placed, so all 16 copies are complete. An embedding from minorminer can only be filled afterwards from free
neighbours of a chain, and a copy that cannot be filled is not sent: over 6 seeds 6-12 of 16 copies are left for
3,000,000 locations and 12-16 for 983,040.

Scope: the higher fraction is for the band-by-band embedding with the chain rule against minorminer as found, 6-11
points for 3,000,000 locations and 2-3 points for 983,040. Without the chain rule the band-by-band embedding is not
better than minorminer. Two sets of locations, two runs per setting.

```bash
python3 tools/ordering/qsr_qa/claims.py embedding chip.json --bands 11 19 --copies 16 --chain 30 50 80 110
python3 tools/ordering/qsr_qa/qsr_qa.py locations.csv 2000 mm.order --nonuniform --embedding minorminer --chains single
python3 tools/ordering/qsr_qa/claims.py table '*.json'
```

### 3. The QPU returns the optimum

The four runs with the default setting (band by band, chain rule):

| | 983,040 | 3,000,000 |
|---|---|---|
| order written | the exact optimum, both runs | the exact optimum, both runs |
| samples equal to the exact optimum | 25.1% / 25.3% | 83.1% / 82.0% |
| samples within 0.05% of it | 63.3% / 65.5% | 84.1% / 83.2% |
| valid samples | 99.7% | 99.3% / 99.0% |
| physical qubits (16 copies) | 1,063 | 1,845 |
| QPU access time | 0.27 s | 0.30 s |
| total (classical part) | 13 s (9 s) | 71-74 s (67-69 s) |

All 16 QPU runs, the comparisons included, wrote the exact optimum.
