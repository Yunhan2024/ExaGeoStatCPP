#!/usr/bin/env python3
"""QSR with blocks on a D-Wave QPU: locations -> blocks and cost tables -> QUBO -> embedding -> QPU -> order file.

One problem, one embedding (no copies): every block of the grid picks one of 4 layouts; 3 domain-wall bits per block,
couplings between neighbouring blocks of the grid only (every other pair of blocks enters as a mean), one wall penalty.
The embedding is the grid lattice of lattice.py (no search); --embedding FILE takes one found by mm_baseline.py instead.

usage: qsr_qa.py LOCATIONS.csv TILE OUT.order [--K 11] [--solver qpu|sa] [--qpu-name Advantage_system6] [--reads 1000]
                 [--embedding lattice|FILE.json[:RUN]] [--chain 1.0] [--wall 3] [--chip CHIP.json] [--qsr-order QSR.order]
                 [--procs 12]
Writes OUT.order and OUT.json. --solver sa (simulated annealing on this machine) needs --chip, the QPU's working graph
saved by `lattice.py chip`. After the timed run (not counted in its seconds): the optimum of the same QUBO model by
HiGHS, and with --qsr-order the scores of both tilings. The lattices of a grid shape are computed the first time that
shape is met (about a minute, kept in lattices_GxJ.json beside this file, not counted in the seconds either)."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, argparse, threading, warnings, collections
from pathlib import Path
import numpy as np
import block as B
import lattice as L

pc = B.pc; HERE = Path(__file__).resolve().parent; M_LAYOUTS = 4


def grid(M):
    """the blocks as a G x J grid (every band holds the same number of blocks) and the problem with couplings between
    grid neighbours only"""
    G = M.meta['bands']; per = np.bincount([b['band'] for b in M.blocks])
    if len(set(per.tolist())) != 1: raise SystemExit(f'bands hold different numbers of blocks {sorted(set(per.tolist()))}: no grid')
    J = int(per[0]); kind = np.zeros((M.n, M.n), int)
    for g in range(G):
        for j in range(J):
            i = g * J + j
            if j + 1 < J: kind[i, i + 1] = kind[i + 1, i] = 1
            if g + 1 < G: kind[i, i + J] = kind[i + J, i] = 1
    return G, J, B.Problem(M.lin, M.X, M.off, kind, M.blocks, M.meta).near((1,))


def qubo(N, G, J, fixed, wall=3.0):
    """domain-wall Ising model of the grid problem N. Block i with layouts in the order order[i] has bits d_1 >= d_2 >= d_3,
    layout = d_1 + d_2 + d_3. fixed: {block: layout} for blocks without qubits. Variables are (block, t), t = 0..2.
    Returns h, Jc (spins), order, the wall penalty (QUBO units)"""
    n = N.n; m = M_LAYOUTS; order = [np.argsort(N.lin[N.off[i]:N.off[i + 1]], kind='stable') for i in range(n)]
    lin = [N.lin[N.off[i]:N.off[i + 1]][order[i]].copy() for i in range(n)]; where = [{int(o): k for k, o in enumerate(order[i])} for i in range(n)]
    T = np.zeros((m, m - 1)); alpha = np.zeros(m); alpha[0] = 1                    # layout a is chosen: x_a = alpha_a + (T d)_a
    for a in range(m):
        if a: T[a, a - 1] = 1
        if a < m - 1: T[a, a] = -1
    pairs = {}
    for g in range(G):
        for j in range(J):
            i = g * J + j
            for k in ([i + 1] if j + 1 < J else []) + ([i + J] if g + 1 < G else []):
                C = N.X[N.off[i]:N.off[i + 1], N.off[k]:N.off[k + 1]][np.ix_(order[i], order[k])]
                if i in fixed and k in fixed: continue
                if i in fixed: lin[k] += C[where[i][fixed[i]]]; continue
                if k in fixed: lin[i] += C[:, where[k][fixed[k]]]; continue
                r, c = C.mean(1), C.mean(0); lin[i] += r; lin[k] += c; pairs[(i, k)] = C - r[:, None] - c[None, :] + C.mean()
    Lq = {(i, t): 0.0 for i in range(n) if i not in fixed for t in range(m - 1)}; Q = {}
    for i in range(n):
        if i in fixed: continue
        for t, w in enumerate(T.T @ lin[i]): Lq[(i, t)] += w
    for (i, k), C in pairs.items():
        for t, w in enumerate(T.T @ C @ alpha): Lq[(i, t)] += w
        for t, w in enumerate(T.T @ C.T @ alpha): Lq[(k, t)] += w
        for (t, u), w in np.ndenumerate(T.T @ C @ T): Q[((i, t), (k, u))] = float(w)
    P = wall * max(abs(w) for w in Q.values())
    for i in range(n):
        if i in fixed: continue
        for t in range(m - 2): Lq[(i, t + 1)] += P; Q[((i, t), (i, t + 1))] = -P
    h = {v: w / 2 for v, w in Lq.items()}; Jc = {}
    for (a, b), w in Q.items(): Jc[(a, b)] = w / 4; h[a] += w / 4; h[b] += w / 4
    return h, Jc, order, P


def decode(D, n, fixed, order):
    """D: reads x bits (0/1) in the order of the free blocks. Layout = number of ones; valid = the ones come first"""
    free = [i for i in range(n) if i not in fixed]; D = D.reshape(len(D), len(free), M_LAYOUTS - 1); cnt = D.sum(2)
    valid = (np.diff(D.astype(int), axis=2) <= 0).all(2); ch = np.zeros((len(D), n), int)
    for c, i in enumerate(free): ch[:, i] = order[i][cnt[:, c]]
    for i, f in fixed.items(): ch[:, i] = f
    return ch, valid


def energies(M, ch):
    S = np.zeros((len(ch), int(M.off[-1])), np.float32); S[np.arange(len(ch))[:, None], M.off[:-1][None] + ch] = 1
    return S @ M.lin + 0.5 * ((S @ M.X.astype(np.float32)) * S).sum(1)


def connect(name, box):
    try:
        from dwave.system import DWaveSampler
        t = pc(); s = DWaveSampler(solver=dict(name__regex=name)); box.update(sampler=s, nodes=list(s.nodelist), edges=list(s.edgelist), seconds=pc() - t)
    except BaseException as e: box['error'] = e


def run(a):
    warnings.simplefilter('ignore'); T = {}; t00 = pc(); box = {}; once = 0.0
    if a.solver == 'qpu': th = threading.Thread(target=connect, args=(a.qpu_name, box)); th.start()
    t = pc(); p = B.common.read_locations(a.locations); T['read'] = pc() - t
    t = pc(); model = B.qsr.Surrogate(p, a.tile); T['scale'] = pc() - t
    t = pc(); M = B.build(p, a.tile, a.K, M_LAYOUTS, model, procs=a.procs); T['blocks_and_cost_tables'] = pc() - t
    # ---- modelling: the QUBO ----
    t = pc(); G, J, N = grid(M); alone = B.alone(N); T['qubo'] = pc() - t
    # ---- embedding ----
    t = pc()
    if a.solver == 'qpu':
        th.join()
        if 'error' in box: raise box['error']
        chip = L.Chip(box['nodes'], box['edges'], box['sampler'].properties['topology']['shape'][0])
    else: chip = L.Chip.load(a.chip)
    if a.embedding == 'lattice':
        table = HERE / f'lattices_{G}x{J}.json'; t1 = pc()
        if not table.exists(): json.dump(L.search(G, J)[:400], open(table, 'w'))    # once per grid shape, not per run
        once = pc() - t1; t += once; t00 += once
        emb, out, lat = L.embed(chip, G, J, json.load(open(table))); emb = {(g * J + j, s): c for ((g, j), s), c in emb.items()}; out = [g * J + j for g, j in out]; how = dict(embedding='lattice', lattice=list(lat))
    else:
        f, _, k = a.embedding.partition(':'); r = json.load(open(f))['runs'][int(k or 0)]; emb = {(g * J + j, s): c for (g, j), s, c in r['embedding']}; out = []
        how = dict(embedding='minorminer', minorminer_seconds=r['seconds'], minorminer_seed=r['seed'])
    T['embedding'] = pc() - t
    t = pc(); fixed = {i: int(alone[i]) for i in out}; h, Jc, order, P = qubo(N, G, J, fixed, a.wall); T['qubo'] += pc() - t
    t = pc(); nq = L.verify(chip, emb, list(Jc)); T['embedding'] += pc() - t
    var = sorted(h); col = {v: c for c, v in enumerate(var)}; info = dict(how)
    import dimod
    bqm = dimod.BinaryQuadraticModel({col[v]: w for v, w in h.items()}, {(col[u], col[v]): w for (u, v), w in Jc.items()}, 0.0, dimod.SPIN)
    # ---- sampling ----
    t = pc()
    if a.solver == 'qpu':
        from dwave.system import FixedEmbeddingComposite
        from dwave.embedding import embed_bqm
        sampler = box['sampler']; cs = a.chain * max(abs(w) for w in Jc.values()); E = {col[v]: list(c) for v, c in emb.items()}
        ss = FixedEmbeddingComposite(sampler, E).sample(bqm, num_reads=a.reads, annealing_time=a.anneal, chain_strength=cs, label=f'qsr_qa_N{len(p)}_K{a.K}'); ss.resolve()
        T['qpu_round_trip'] = pc() - t; T['connect'] = box['seconds']
        info.update(qpu=sampler.solver.name, problem_id=ss.info.get('problem_id'), anneals=a.reads, annealing_time_us=a.anneal, chain_strength=cs, qpu_access_s=ss.info.get('timing', {}).get('qpu_access_time', 0) / 1e6)
        if 'chain_break_fraction' in ss.record.dtype.names: info['chain_break_fraction'] = float(np.average(ss.record.chain_break_fraction, weights=ss.record.num_occurrences))
        import networkx as nx
        tg = nx.Graph(); tg.add_nodes_from(box['nodes']); tg.add_edges_from(box['edges'])
        ph, pJ, _ = embed_bqm(bqm, E, tg, chain_strength=cs).to_ising(); hr = sampler.properties['h_range']; jr = sampler.properties.get('extended_j_range', sampler.properties['j_range'])
        info['scale'] = 1 / max(max(abs(w) for w in ph.values()) / hr[1], max(pJ.values()) / jr[1], min(pJ.values()) / jr[0])
    else:
        from dwave.samplers import SimulatedAnnealingSampler
        ss = SimulatedAnnealingSampler().sample(bqm, num_reads=a.reads, num_sweeps=a.sweeps, seed=0); T['sampling_on_this_machine'] = pc() - t; info['sampler'] = f'simulated annealing, {a.sweeps} sweeps'
    t = pc(); cc = {int(v): k for k, v in enumerate(ss.variables)}; D = ((np.asarray(ss.record.sample)[:, [cc[k] for k in range(len(var))]] + 1) // 2).astype(np.int8)
    occ = np.asarray(ss.record.num_occurrences); ch, valid = decode(D, M.n, fixed, order); e = energies(M, ch); k = int(np.argmin(e)); best = ch[k]; T['decode'] = pc() - t
    t = pc(); tiles = M.tiles(best); B.common.write_order(a.out, np.concatenate(tiles), p, a.tile, 'qsr-block-qa', [f'K {a.K}', f'grid {G}x{J}']); T['write'] = pc() - t
    T['total'] = pc() - t00; T['qubo_plus_embedding'] = T['qubo'] + T['embedding']
    # ---- not part of the run: references ----
    t = pc(); r = B.milp(N, 120); opt = r['choice']; e_opt = M.energy(opt); pol, _ = B.descend(M, best); ref_s = pc() - t
    nrd = int(occ.sum()); allv = valid.all(1)
    rec = dict(points=len(p), tile=a.tile, K=a.K, layouts_per_block=M_LAYOUTS, grid=[G, J], blocks=M.n, blocks_without_qubits=len(out), log10_choices=float((M.n - len(out)) * np.log10(M_LAYOUTS)),
               qubo_bits=len(h), qubo_terms=len(Jc), wall_penalty=P, physical_qubits=nq, chains_by_length={str(k_): v for k_, v in sorted(collections.Counter(len(c) for c in emb.values()).items())},
               longest_chain=max(len(c) for c in emb.values()), solver=a.solver, **info,
               samples=nrd, samples_all_blocks_valid=int(occ[allv].sum()), valid_blocks_fraction=float(np.average(valid.mean(1), weights=occ)),
               best_sample_cost=float(e[k]), best_sample_blocks_valid=float(valid[k].mean()), mean_sample_cost=float(np.average(e, weights=occ)),
               model_optimum_cost=e_opt, model_optimum_proved=r['proved'], model_optimum_seconds=r['seconds'],
               best_sample_above_optimum_pct=100 * (float(e[k]) - e_opt) / e_opt, mean_sample_above_optimum_pct=100 * (float(np.average(e, weights=occ)) - e_opt) / e_opt,
               every_block_alone_cost=M.energy(alone), every_block_alone_above_optimum_pct=100 * (M.energy(alone) - e_opt) / e_opt,
               best_sample_blocks_off_optimum=int((best != opt).sum()), best_sample_after_descent_cost=M.energy(pol),
               samples_within_0p1pct=int(occ[e <= e_opt * 1.001].sum()), seconds=T, reference_seconds=ref_s, lattice_table_seconds=once)
    if a.qsr_order:
        o = B.common.read_order(a.qsr_order); q = B.score(p, [o[i:i + a.tile] for i in range(0, len(o), a.tile)], model); s = B.score(p, tiles, model)
        rec['quality'] = dict(qsr=q, this=s, worse_than_qsr_pct={k_: 100 * (s[k_] / q[k_] - 1) for k_ in ('energy', 'predicted_max', 'longest_interface')})
    json.dump(rec, open(str(a.out).rsplit('.', 1)[0] + '.json', 'w'), indent=1)
    print(json.dumps({k_: v for k_, v in rec.items()}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('locations'); ap.add_argument('tile', type=int); ap.add_argument('out')
    ap.add_argument('--K', type=int, default=11); ap.add_argument('--solver', default='qpu', choices=('qpu', 'sa')); ap.add_argument('--qpu-name', default='Advantage_system6')
    ap.add_argument('--reads', type=int, default=1000); ap.add_argument('--anneal', type=int, default=100); ap.add_argument('--sweeps', type=int, default=1000); ap.add_argument('--embedding', default='lattice')
    ap.add_argument('--chain', type=float, default=1.0); ap.add_argument('--wall', type=float, default=3.0); ap.add_argument('--qsr-order', default=None); ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--chip', default=None); a = ap.parse_args()
    if a.solver == 'sa' and not a.chip: ap.error('--solver sa needs --chip CHIP.json (lattice.py chip CHIP.json)')
    run(a)
