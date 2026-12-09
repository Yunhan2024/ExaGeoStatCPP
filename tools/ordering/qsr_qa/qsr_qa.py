#!/usr/bin/env python3
"""QSR with quantum annealing, from the locations to the order of the locations:

  1 classical   the bands, the candidate layouts of every band and their costs (../qsr.py); the exact optimum of
                the layout choice, by exact pruning and enumeration, as the reference
  2 QUBO        4 layouts per band, band-chain QUBO (qubo.py)
  3 embedding   K copies of the QUBO on the QPU, band by band (embed.py)
  4 QPU         every anneal returns K samples
  5 result      the samples are decoded and scored with the full energy; the best valid one gives the order

usage: qsr_qa.py LOCATIONS.csv TILE OUT.order [--nonuniform] [--qpu-name Advantage_system6] [--reads 1000] [--copies 16]
                 [--embedding band|minorminer] [--chains rule|single] [--solver qpu|sa] [--qubo F.json]
  --embedding minorminer   the standard embedding (a search for a minor in K blocks of the chip), for comparison
  --chains single          one qubit per bit where the embedding allows it, instead of the chain rule (embed.chain_need)
  --solver sa              simulated annealing on this machine instead of the QPU (no embedding)
  --qubo F.json            also write the QUBO, and the same choice written as one-hot and with all bands coupled
  --nonuniform             as in the tool: also try bands of unequal thickness and rows of unequal tile counts
writes OUT.order (the tool's format) and OUT.json (what was built, sampled and found, seconds per step)"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')     # as qsr.py does, before numpy is loaded
import sys, json, time, argparse, threading, multiprocessing
from pathlib import Path
import numpy as np
import qubo as Q, embed as E
import common, qsr                                       # tools/ordering (qubo.py puts it on the path)
pc = time.perf_counter


# ---------------- 1, 2: classical part and QUBO, one process per way of cutting the bands ----------------
def classical(p, tile, nonuniform, cut, scale, tell, go, compare):
    e, cut, counts, bands, lin, cross, kept, best = qsr.solve_cut(p, tile, nonuniform, cut, scale)
    tell.send(e)
    if not go.recv(): return dict(cut=cut, exact_energy=e)                # the other cut has the lower exact energy
    t = pc(); names = [[o['name'] for o in b['opts']] for b in bands]
    alive = Q.candidates(lin, cross, kept, names); q = Q.band_chain(lin, cross, alive); seconds = pc() - t
    sub = [sorted(set(a) | {int(b)}) for a, b in zip(alive, best)]         # the layouts a sample can decode to, and the exact one
    out = dict(cut=cut, exact_energy=e, exact=[int(b) for b in best], tiles_per_band=counts, layouts=[len(l) for l in lin], kept=[len(k) for k in kept],
               qubo=q, seconds_qubo=seconds, sub=sub, names=[{o: names[g][o] for o in s} for g, s in enumerate(sub)],
               tiles=[{o: bands[g]['opts'][o]['tiles'] for o in s} for g, s in enumerate(sub)],
               lin=[np.asarray(lin[g])[s] for g, s in enumerate(sub)], cross={(g, h): M[np.ix_(sub[g], sub[h])] for (g, h), M in cross.items()})
    if compare: out['compare'] = dict(domain_wall_all_pairs=Q.domain_wall_all_pairs(lin, cross, alive), one_hot_all_pairs=Q.one_hot(lin, cross, alive))
    return out


def energies(r, choice):
    """the full energy (every pair of bands) of layout choices, one row per choice; same sums as qsr.energy"""
    idx = [np.searchsorted(r['sub'][g], choice[:, g]) for g in range(choice.shape[1])]; a = 0; b = 0
    for g, l in enumerate(r['lin']): a = a + l[idx[g]]
    for (g, h), M in r['cross'].items(): b = b + M[idx[g], idx[h]]
    return a + b


# ---------------- 3, 4: embedding and QPU ----------------
def connect(name, box):
    try:
        from dwave.system import DWaveSampler
        t = pc(); s = DWaveSampler(solver=dict(name__regex=name)); box.update(sampler=s, graph=s.to_networkx_graph(), seconds=pc() - t)
    except BaseException as e: box['error'] = e


def on_qpu(q, bands, a, box, label, T):
    """K copies of the QUBO embedded and annealed together. Returns (samples: one row of 0/1 per copy and anneal, how often, info)"""
    import dimod
    from dwave.system import FixedEmbeddingComposite
    from dwave.embedding import embed_bqm
    if 'error' in box: raise box['error']
    sampler, graph = box['sampler'], box['graph']; top = sampler.properties['topology']
    if top['type'] != 'pegasus': raise SystemExit(f'{sampler.solver.name}: the embedding is written for the Pegasus topology')
    n = len(q['L']); h, J, _ = dimod.BinaryQuadraticModel(q['L'], q['Q'], 0.0, dimod.BINARY).to_ising()
    t = pc(); chip = E.Chip(list(graph.nodes), list(graph.edges), top['shape'][0])
    need = E.chain_need(h, J) if a.chains == 'rule' and J else None
    if a.embedding == 'band': embs = E.embed_qubo(chip, q['bits'], bands, a.copies, need)
    else:
        embs, _ = E.minorminer_blocks(chip, list(q['L']), list(q['Q']), a.copies)
        if need: embs = E.fill_chains(chip, embs, need)
    if not embs: raise RuntimeError('embedding failed')
    for e in embs: E.verify(chip.adj, q['Q'], e)
    T['embedding'] = pc() - t; K = len(embs)
    emb = {c * n + b: embs[c][b] for c in range(K) for b in range(n)}        # as spins, so that a chain shares the field of its bit evenly
    bqm = dimod.BinaryQuadraticModel({c * n + b: w for c in range(K) for b, w in h.items()}, {(c * n + u, c * n + v): w for c in range(K) for (u, v), w in J.items()}, 0.0, dimod.SPIN)
    cs = max(abs(w) for w in J.values()) if J else None; kw = {} if cs is None else dict(chain_strength=cs)
    t = pc(); ss = FixedEmbeddingComposite(sampler, emb).sample(bqm, num_reads=a.reads, annealing_time=100, label=label, **kw); ss.resolve(); T['qpu_round_trip'] = pc() - t
    col = {int(v): i for i, v in enumerate(ss.variables)}; A = (np.asarray(ss.record.sample)[:, [col[k] for k in range(K * n)]] + 1) // 2
    info = dict(qpu=sampler.solver.name, problem_id=ss.info.get('problem_id'), anneals=a.reads, annealing_time_us=100, chain_strength=cs,
                qpu_access_s=ss.info.get('timing', {}).get('qpu_access_time', 0) / 1e6, embedding=a.embedding, chains=a.chains, **E.stats(embs))
    if 'chain_break_fraction' in ss.record.dtype.names:
        info['chain_break_fraction'] = float(np.average(ss.record.chain_break_fraction, weights=ss.record.num_occurrences))
    if cs is not None:                                                   # the QPU scales the problem by this factor to fit its ranges
        ph, pJ, _ = embed_bqm(bqm, emb, graph, chain_strength=cs).to_ising(); hr = sampler.properties['h_range']; jr = sampler.properties.get('extended_j_range', sampler.properties['j_range'])
        info['scale'] = 1 / max(max(abs(w) for w in ph.values()) / hr[1], max(pJ.values()) / jr[1], min(pJ.values()) / jr[0])
    return A.reshape(len(A) * K, n).astype(np.int8), np.repeat(np.asarray(ss.record.num_occurrences), K), info


def on_simulator(q, a):
    import dimod
    from dwave.samplers import SimulatedAnnealingSampler
    ss = SimulatedAnnealingSampler().sample(dimod.BinaryQuadraticModel(q['L'], q['Q'], 0.0, dimod.BINARY), num_reads=a.reads, seed=0)
    col = {int(v): i for i, v in enumerate(ss.variables)}
    return np.asarray(ss.record.sample)[:, [col[k] for k in range(len(q['L']))]].astype(np.int8), np.asarray(ss.record.num_occurrences), dict(embedding=None, chains=None)


# ---------------- the whole run ----------------
def qubo_json(q): return dict(bits=len(q['L']), terms=len(q['Q']), penalty=q['penalty'], offset=q['offset'], variables=[list(b) for b in q['bits']],
                              linear={str(k): v for k, v in q['L'].items()}, quadratic=[[u, v, w] for (u, v), w in q['Q'].items()])


def run(p, a):
    n = len(p); tile = a.tile; t0 = pc(); T = {}
    if p.shape[1] != 2: raise SystemExit('2D locations only')
    if n % tile: raise SystemExit(f'{n} locations is not a multiple of the tile size {tile}')
    cuts = ('equal-count', 'density-thick') if a.nonuniform else ('equal-count',); ctx = multiprocessing.get_context('fork')
    scale = common.Fork(lambda: qsr.Surrogate(p, tile).Mp)               # the scale of the cost model, while the layouts are built
    pipes = [(ctx.Pipe(False), ctx.Pipe(False), ctx.Pipe(False)) for _ in cuts]           # scale in, exact energy out, go / stop in
    jobs = [common.Fork(classical, p, tile, a.nonuniform, cut, s[0], e[1], g[0], bool(a.qubo)) for cut, (s, e, g) in zip(cuts, pipes)]
    box = {}; th = None
    if a.solver == 'qpu': th = threading.Thread(target=connect, args=(a.qpu_name, box)); th.start()       # after the forks; meanwhile
    Mp = scale.get()
    for s, _, _ in pipes: s[1].send(Mp)
    es = [e[0].recv() for _, e, _ in pipes]; w = int(np.argmin(es))
    for k, (_, _, g) in enumerate(pipes): g[1].send(k == w)               # only the cut with the lower exact energy builds its QUBO
    res = [j.get() for j in jobs]; r = res[w]; q = r['qubo']; G = len(q['alive']); T['classical_and_qubo'] = pc() - t0
    if th is not None: th.join(); T['connect'] = box.get('seconds')
    names = lambda ch: [r['names'][g][int(o)] for g, o in enumerate(ch)]
    rec = dict(points=n, tile=tile, nonuniform=a.nonuniform, band_cut=r['cut'], bands=G, tiles_per_band=r['tiles_per_band'], layouts_per_band=r['layouts'],
               layouts_after_pruning=r['kept'], layouts_in_qubo=[len(x) for x in q['alive']], qubo_bits=len(q['L']), qubo_terms=len(q['Q']), wall_penalty=q['penalty'],
               exact_energy=r['exact_energy'], exact_layouts=names(r['exact']), solver=a.solver)
    if a.qubo:
        json.dump(dict(points=n, tile=tile, bands=G, layouts_in_qubo=[[r['names'][g][o] for o in x] for g, x in enumerate(q['alive'])], band_chain=qubo_json(q),
                       **{k: qubo_json(v) for k, v in r['compare'].items()}), open(a.qubo, 'w'), indent=1)
    t = pc()
    if not q['L']: S, occ, info = np.zeros((1, 0), np.int8), np.ones(1, np.int64), dict(note='one layout per band after the pruning: nothing to sample')
    elif a.solver == 'qpu': S, occ, info = on_qpu(q, G, a, box, f'qsr_N{n}_B{tile}', T)
    else: S, occ, info = on_simulator(q, a)
    T['sampling'] = pc() - t; t = pc(); rec.update(info)
    valid, choice = Q.decode(S, q['bits'], q['alive']); e0 = r['exact_energy']; rec.update(samples=int(occ.sum()), valid_samples=int(occ[valid].sum()))
    if valid.any():
        U, inv = np.unique(choice[valid], axis=0, return_inverse=True); cnt = np.bincount(inv.ravel(), weights=occ[valid], minlength=len(U)); en = energies(r, U); k = int(np.argmin(en)); best = U[k]
        rec.update(optimal_samples=int(cnt[np.abs(en - e0) < 1e-9].sum()), samples_within_0p05pct=int(cnt[en - e0 <= 5e-4 * e0].sum()), best_sample_energy=float(en[k]), order_from='sample')
    else: best = np.array(r['exact']); rec.update(optimal_samples=0, samples_within_0p05pct=0, best_sample_energy=None, order_from='exact optimum (no valid sample)')
    rec.update(layouts=names(best), output_is_exact_optimum=bool(rec['best_sample_energy'] is not None and abs(rec['best_sample_energy'] - e0) < 1e-9))
    tiles = [x for g, o in enumerate(best) for x in r['tiles'][g][int(o)]]; order = np.concatenate(tiles)
    assert np.array_equal(np.sort(order), np.arange(n)) and all(len(x) == tile for x in tiles)
    T['decode'] = pc() - t; T['total'] = pc() - t0; rec['seconds'] = T
    return order, rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('xy'); ap.add_argument('tile', type=int); ap.add_argument('out')
    ap.add_argument('--nonuniform', action='store_true'); ap.add_argument('--solver', choices=('qpu', 'sa'), default='qpu'); ap.add_argument('--qpu-name', default='Advantage_system6')
    ap.add_argument('--reads', type=int, default=1000); ap.add_argument('--copies', type=int, default=16); ap.add_argument('--embedding', choices=('band', 'minorminer'), default='band')
    ap.add_argument('--chains', choices=('rule', 'single'), default='rule'); ap.add_argument('--qubo', default=None)
    a = ap.parse_args(); t = pc(); p = common.read_locations(a.xy); t_read = pc() - t
    order, rec = run(p, a); t = pc()
    common.write_order(a.out, order, p, a.tile, f'qsr solver={a.solver}' + (' nonuniform' if a.nonuniform else ''), extra=[f'choice {" ".join(rec["layouts"])}'])
    rec['seconds'].update(read=t_read, write=pc() - t); rec['locations'] = a.xy
    json.dump(rec, open(str(a.out).rsplit('.', 1)[0] + '.json', 'w'), indent=1, default=float); print(json.dumps(rec, default=float))


if __name__ == '__main__':
    main()
