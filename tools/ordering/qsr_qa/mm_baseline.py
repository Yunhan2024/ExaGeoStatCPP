#!/usr/bin/env python3
"""minorminer on the block QUBO's graph (and on the usual one-hot formulation), for comparison with lattice.py.
usage: mm_baseline.py CHIP.json G J OUT.json [--form wall|onehot] [--seeds 3] [--timeout 600]"""
import sys, json, time, argparse, warnings, multiprocessing
warnings.simplefilter('ignore')
import networkx as nx
import minorminer


def graph(G, J, form):
    """wall: 3 bits per block in a path, all 9 couplings between neighbouring blocks. onehot: 4 bits per block, all 6
    couplings inside (one layout only), all 16 between neighbouring blocks"""
    n = 3 if form == 'wall' else 4; cp = []
    for g in range(G):
        for j in range(J):
            cp += [(((g, j), s), ((g, j), s + 1)) for s in range(n - 1)] if form == 'wall' else [(((g, j), s), ((g, j), s2)) for s in range(n) for s2 in range(s + 1, n)]
            for nb in ((g + 1, j), (g, j + 1)):
                if nb[0] < G and nb[1] < J: cp += [(((g, j), s), (nb, s2)) for s in range(n) for s2 in range(n)]
    return cp


def run(a):
    cp, nodes, edges, seed, timeout = a; tg = nx.Graph(); tg.add_nodes_from(nodes); tg.add_edges_from(edges); t = time.perf_counter()
    e = minorminer.find_embedding(cp, tg, random_seed=seed, timeout=timeout); dt = time.perf_counter() - t; nv = len({v for c in cp for v in c})
    ok = bool(e) and len(e) == nv
    return dict(seed=seed, seconds=dt, found=ok, qubits=sum(map(len, e.values())) if ok else None, longest_chain=max(map(len, e.values())) if ok else None,
                embedding=[[list(k[0]), k[1], list(map(int, v))] for k, v in e.items()] if ok else None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('chip'); ap.add_argument('G', type=int); ap.add_argument('J', type=int); ap.add_argument('out')
    ap.add_argument('--form', default='wall'); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--timeout', type=int, default=600); a = ap.parse_args()
    d = json.load(open(a.chip)); cp = graph(a.G, a.J, a.form)
    with multiprocessing.get_context('fork').Pool(a.seeds) as pool: rows = pool.map(run, [(cp, d['nodes'], d['edges'], s, a.timeout) for s in range(a.seeds)])
    out = dict(grid=[a.G, a.J], form=a.form, bits=len({v for c in cp for v in c}), couplings=len(cp), runs=rows); json.dump(out, open(a.out, 'w'))
    for r in rows: print({k: v for k, v in r.items() if k != 'embedding'}, flush=True)
