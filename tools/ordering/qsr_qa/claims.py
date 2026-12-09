#!/usr/bin/env python3
"""The measurements behind the three statements about QSR's quantum annealing part.

  1 the QUBO needs fewer qubits        claims.py qubits    CHIP.json QUBO.json [QUBO.json ..] [--seeds 3] [--out F.json]
  2 the embedding: no search           claims.py embedding CHIP.json [--bands 11 19] [--copies 16] [--chain 30 50 80 110] [--seeds 5] [--out F.json]
    and a higher rate of optimal samples   claims.py table 'out/*.json'     (runs of qsr_qa.py --embedding band / minorminer)
  3 the QPU returns the optimum        claims.py table 'out/*.json'

CHIP.json: the QPU's working graph (claims.py chip CHIP.json [--qpu-name Advantage_system6] fetches it; no QPU time).
QUBO.json: written by qsr_qa.py --qubo (works with --solver sa: no QPU needed for statement 1)."""
import sys, json, glob, argparse, warnings
import embed as E
pc = E.pc


def load_chip(path):
    d = json.load(open(path)); return E.Chip(d['nodes'], [tuple(e) for e in d['edges']], d['topology']['shape'][0]), d


def target(chip):
    import dwave_networkx as dnx
    return dnx.pegasus_graph(chip.m, node_list=sorted(chip.nodes), edge_list=[(a, b) for a in sorted(chip.nodes) for b in sorted(chip.adj[a]) if a < b])


def chain_couplings(sizes):
    """the couplings of a band chain with sizes[g] bits in band g: variables (band, bit)"""
    out = []
    for g, n in enumerate(sizes):
        out += [((g, i), (g, i + 1)) for i in range(n - 1)]
        if g + 1 < len(sizes): out += [((g, i), (g + 1, j)) for i in range(n) for j in range(sizes[g + 1])]
    return out


# ---------------- 1: qubits per formulation ----------------
def qubits(chip, files, seeds, out):
    """Per point set the same layout choice written three ways; for each the logical bits and terms, and the physical
    qubits of one copy on the chip. The two usual formulations get the better of minorminer (best of `seeds`) and the
    clique embedding; the band chain is given as minorminer finds it and as embed.py places it"""
    import minorminer
    from minorminer import busclique
    warnings.simplefilter('ignore'); tg = target(chip); rows = []
    for f in files:
        d = json.load(open(f))
        for name in ('one_hot_all_pairs', 'domain_wall_all_pairs', 'band_chain'):
            q = d[name]; nodes = list(range(q['bits'])); edges = [(u, v) for u, v, _ in q['quadratic']]; found = {}
            for s in range(seeds):
                e = minorminer.find_embedding(edges, tg, random_seed=s, timeout=60)
                if e and len(e) == len(nodes): found.setdefault('minorminer', []).append(E.stats([e]))
            if name != 'band_chain':
                e = busclique.find_clique_embedding(nodes, tg, use_cache=False)
                if e: found['clique embedding'] = [E.stats([e])]
            else:
                bits = [tuple(b) for b in q['variables']]; e = E.embed_qubo(chip, bits, d['bands'], 1)[0]; E.verify(chip.adj, edges, e); found['band by band'] = [E.stats([e])]
            for how, st in found.items():
                best = min(st, key=lambda x: x['physical_qubits'])
                rows.append(dict(points=d['points'], tile=d['tile'], bands=d['bands'], formulation=name, logical_bits=q['bits'], terms=q['terms'], embedding=how,
                                 physical_qubits=best['physical_qubits'], longest_chain=best['longest_chain']))
    print(f"\n{'points':>9} {'bands':>5}  {'formulation':24} {'bits':>4} {'terms':>5}  {'embedding':17} {'qubits':>6} {'longest chain':>13}")
    for r in rows: print(f"{r['points']:9d} {r['bands']:5d}  {r['formulation']:24} {r['logical_bits']:4d} {r['terms']:5d}  {r['embedding']:17} {r['physical_qubits']:6d} {r['longest_chain']:13d}")
    for p in sorted({r['points'] for r in rows}):
        best = {n: min(r['physical_qubits'] for r in rows if r['points'] == p and r['formulation'] == n) for n in ('one_hot_all_pairs', 'domain_wall_all_pairs', 'band_chain')}
        print(f"{p} points: band chain {best['band_chain']} qubits; all pairs {best['domain_wall_all_pairs']} ({best['domain_wall_all_pairs'] / best['band_chain']:.1f} x); one-hot {best['one_hot_all_pairs']} ({best['one_hot_all_pairs'] / best['band_chain']:.1f} x)")
    if out: json.dump(rows, open(out, 'w'), indent=1)


# ---------------- 2: the embedding against minorminer, off line ----------------
def embedding(chip, bands, copies, chain, seeds, out):
    """K copies of a chain of G bands (3 bits each): placed band by band, and searched with minorminer in K blocks of the
    chip (one process per block; its seconds are summed over the blocks). Then one long chain on the whole chip"""
    import minorminer
    warnings.simplefilter('ignore'); rows = []; t = pc(); chip.starts(3); once = pc() - t

    def row(method, G, seconds, embs, **kw):
        rows.append(dict(method=method, bands=G, bits=3 * G, seconds=seconds, **E.stats(embs), **kw)); print(json.dumps(rows[-1]), flush=True)
    for G in bands:
        sizes = [3] * G; cp = chain_couplings(sizes); var = [(g, i) for g in range(G) for i in range(3)]
        t = pc(); embs = E.embed(chip, sizes, copies); dt = pc() - t
        for e in embs: E.verify(chip.adj, cp, e)
        row('band by band', G, dt, embs, copies_asked=copies, seconds_once_per_chip=once)
        for s in range(seeds):
            embs, dt = E.minorminer_blocks(chip, var, cp, copies, seed=s); row('minorminer in blocks', G, dt, embs, copies_asked=copies, seed=s)
    tg = target(chip)
    for G in chain:
        sizes = [3] * G; cp = chain_couplings(sizes); chip.starts(3, 'corner' if G > 60 else 'centre')
        t = pc(); embs = E.embed(chip, sizes, 1); dt = pc() - t
        for e in embs: E.verify(chip.adj, cp, e)
        row('band by band', G, dt, embs, copies_asked=1)
        for s in range(seeds):
            t = pc(); e = minorminer.find_embedding(cp, tg, random_seed=s, timeout=60); dt = pc() - t
            row('minorminer', G, dt, [e] if e and len(e) == 3 * G else [], copies_asked=1, seed=s)
    print(f"\n{'bands':>5} {'copies':>6}  {'method':21} {'seconds':>9} {'qubits per copy':>15} {'longest chain':>13}")
    for G, K in sorted({(r['bands'], r['copies_asked']) for r in rows}, key=lambda x: (-x[1], x[0])):
        for m in ('band by band', 'minorminer in blocks', 'minorminer'):
            rs = [r for r in rows if (r['bands'], r['copies_asked'], r['method']) == (G, K, m) and r['copies']]
            if not rs: continue
            sec = [r['seconds'] for r in rs]; qb = [r['qubits_per_copy'] for r in rs]; rng = lambda v, f: f % v[0] if len(v) == 1 else (f + ' - ' + f) % (min(v), max(v))
            print(f"{G:5d} {K:6d}  {m:21} {rng(sec, '%.3f'):>9} {rng(qb, '%.1f'):>15} {max(r['longest_chain'] for r in rs):13d}" + ('' if all(r['copies'] == K for r in rs) else f"   copies found {min(r['copies'] for r in rs)} - {max(r['copies'] for r in rs)}"))
    if out: json.dump(rows, open(out, 'w'), indent=1)


# ---------------- 2 and 3: the runs on the QPU ----------------
def table(pattern):
    print(f"{'run':44} {'embedding':10} {'chains':6} {'copies':>6} {'qubits':>6} {'samples':>7} {'valid':>6} {'optimal':>8} {'<=0.05%':>8} {'output = optimum':>16} {'embed s':>7} {'QPU s':>6} {'total s':>7}")
    for f in sorted(glob.glob(pattern)):
        r = json.load(open(f))
        if 'samples' not in r: continue
        n = r['samples']; s = r['seconds']
        print(f"{f.split('/')[-1][:-5]:44} {str(r.get('embedding')):10} {str(r.get('chains')):6} {r.get('copies', 1):6d} {r.get('physical_qubits', 0):6d} {n:7d} {r['valid_samples'] / n:6.3f} "
              f"{100 * r['optimal_samples'] / n:7.2f}% {100 * r['samples_within_0p05pct'] / n:7.2f}% {str(r['output_is_exact_optimum']):>16} {s.get('embedding', 0):7.2f} {r.get('qpu_access_s', 0):6.2f} {s['total']:7.1f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('chip', 'qubits', 'embedding', 'table')); ap.add_argument('args', nargs='+')
    ap.add_argument('--qpu-name', default='Advantage_system6'); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--out', default=None)
    ap.add_argument('--bands', type=int, nargs='+', default=[11, 19]); ap.add_argument('--copies', type=int, default=16); ap.add_argument('--chain', type=int, nargs='*', default=[30, 50, 80, 110])
    a = ap.parse_args()
    if a.mode == 'table': return table(a.args[0])
    if a.mode == 'chip':
        from dwave.system import DWaveSampler
        s = DWaveSampler(solver=dict(name__regex=a.qpu_name)); json.dump(dict(solver=s.solver.name, topology=s.properties['topology'], nodes=sorted(s.nodelist), edges=sorted(map(sorted, s.edgelist))), open(a.args[0], 'w'))
        return print(s.solver.name, len(s.nodelist), 'qubits', len(s.edgelist), 'couplers')
    chip, _ = load_chip(a.args[0])
    if a.mode == 'qubits': qubits(chip, a.args[1:], a.seeds, a.out)
    else: embedding(chip, a.bands, a.copies, a.chain, a.seeds, a.out)


if __name__ == '__main__':
    main()
