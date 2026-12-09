#!/usr/bin/env python3
"""Grid embedding for the block QUBO on Pegasus (no search at run time).

Pegasus qubits come in groups of four parallel qubits with the same span ("quads"): quad (u, w, k // 4, z). A run of
collinear quads is a wire that carries up to four bits side by side (bit i on qubit i of every quad of the run). A
vertical wire and a horizontal wire that cross are coupled bit to bit, all 16 couplers. The blocks form a grid; blocks
with g + j even become vertical wires, the others horizontal wires, so every pair of neighbouring blocks is one crossing.
Block (g, j) sits on line a*g + b*j + x0 (vertical) or c*g + d*j + y0 (horizontal) and takes the quads its crossings need.

usage: lattice.py chip CHIP.json [--qpu-name Advantage_system6]   the QPU's working graph (no QPU time)
       lattice.py table G J OUT.json                               the lattices of a G x J grid (qsr_qa.py does this itself)"""
import json, itertools, time
import numpy as np
import dwave_networkx as dnx

pc = time.perf_counter


class Chip:
    def __init__(self, nodes, edges, m=16):
        C = dnx.pegasus_coordinates(m); self.m = m; self.co = {q: C.linear_to_pegasus(q) for q in nodes}; self.at = {c: q for q, c in self.co.items()}
        self.adj = {q: set() for q in nodes}
        for a, b in edges: self.adj[a].add(b); self.adj[b].add(a)

    @classmethod
    def load(cls, path):
        d = json.load(open(path)); return cls(d['nodes'], [tuple(e) for e in d['edges']], d['topology']['shape'][0])

    @classmethod
    def ideal(cls, m=16):
        g = dnx.pegasus_graph(m); return cls(list(g.nodes), list(g.edges), m)

    def crossings(self):
        """(X, Y) -> [quads of vertical line X, quads of horizontal line Y, couplers] over the internal couplers"""
        out = {}
        for q, (u, w, k, z) in self.co.items():
            if u: continue
            for r in self.adj[q]:
                u2, w2, k2, z2 = self.co[r]
                if u2:
                    e = out.setdefault((3 * w + k // 4, 3 * w2 + k2 // 4), [set(), set(), 0]); e[0].add(z); e[1].add(z2); e[2] += 1
        return out


IDEAL = None


def wires(G, J, a, b, c, d, x0, y0, need, longest=3):
    """the quads of every block of a G x J grid, or None if two blocks collide or a wire is too long / off the chip"""
    W = {}; used = set()
    pos = lambda g, j: (a * g + b * j + x0, c * g + d * j + y0)
    for g in range(G):
        for j in range(J):
            u = (g + j) % 2; X, Y = pos(g, j); line = Y if u else X; zs = set()
            if not 0 <= line < 48: return None
            for g2, j2 in ((g + 1, j), (g - 1, j), (g, j + 1), (g, j - 1)):
                if not (0 <= g2 < G and 0 <= j2 < J): continue
                X2, Y2 = pos(g2, j2); e = need.get((X2, Y) if u else (X, Y2))
                if e is None or e[2] != 16: return None
                zs |= e[1] if u else e[0]
            zs = list(range(min(zs), max(zs) + 1))
            if len(zs) > longest: return None
            for z in zs:
                if (u, line, z) in used: return None
                used.add((u, line, z))
            W[(g, j)] = (u, line, zs)
    return W


def search(G, J, longest=3, span=3):
    """every lattice (a, b, c, d, x0, y0) that fits a G x J grid on an ideal chip, fewest quads first. Off line, once per
    grid shape: first the (a, b, c, d) that fit a 4 x 4 patch somewhere, then those with every offset on the full grid"""
    global IDEAL
    IDEAL = IDEAL or Chip.ideal().crossings(); fam = []; out = []
    for a, b, c, d in itertools.product(range(-span, span + 1), repeat=4):
        if a * d - b * c and any(wires(min(G, 4), min(J, 4), a, b, c, d, x0, y0, IDEAL, longest) for x0 in range(48) for y0 in range(48)): fam.append((a, b, c, d))
    for a, b, c, d in fam:
        lo = [min(v * (G - 1), 0) + min(w * (J - 1), 0) for v, w in ((a, b), (c, d))]; hi = [max(v * (G - 1), 0) + max(w * (J - 1), 0) for v, w in ((a, b), (c, d))]
        if hi[0] - lo[0] > 47 or hi[1] - lo[1] > 47: continue
        for x0 in range(-lo[0], 48 - hi[0]):
            for y0 in range(-lo[1], 48 - hi[1]):
                W = wires(G, J, a, b, c, d, x0, y0, IDEAL, longest)
                if W: out.append((sum(len(w[2]) for w in W.values()), (a, b, c, d, x0, y0)))
    return sorted(out)


# ---------------- from wires to qubits ----------------
ORDERS = ((0, 1, 2), (0, 1, 3), (2, 3, 0), (2, 3, 1), (1, 0, 2), (1, 0, 3), (3, 2, 0), (3, 2, 1))     # bits 1, 2 on a coupled pair of lines, bit 3 on another


def place(chip, G, J, lat, nbits=3):
    """one lattice on the real chip. Every block takes 3 of the 4 lines of its wire (bits 1 and 2 on two lines joined by
    a coupler, bit 3 on a third line, joined to bit 2 through one free crossing qubit); a block that the chip's missing
    qubits or couplers leave without a complete set gets no qubits (its layout is then fixed classically).
    Returns {(block, bit): qubits} and the blocks left out"""
    W = wires(G, J, *lat, IDEAL); adj = chip.adj; lines = {}
    for (g, j), (u, line, zs) in W.items():
        L = []
        for i in range(4):
            q = [chip.at.get((u, line // 3, 4 * (line % 3) + i, z)) for z in zs]
            L.append(q if None not in q and all(q[t + 1] in adj[q[t]] for t in range(len(q) - 1)) else None)
        lines[(g, j)] = L
    tied = lambda a, b: any(y in adj[x] for x in a for y in b)
    cfg = {}; out = []
    for g in range(G):
        for j in range(J):
            L = lines[(g, j)]; done = [(g2, j2) for g2, j2 in ((g - 1, j), (g, j - 1)) if (g2, j2) in cfg]
            for o in ORDERS:
                if any(L[i] is None for i in o) or not tied(L[o[0]], L[o[1]]): continue
                if all(tied(L[i], lines[n][i2]) for n in done for i in o for i2 in cfg[n]): cfg[(g, j)] = o; break
            else: out.append((g, j))
    used = {q for b, o in cfg.items() for i in o for q in lines[b][i]}; emb = {}
    for b in sorted(cfg):
        o = cfg[b]; c2, c3 = lines[b][o[1]], lines[b][o[2]]
        link = sorted(q for q in set().union(*(adj[x] for x in c2)) & set().union(*(adj[x] for x in c3)) if q not in used)
        if not link: out.append(b); continue
        used.add(link[0]); emb[(b, 0)] = lines[b][o[0]]; emb[(b, 1)] = c2; emb[(b, 2)] = c3 + [link[0]]
    for b in out:                                              # a block left out late frees nothing that others rely on
        for t in range(3): emb.pop((b, t), None)
    return emb, sorted(set(out))


def embed(chip, G, J, table, tries=12):
    """the lattice with the fewest blocks left out, among the `tries` lattices of the table that lose the fewest qubits
    to the chip's defects. table: the lattices that fit a G x J grid on an ideal chip (search(), once per grid shape)"""
    global IDEAL
    IDEAL = IDEAL or Chip.ideal().crossings(); cand = []
    for _, lat in table[:400]:                                # the table is sorted by quads: the 400 smallest
        W = wires(G, J, *lat, IDEAL)
        cand.append((sum(chip.at.get((u, line // 3, 4 * (line % 3) + i, z)) is None for u, line, zs in W.values() for z in zs for i in range(4)), sum(len(w[2]) for w in W.values()), lat))
    best = None
    for dead, quads, lat in sorted(cand)[:tries]:
        emb, out = place(chip, G, J, lat)
        if best is None or (len(out), quads) < best[0]: best = ((len(out), quads), emb, out, lat)
        if not out: break
    return best[1], best[2], best[3]


def verify(chip, emb, couplings):
    seen = set()
    for v, c in emb.items():
        assert c and not (set(c) & seen), ('qubit used twice', v); seen |= set(c); comp = {c[0]}; grow = True
        while grow:
            grow = False
            for x in c:
                if x not in comp and chip.adj[x] & comp: comp.add(x); grow = True
        assert len(comp) == len(c), ('chain not connected', v)
    for a, b in couplings: assert any(y in chip.adj[x] for x in emb[a] for y in emb[b]), ('no coupler', a, b)
    return len(seen)


if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'chip':
        from dwave.system import DWaveSampler
        q = DWaveSampler(solver=dict(name__regex=sys.argv[sys.argv.index('--qpu-name') + 1] if '--qpu-name' in sys.argv else 'Advantage_system6'))
        json.dump(dict(solver=q.solver.name, topology=q.properties['topology'], nodes=list(q.nodelist), edges=[list(e) for e in q.edgelist]), open(sys.argv[2], 'w'))
        print(f'{q.solver.name}: {len(q.nodelist)} qubits, {len(q.edgelist)} couplers')
    else:
        G, J = int(sys.argv[2]), int(sys.argv[3]); t = pc(); r = search(G, J); json.dump(r[:400], open(sys.argv[4], 'w')); print(f'{G} x {J}: {len(r)} lattices in {pc() - t:.1f} s; fewest quads {r[:3]}')
