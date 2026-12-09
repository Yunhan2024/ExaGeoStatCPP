#!/usr/bin/env python3
"""Embedding of the band-chain QUBO on a Pegasus QPU, built band by band from the structure of the QUBO: no search.

The QUBO's graph (qubo.band_chain, at most 4 layouts per band): a band has up to 3 wall bits d1 - d2 - d3 that form a
path, and every bit of a band is coupled to every bit of the next band (K3,3). Nothing else.

Pegasus is a grid of lines: every vertical line crosses every horizontal line once, a line is cut into qubits 12 crossings
long, and the coupler of a crossing joins the two qubits that meet there. Two parallel qubits are coupled only as an odd
pair (lines 2j, 2j+1) or as neighbours on the same line. So:
  a band      three parallel qubits, one per bit: an odd pair and a third line. Bands alternate vertical / horizontal, and
              the three qubits of a band cross the three qubits of the next band: the K3,3 costs nothing
  the path    d1 - d2 is the odd coupler; the third qubit reaches the pair through one more qubit that crosses both
  placement   band after band, depth first: the next band is a triple among the free qubits that cross all qubits of the
              band before (a set intersection). Broken qubits and couplers of the chip are stepped around the same way
  chain rule  chain_need(): how many qubits a bit gets. The band is placed first, then its chains are filled from the free
              neighbours, so every copy has all its qubits before the next copy is placed

  embed_qubo()        K copies of the QUBO on disjoint qubits
  minorminer_blocks() the standard route (a heuristic search for a minor, one search per block of the chip), for comparison
  fill_chains()       the chain rule applied to an embedding from elsewhere"""
import time
pc = time.perf_counter


class Chip:
    """the QPU's working graph: per qubit the orientation, the line, the qubits that cross it and the odd partner"""
    def __init__(self, nodes, edges, m=16):
        # Pegasus P_m: lines 12 w + k, qubit index ((u m + w) 12 + k)(m - 1) + z
        self.m = m; self.nodes = set(nodes); self.u = {}; self.line = {}; self.z = {}; self._starts = {}
        for q in nodes:
            r, z = divmod(q, m - 1); r, k = divmod(r, 12); u, w = divmod(r, m); self.u[q] = u; self.line[q] = 12 * w + k; self.z[q] = z
        self.cross = {q: set() for q in nodes}; self.odd = {}; self.adj = {q: set() for q in nodes}
        for a, b in edges:
            self.adj[a].add(b); self.adj[b].add(a)
            if self.u[a] != self.u[b]: self.cross[a].add(b); self.cross[b].add(a)
            elif self.line[a] != self.line[b]: self.odd[a] = b; self.odd[b] = a
        off = [[2, 2, 2, 2, 10, 10, 10, 10, 6, 6, 6, 6], [6, 6, 6, 6, 2, 2, 2, 2, 10, 10, 10, 10]]
        self.pos = {q: 12 * self.z[q] + off[self.u[q]][self.line[q] % 12] + 6 for q in nodes}      # middle of the qubit along its line

    def starts(self, n, order='centre'):
        """the bands a copy can start from (kept: the list depends on the chip only)"""
        if (n, order) not in self._starts: self._starts[(n, order)] = starts(self, n, order)
        return self._starts[(n, order)]


def crossing(chip, T, free, used=()):
    """the free qubits that cross every qubit of the band T"""
    C = None
    for t in T: C = chip.cross[t] if C is None else C & chip.cross[t]
    return {x for x in C if x in free and x not in used}


def next_bands(chip, T, n, free, used, prev):
    """the bands of n bits that can follow the band T. n = 3: an odd pair and a third qubit; n = 2: an odd pair; n = 1: one
    qubit. Ordered: the third line next to the pair first, then the pair the shortest step from the band two back (prev)"""
    C = crossing(chip, T, free, used); out = []; line = chip.line
    if n == 1: return sorted(((p,) for p in C), key=lambda t: (abs(line[t[0]] - prev) if prev is not None else 0, t))
    for p in C:
        q = chip.odd.get(p)
        if q is None or q not in C or line[q] < line[p]: continue
        if n == 2: out.append(((0 if prev is None else abs(line[p] - prev), p), (p, q))); continue
        for r in C:
            if r == p or r == q: continue
            out.append(((abs(line[r] - line[p]) > 3, 0 if prev is None else abs(line[p] - prev), abs(line[r] - line[p]), p, r), (p, q, r)))
    out.sort(key=lambda t: t[0]); return [t[1] for t in out]


def can_hold(chip, C, n):
    """can a band of n bits be made from the qubits C"""
    if n <= 1: return len(C) >= n
    return any(chip.odd.get(p) in C and (n == 2 or len(C) >= 3) for p in C)


def links(chip, bands, free):
    """the path inside every band of 3 bits: the third qubit r has to reach a qubit of the pair. First one free qubit per
    band that crosses r and one of the pair (a matching, so that two bands do not take the same qubit); a band whose
    crossing qubits are all taken by its two neighbours gets the shortest free path from r to the pair.
    Returns per band (the qubits that join r's chain, the qubits that join the chain of `other`, other) or None"""
    opts = []
    for T in bands:
        if len(T) != 3: opts.append(None); continue
        p, q, r = T; o = {}
        for other in (q, p):
            for h in chip.cross[r] & chip.cross[other] & free: o.setdefault(h, other)
        opts.append(o)
    owner = {}

    def augment(b, seen):
        for h in sorted(opts[b], key=lambda h: (len(chip.cross[h] & free), h)):
            if h in seen: continue
            seen.add(h)
            if h not in owner or augment(owner[h], seen): owner[h] = b; return True
        return False
    rest = [b for b, o in enumerate(opts) if o is not None and not augment(b, set())]
    out = [None] * len(bands)
    for h, b in owner.items(): out[b] = ([h], [], opts[b][h])
    fr = free - set(owner)
    for b in rest:
        p, q, r = bands[b]; par = {r: None}; front = [r]; hit = None
        for _ in range(4):
            nxt = []
            for x in front:
                for y in sorted(chip.adj[x]):
                    if y in (p, q): hit = (x, y); break
                    if y in fr and y not in par: par[y] = x; nxt.append(y)
                if hit: break
            if hit: break
            front = nxt
        if hit is None: return None
        path = []; x = hit[0]
        while x != r: path.append(x); x = par[x]
        path.reverse(); k = (len(path) + 1) // 2; out[b] = (path[:k], path[k:], hit[1]); fr -= set(path)
    return out


def grow(chip, sizes, free, start, budget):
    """one copy: bands of sizes[g] bits from the band `start`, depth first; then the links.
    Returns per band (qubits, link) or None. free is not changed"""
    G = len(sizes); left = [budget]

    def rec(g, bands, used, prevline):
        if g == G: return bands
        T = bands[-1]; u = 1 - chip.u[T[0]]
        for cand in next_bands(chip, T, sizes[g], free, used, prevline[u]):
            left[0] -= 1
            if left[0] < 0: return None
            used.update(cand)
            if g + 1 == G or can_hold(chip, crossing(chip, cand, free, used), sizes[g + 1]):
                pl = list(prevline); pl[u] = chip.line[cand[0]]
                got = rec(g + 1, bands + [cand], used, pl)
                if got is not None: return got
            used.difference_update(cand)
        return None

    pl = [None, None]; pl[chip.u[start[0]]] = chip.line[start[0]]
    bands = rec(1, [tuple(start)], set(start), pl)
    if bands is None: return None
    ls = links(chip, bands, free - {x for T in bands for x in T})
    return None if ls is None else list(zip(bands, ls))


def starts(chip, n, order='centre'):
    """bands a copy can start from (vertical bands). For 3 bits first the triples from which the chain grows without a
    step back on a chip without defects (the pair on lines 4j, 4j+1 and the third on line 4j-1 one cut further, or the
    pair on 4j+2, 4j+3 and the third on 4j+4 one cut back), then the others.
    order: 'centre' from the middle of the chip outwards; 'corner' from the corner the chain runs away from (a chain of
    more than about 60 bands does not fit from the middle); 'sweep' diagonal after diagonal (most copies on the chip)"""
    out = []; byline = {}; mid = 6 * chip.m; free = chip.nodes
    for p in free:
        if chip.u[p] == 0: byline.setdefault(chip.line[p], []).append(p)
    for p in free:
        if chip.u[p] != 0: continue
        key = (((chip.line[p] - chip.pos[p]) // 12, chip.line[p], chip.pos[p]) if order == 'corner' else ((chip.line[p] + chip.pos[p]) // 8, -chip.line[p], chip.pos[p]) if order == 'sweep'
               else (max(abs(chip.line[p] - mid), abs(chip.pos[p] - mid)) // 12, chip.line[p], chip.pos[p]))
        if n == 1: out.append(((0,) + key, (p,))); continue
        q = chip.odd.get(p)
        if q is None or q not in free or chip.line[q] < chip.line[p]: continue
        if n == 2: out.append(((0,) + key, (p, q))); continue
        for d in (2, 3, -1, -2):
            for r in byline.get(chip.line[p] + d, ()):
                if len(chip.cross[p] & chip.cross[q] & chip.cross[r] & free) < 6: continue
                good = (chip.line[p] % 4 == 0 and d == -1 and chip.pos[r] - chip.pos[p] == 4) or (chip.line[p] % 4 == 2 and d == 2 and chip.pos[r] - chip.pos[p] == -4)
                out.append(((0 if good else 1,) + key + (abs(d),), (p, q, r)))
    out.sort(); return [t[1] for t in out]


def embed(chip, sizes, copies=None, need=None):
    """Copies of the band chain on disjoint qubits: a list of embeddings {(band, bit): [qubits]}.
    sizes: bits per band, in the order of the bands (0 to 3; a band without a bit cuts the chain in two).
    copies None: as many as fit. need {(band, bit): n}: the bit's chain has at least n qubits; the link of a band goes to
    the end of its path that needs more, the rest is filled with free neighbours of the chain; a place that cannot give
    every bit its qubits is not used"""
    segs = []; cur = []; need = need or {}
    for g, n in enumerate(sizes):
        if n > 3: raise ValueError('at most 3 bits per band (4 layouts)')
        if n == 0:
            if cur: segs.append(cur); cur = []
        else: cur.append(g)
    if cur: segs.append(cur)
    free = set(chip.nodes); out = []
    order = 'sweep' if copies is None else 'corner' if max(map(len, segs), default=0) > 60 else 'centre'
    st = {n: chip.starts(n, order) for n in {sizes[sg[0]] for sg in segs}}; at = {n: 0 for n in st}     # a start that failed is not tried again
    while copies is None or len(out) < copies:
        emb = {}; fr = set(free); ok = True
        for sg in segs:
            sz = [sizes[g] for g in sg]; got = None; n0 = sz[0]
            while at[n0] < len(st[n0]) and got is None:
                s0 = st[n0][at[n0]]; at[n0] += 1
                if fr.issuperset(s0): got = grow(chip, sz, fr, s0, 4 * len(sz) + 50)
            if got is None: ok = False; break
            for g, (T, link) in zip(sg, got):
                if len(T) == 3:
                    p, q, r = T; mine, theirs, other = link; a, b = (p, q) if other == q else (q, p)      # the path a - b - r: a - b the odd pair, b the one r's chain reaches
                    e0, e2 = (0, 2) if need.get((g, 0), 1) <= need.get((g, 2), 1) else (2, 0)              # r and its link: the end that needs more qubits
                    emb[(g, e0)] = [a]; emb[(g, 1)] = [b] + theirs; emb[(g, e2)] = [r] + mine; fr -= {p, q, r} | set(mine) | set(theirs)
                else:
                    for i, x in enumerate(T): emb[(g, i)] = [x]
                    fr -= set(T)
        if not ok: break
        for v in sorted(emb, key=lambda v: -need.get(v, 1)):
            ch = emb[v]
            while len(ch) < need.get(v, 1):
                cand = {x for y in ch for x in chip.adj[y] if x in fr}
                if not cand: ok = False; break
                x = min(cand, key=lambda x: (len(chip.adj[x] & fr), x)); ch.append(x); fr.discard(x)
            if not ok: break
        if not ok: continue                                              # the next start (the qubits stay free)
        out.append(emb); free = fr
    return out


def embed_qubo(chip, bits, bands, copies=None, need=None):
    """for the QUBO of qubo.band_chain, bit b = bits[b] = (band, wall position): per copy {b: [qubits]}.
    need {b: n}: at least n qubits for bit b (chain_need)"""
    sizes = [sum(1 for g, _ in bits if g == s) for s in range(bands)]; first = {}
    for g, i in bits: first[g] = min(i, first.get(g, i))
    nd = {(g, i - first[g]): need[b] for b, (g, i) in enumerate(bits) if b in need} if need else None
    return [{b: e[(g, i - first[g])] for b, (g, i) in enumerate(bits)} for e in embed(chip, sizes, copies, need=nd)]


def chain_need(h, J, floor=2):
    """The chain rule: qubits per bit. The QPU takes fields up to 4 and couplings from -2 to +1 and scales the problem down
    until its largest term fits. A chain shares the field of its bit, so a bit whose field |h| is above 4 x the limit the
    couplings set, max(J+, J- / 2), gets ceil(|h| / that) qubits: then no field sets the scale. Every bit gets at least
    `floor` qubits. h, J: the Ising form of one copy"""
    lim = 4 * max(max(J.values()), -min(J.values()) / 2)
    return {b: max(floor, int(-(-abs(w) // lim)) if abs(w) > lim * (1 + 1e-9) else 1) for b, w in h.items()}


def verify(adj, couplings, emb):
    """chains disjoint and connected, and a coupler for every coupling"""
    seen = set()
    for v, ch in emb.items():
        assert not (set(ch) & seen) and all(c in adj for c in ch), ('qubit used twice or not on the chip', v); seen |= set(ch)
        comp = {ch[0]}; todo = [ch[0]]
        while todo:
            x = todo.pop()
            for y in ch:
                if y not in comp and y in adj[x]: comp.add(y); todo.append(y)
        assert len(comp) == len(ch), ('chain not connected', v)
    for a, b in couplings: assert any(y in adj[x] for x in emb[a] for y in emb[b]), ('no coupler', a, b)
    return True


# ---------------- the standard route, for comparison ----------------
def _minor(src, nodes, edges, seed, tries, timeout):
    import minorminer, networkx as nx
    tg = nx.Graph(); tg.add_nodes_from(nodes); tg.add_edges_from(edges); t = pc()
    e = minorminer.find_embedding(src, tg, random_seed=seed, tries=tries, threads=1, timeout=timeout); return e, pc() - t


def blocks(chip, K):
    """the chip cut into K lattice blocks"""
    import dwave_networkx as dnx
    rows = max(d for d in range(1, int(K ** 0.5) + 1) if K % d == 0); cols = K // rows; m = chip.m; co = dnx.pegasus_coordinates(m); bl = {}
    for q in chip.nodes:
        _, y, x, _, _ = co.linear_to_nice(q); bl.setdefault((min(rows - 1, y * rows // (m - 1)), min(cols - 1, x * cols // (m - 1))), []).append(q)
    return [sorted(v) for _, v in sorted(bl.items())]


def minorminer_blocks(chip, variables, couplings, K, seed=0, tries=3, timeout=8):
    """K copies with minorminer: the chip is cut into K lattice blocks and the QUBO's graph is searched for in every block,
    one process per block. Returns (the embeddings found {variable: [qubits]}, seconds summed over the blocks)"""
    import multiprocessing, networkx as nx
    src = nx.Graph(); src.add_nodes_from(variables); src.add_edges_from(couplings); jobs = []
    for k, qs in enumerate(blocks(chip, K)):
        inb = set(qs); jobs.append((src, qs, [(a, b) for a in qs for b in chip.adj[a] if a < b and b in inb], seed * 1000 + k, tries, timeout))
    with multiprocessing.get_context('fork').Pool(min(len(jobs), 24)) as pool: got = pool.starmap(_minor, jobs)
    return [e for e, _ in got if e and set(e) == set(variables)], sum(t for _, t in got)


def fill_chains(chip, embs, need):
    """the chain rule on embeddings from elsewhere: a chain shorter than need[bit] gets free neighbours of the chain. A copy
    with a chain that cannot be filled is left out (one short chain would set the scale of all copies). Returns the copies kept"""
    used = {q for e in embs for ch in e.values() for q in ch}; out = []
    for e in embs:
        e = {b: list(ch) for b, ch in e.items()}; ok = True
        for b in sorted(e):
            ch = e[b]
            while len(ch) < need[b]:
                cand = {x for q in ch for x in chip.adj[q] if x not in used}
                if not cand: ok = False; break
                x = min(cand, key=lambda x: (sum(1 for y in chip.adj[x] if y not in used), x)); ch.append(x); used.add(x)
        if ok: out.append(e)
    return out


def stats(embs):
    nq = [sum(map(len, e.values())) for e in embs]; ch = [len(c) for e in embs for c in e.values()]
    return dict(copies=len(embs), physical_qubits=sum(nq), qubits_per_copy=sum(nq) / len(nq) if nq else None, longest_chain=max(ch, default=None),
                chains_by_length={str(k): ch.count(k) for k in sorted(set(ch))})
