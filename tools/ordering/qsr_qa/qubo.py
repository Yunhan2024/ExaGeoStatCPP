#!/usr/bin/env python3
"""The QUBO of QSR's layout selection.

QSR cuts the domain into G bands; band g takes one layout o_g out of its candidates, and the layouts of all bands
together minimise
    E = sum_g lin[g][o_g] + sum_{g<h} cross[(g, h)][o_g, o_h]
(lin: cost inside a band, cross: cost between two bands; both from ../qsr.py, where a band is called a slab).

  candidates()   the layouts of every band that go into the QUBO (4 per band)
  band_chain()   our QUBO: domain-wall bits, couplings only between neighbouring bands, one wall penalty for all bands
  one_hot(), domain_wall_all_pairs()   the two usual ways to write the same choice, for the comparison of qubits only
  decode()       samples -> layouts"""
import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # tools/ordering: qsr.py, common.py
import qsr


def between(cross, g, h):
    """costs of the layouts of band g (rows) against the layouts of band h (columns)"""
    return cross[(g, h)] if g < h else cross[(h, g)].T


# ---------------- which layouts go into the QUBO ----------------
def twins(names, kept):
    """A regular grid of r x c tiles is among a band's layouts twice (rows first / columns first: the same tiles up to a
    few points on the cuts). Per band the copies that are not used to fill up: the one the pruning removed when it kept
    the other; the later one when it removed both"""
    out = []
    for g, ns in enumerate(names):
        grid = {}; drop = set(); keep = set(map(int, kept[g]))
        for o, nm in enumerate(ns):
            q = re.match(r'rows([xy])\[(.*)\]$', nm)
            if not q: continue
            c = [int(x) for x in q.group(2).split(',')]
            if len(set(c)) == 1: grid.setdefault((len(c), c[0]) if q.group(1) == 'x' else (c[0], len(c)), []).append(o)
        for pair in grid.values():
            if len(pair) < 2: continue
            a, b = pair[0], pair[1]
            if a in keep and b in keep: continue
            drop.add(a if b in keep else b)
        out.append(drop)
    return out


def near_copies(lin, cross, kept, g, near):
    """layouts of band g whose energy stays within `near` of one of the band's kept layouts, whatever kept layouts the
    other bands take"""
    G = len(lin); v = np.asarray(lin[g], dtype=float); best = np.full(len(v), np.inf)
    for c in map(int, kept[g]):
        hi = v - v[c]; lo = hi.copy()
        for h in range(G):
            if h == g: continue
            M = between(cross, g, h)[:, kept[h]]; D = M - M[c]; hi = hi + D.max(1); lo = lo + D.min(1)
        best = np.minimum(best, np.maximum(abs(hi), abs(lo)))
    return set(map(int, np.where(best <= near)[0])) - set(map(int, kept[g]))


def candidates(lin, cross, kept, names, m=4, near_pct=1.0):
    """Per band m layouts: the ones the exact dominance pruning keeps (kept; the optimum is among them, which one is not
    used) and, up to m, the other layouts with the lowest lower bounds. Not used to fill up: twin copies, and layouts
    within near_pct % of a band's mean energy of a kept layout (a near copy only splits the probability of the layout it
    copies)"""
    G = len(lin); lbs = []
    for g in range(G):
        lb = np.array(lin[g], dtype=float)
        for h in range(G):
            if h != g: lb = lb + between(cross, g, h)[:, kept[h]].min(1)
        lbs.append(lb)
    scale = qsr.energy(lin, cross, tuple(int(kept[g][int(np.argmin(lbs[g][kept[g]]))]) for g in range(G))) / G
    skip = twins(names, kept); out = []
    for g in range(G):
        near = near_copies(lin, cross, kept, g, near_pct / 100 * scale) if near_pct > 0 else set()
        rest = np.setdiff1d(np.arange(len(lbs[g])), list(map(int, kept[g])) + sorted(skip[g]) + sorted(near))
        rest = rest[np.argsort(lbs[g][rest], kind='stable')]
        out.append(sorted(list(map(int, kept[g])) + list(map(int, rest[:max(0, m - len(kept[g]))]))))
    return out


# ---------------- our QUBO ----------------
def wall_order(lin, cross):
    """The order of a band's layouts along its domain wall: by the first principal component of their costs against the
    other bands, so that layouts with similar costs are next to each other; the cheapest end first"""
    G = len(lin); out = []
    for g in range(G):
        S = [between(cross, g, h) for h in range(G) if h != g]; k = len(lin[g])
        key = sorted(range(k), key=lambda o: lin[g][o] + sum(M[o].mean() for M in S))
        if k < 3: out.append(key); continue
        F = np.concatenate([M - M.mean(1, keepdims=True) for M in S], axis=1); F = F - F.mean(0)
        u = np.linalg.svd(F, full_matrices=False)[0][:, 0]; rank = {o: r for r, o in enumerate(key)}
        if u[key[0]] > 0: u = -u
        out.append(sorted(range(k), key=lambda o: (round(float(u[o]), 9), rank[o])))
    return out


def reduce_to_chain(lin, cross, alive):
    """the costs on the layouts alive, with the bands that are not neighbours taken out of the couplings: their cost enters
    the two bands as its mean over the other band's layouts"""
    lr = [np.array(lin[g], dtype=float)[a] for g, a in enumerate(alive)]; cr = {}
    for (g, h), M in cross.items():
        B = np.array(M[np.ix_(alive[g], alive[h])], dtype=float)
        if h - g > 1: lr[g] = lr[g] + B.mean(1); lr[h] = lr[h] + B.mean(0); B = np.zeros_like(B)
        cr[(g, h)] = B
    return lr, cr


def wall_penalty(lr, cr, orders, factor):
    """one penalty for all bands: as an Ising coupling, factor x the largest coupling the costs put between two bits"""
    import dimod
    L0, Q0, _, _ = qsr.dw_qubo(lr, cr, orders, [0.0] * len(lr))
    J0 = dimod.BinaryQuadraticModel(L0, Q0, 0.0, dimod.BINARY).to_ising()[1]
    return 4.0 * factor * max((abs(v) for v in J0.values()), default=0.0)


def band_chain(lin, cross, alive, wall=1.5):
    """Our QUBO. A band with k layouts a_0 .. a_{k-1} (in wall order) has k - 1 bits d_i = [the band takes a layout >= i];
    the valid strings are 1..10..0 and every 0 followed by a 1 costs the wall penalty. Only neighbouring bands are coupled.
    Returns dict(alive: per band the layouts in wall order, L, Q, bits: per bit (band, wall position), offset, penalty)"""
    lr, cr = reduce_to_chain(lin, cross, alive); orders = wall_order(lr, cr); pen = wall_penalty(lr, cr, orders, wall)
    L, Q, bits, const = qsr.dw_qubo(lr, cr, orders, [pen] * len(lr))
    return dict(alive=[[alive[g][o] for o in orders[g]] for g in range(len(alive))], L=L, Q={k: v for k, v in Q.items() if v != 0.0},
                bits=bits, offset=const, penalty=pen)


# ---------------- the same choice written the usual ways (compared for qubits only, never sampled) ----------------
def domain_wall_all_pairs(lin, cross, alive, wall=1.5):
    """domain-wall bits as above, every pair of bands coupled (the full energy)"""
    lr = [np.array(lin[g], dtype=float)[a] for g, a in enumerate(alive)]
    cr = {(g, h): np.array(M[np.ix_(alive[g], alive[h])], dtype=float) for (g, h), M in cross.items()}
    orders = wall_order(lr, cr); pen = wall_penalty(lr, cr, orders, wall); L, Q, bits, const = qsr.dw_qubo(lr, cr, orders, [pen] * len(lr))
    return dict(L=L, Q={k: v for k, v in Q.items() if v != 0.0}, bits=bits, offset=const, penalty=pen)


def one_hot(lin, cross, alive):
    """one bit per layout, x[g, o] = 1 when band g takes layout o, penalty P (sum_o x[g, o] - 1)^2 per band, every pair of
    bands coupled. P: more than any one layout can cost, so that leaving a band empty never pays (costs are not negative)"""
    bits = [(g, i) for g, a in enumerate(alive) for i in range(len(a))]; pos = {b: k for k, b in enumerate(bits)}
    cost = [np.array(lin[g], dtype=float)[a] for g, a in enumerate(alive)]
    for (g, h), M in cross.items():
        B = M[np.ix_(alive[g], alive[h])]; cost[g] = cost[g] + B.max(1); cost[h] = cost[h] + B.max(0)
    P = float(max(c.max() for c in cost)); L = {}; Q = {}
    for g, a in enumerate(alive):
        for i, o in enumerate(a):
            L[pos[(g, i)]] = float(lin[g][o]) - P
            for j in range(i + 1, len(a)): Q[(pos[(g, i)], pos[(g, j)])] = 2 * P
    for (g, h), M in cross.items():
        for i, o in enumerate(alive[g]):
            for j, o2 in enumerate(alive[h]):
                if M[o, o2] != 0: Q[(pos[(g, i)], pos[(h, j)])] = float(M[o, o2])
    return dict(L=L, Q=Q, bits=bits, offset=P * len(alive), penalty=P)


# ---------------- samples -> layouts ----------------
def decode(S, bits, alive):
    """S: one row of 0/1 per sample, one column per bit of band_chain(). Returns (valid, choice): valid[s] is True when
    every band's string is 1..10..0; choice[s, g] is the layout of band g (meaningful where valid)"""
    G = len(alive); ok = np.ones((len(S), G), bool); choice = np.zeros((len(S), G), np.int64)
    for g in range(G):
        cols = [b for b, (g2, _) in enumerate(bits) if g2 == g]
        if cols: X = S[:, cols]; ok[:, g] = (np.diff(X, axis=1) <= 0).all(1); choice[:, g] = np.asarray(alive[g])[X.sum(1)]
        else: choice[:, g] = alive[g][0]
    return ok.all(1), choice
