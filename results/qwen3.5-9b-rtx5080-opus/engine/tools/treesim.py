#!/usr/bin/env python3
"""Round-3 estimate of TREE verification on dev refs (no Jacobi: it needs the model). Step cost = cost of a step
with that many columns (STEPBENCH after h30); a tree with a main chain (n-gram draft) plus alternative FIRST tokens
(distinct candidates: older n-gram followers, gapped cascade, generated mode) is verified in one step.
    python3 tools/treesim.py"""
import json, math, os
from collections import Counter
ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = json.load(open(os.path.join(ws, '.evo/dev_ref.json')))['prompts']
C = {1: 9.899, 2: 10.203, 3: 10.482, 4: 11.056, 5: 11.6, 6: 12.2}
DEP = {1: 2, 2: 2, 3: 3}
def ngram_all(ctx):
    """main chain (most recent match, longest N) + distinct first tokens of other matches (N=3..1, recency order)"""
    L = len(ctx); main = []; alts = []
    for N in (3, 2, 1):
        if L <= N: continue
        key = ctx[-N:]
        for j in range(L - N - 1, -1, -1):
            if ctx[j:j + N] == key and j + N < L:
                if not main: main = ctx[j + N:j + N + DEP[N]]
                else: alts.append(ctx[j + N])
    return main, alts
def gapped(ctx):
    L = len(ctx); out = []
    for O in ((-3, -2), (-2,)):
        m = -min(O)
        for dl in range(2, L - m + 1):
            if all(ctx[L + o - dl] == ctx[L + o] for o in O): out.append(ctx[L - dl]); break
    return out
def sim(nalt, tag):
    per = []
    for p in ref:
        seq = p['prompt'] + p['ref']; P = len(p['prompt']); i = P; cost = 0.0
        while i < len(seq):
            ctx = seq[:i]; main, alts = ngram_all(ctx)
            g = seq[P:i] or ctx
            cands = alts + gapped(ctx) + [Counter(g).most_common(1)[0][0]]
            if not main: main = [cands.pop(0)] if cands else []
            alt = []
            for c in cands:
                if len(alt) >= nalt: break
                if c not in alt and (not main or c != main[0]): alt.append(c)
            acc = 0
            if main and seq[i] == main[0]:
                for k, t in enumerate(main):
                    if i + k < len(seq) and seq[i + k] == t: acc += 1
                    else: break
            elif i < len(seq) and seq[i] in alt: acc = 1
            cost += C[1 + len(main) + len(alt)]; i += acc + 1
        per.append((len(seq) - P) / cost * 1000)
    print(f"{tag:24s} {math.exp(sum(math.log(x) for x in per) / len(per)):.2f}")
for k in (0, 1, 2): sim(k, f"main + {k} alt first tokens")
