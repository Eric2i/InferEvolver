#!/usr/bin/env python3
"""Simulate the engine's n-gram draft policy (per-N depth: depth[N] tokens behind an N-gram match, N = 3, 2, 1
tried in that order, most recent match) on the dev reference continuations, and rank depth triples.
Step costs in ms come from `EVO_STEPBENCH=1 engine/bin/evo-engine <model>`; pass them as arguments:
    python3 tools/depthsim.py 9.899 10.221 10.503 11.147
Output: relative tok/s (geomean over prompts, x1000/T1) of the current policy and the 6 best triples (d1, d2, d3)."""
import json, math, os, sys
ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = json.load(open(os.path.join(ws, '.evo/dev_ref.json')))['prompts']
c = [float(x) for x in sys.argv[1:5]] if len(sys.argv) >= 5 else [9.899, 10.221, 10.503, 11.147]
COST = {1: c[0], 2: c[1], 3: c[2], 4: c[3]}
CUR = (2, 2, 3)   # engine default spec_depth[1..3] after round 2
def draft(ctx, dep):
    L = len(ctx)
    for N in (3, 2, 1):
        if L <= N or dep[N] <= 0: continue
        key = ctx[-N:]
        for j in range(L - N - 1, -1, -1):
            if ctx[j:j + N] == key:
                d = ctx[j + N:j + N + dep[N]]
                if d: return d
    return []
def sim(dep):
    per = []
    for p in ref:
        seq = p['prompt'] + p['ref']; P = len(p['prompt']); i = P; cost = 0.0
        while i < len(seq):
            d = draft(seq[:i], dep); acc = 0
            for k, t in enumerate(d):
                if i + k < len(seq) and seq[i + k] == t: acc += 1
                else: break
            cost += COST[len(d) + 1]; i += acc + 1
        per.append((len(seq) - P) / cost)
    return math.exp(sum(math.log(x) for x in per) / len(per)) * 1000
res = sorted(((sim({1: a, 2: b, 3: d}), (a, b, d)) for a in (0, 1, 2, 3) for b in (1, 2, 3) for d in (1, 2, 3)), reverse=True)
print('current %s: %.2f' % (CUR, sim({1: CUR[0], 2: CUR[1], 3: CUR[2]})))
print('best: ' + '  '.join('%s %.2f' % (d, g) for g, d in res[:6]))
