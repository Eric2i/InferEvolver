#!/usr/bin/env python3
"""Simulate n-gram self-speculation on the dev reference continuations.
cost[T] = step time of a T-column verification step relative to T=1 (measure with EVO_STEPBENCH=1)."""
import json, math, os, sys
ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = json.load(open(os.path.join(ws, '.evo/dev_ref.json')))['prompts']
COST = {1: 1.0, 2: 1.062, 3: 1.263, 4: 1.497}   # EVO_STEPBENCH after h11/h12
def draft(ctx, Ns, D):
    for N in Ns:
        if len(ctx) <= N: continue
        key = ctx[-N:]
        for j in range(len(ctx) - N - 1, -1, -1):
            if ctx[j:j + N] == key:
                d = ctx[j + N:j + N + D]
                if d: return d
    return []
def sim(Ns, D):
    per = []
    for p in ref:
        seq = p['prompt'] + p['ref']; P = len(p['prompt']); i = P; cost = 0.0
        while i < len(seq):
            d = draft(seq[:i], Ns, D)
            acc = 0
            for k, t in enumerate(d):
                if i + k < len(seq) and seq[i + k] == t: acc += 1
                else: break
            cost += COST[len(d) + 1]; i += acc + 1
        per.append((len(seq) - P) / cost)
    return math.exp(sum(math.log(x) for x in per) / len(per)), per
for Ns in ([1], [2], [3], [2, 1], [3, 2], [3, 2, 1], [4, 3, 2]):
    for D in (1, 2, 3):
        g, per = sim(Ns, D)
        print(f"N={Ns} D={D}: geomean x{g:.3f}  " + ' '.join(f"{x:.2f}" for x in per))
