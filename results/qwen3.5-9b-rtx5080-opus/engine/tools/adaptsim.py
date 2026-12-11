#!/usr/bin/env python3
"""h36 sim: per-request adaptive n-gram draft depth on dev refs (n-gram + h28 fallback only; pool/Jacobi need the
engine). Rule: the 2nd (and 3rd) draft token behind an N-gram match is kept only while the request's running rate
of 'first k+1 n-gram draft tokens all correct' (shadow-measured even when not drafted) exceeds thr.
usage: python3 tools/adaptsim.py"""
import json, math, os
from collections import Counter
ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = json.load(open(os.path.join(ws, '.evo/dev_ref.json')))['prompts']
C = {1: 9.901, 2: 10.204, 3: 10.484, 4: 11.057}
DEP = {1: 2, 2: 2, 3: 3}
def ngram(ctx, dep):
    L = len(ctx)
    for N in (3, 2, 1):
        if L <= N: continue
        key = ctx[-N:]
        for j in range(L - N - 1, -1, -1):
            if ctx[j:j + N] == key:
                d = ctx[j + N:j + N + dep[N]]
                if d: return d, N
    return [], 0
def fb(ctx, P):
    L = len(ctx)
    if L >= 4:
        a, b = ctx[-3], ctx[-2]
        for j in range(L - 4, -1, -1):
            if ctx[j] == a and ctx[j+1] == b and j + 3 <= L - 2: return [ctx[j + 3]]
    if L >= 3:
        a = ctx[-2]
        for j in range(L - 3, -1, -1):
            if ctx[j] == a and j + 2 <= L - 2: return [ctx[j + 2]]
    g = ctx[P:]
    return [Counter(g).most_common(1)[0][0]] if g else []
def sim(thr2, thr3, prior=(1.0, 4.0), pern=False, verbose=False):
    per = []
    for p in ref:
        seq = p['prompt'] + p['ref']; P = len(p['prompt']); i = P; cost = 0.0
        st = {}   # key -> [drafts, ok2, ok3]
        while i < len(seq):
            ctx = seq[:i]; d, N = ngram(ctx, DEP)
            if d:
                k = N if pern else 0
                s = st.setdefault(k, [0, 0, 0])
                ok = 0
                for t in range(len(d)):
                    if i + t < len(seq) and seq[i + t] == d[t]: ok += 1
                    else: break
                r2 = (s[1] + prior[0]) / (s[0] + prior[1]); r3 = (s[2] + prior[0] * 0.5) / (s[0] + prior[1])
                keep = 1 + (r2 > thr2) + (r2 > thr2 and r3 > thr3)
                s[0] += 1; s[1] += ok >= 2; s[2] += ok >= 3
                d = d[:keep]
            else:
                d = fb(ctx, P)
            acc = 0
            for k_, t in enumerate(d):
                if i + k_ < len(seq) and seq[i + k_] == t: acc += 1
                else: break
            cost += C[len(d) + 1]; i += acc + 1
        per.append((len(seq) - P) / cost * 1000)
    g = math.exp(sum(math.log(x) for x in per) / len(per))
    if verbose: print(' '.join(f"{x:.1f}" for x in per))
    return g
print('fixed (2,2,3): %.2f' % sim(-1, -1, verbose=True))
print('depth 1 only : %.2f' % sim(2, 2, verbose=True))
for pern in (False, True):
    for thr2 in (0.02, 0.03, 0.04, 0.06, 0.08):
        for thr3 in (0.02, 0.04, 0.06, 0.1):
            print(f"pern={pern} thr2={thr2} thr3={thr3}: {sim(thr2, thr3, pern=pern):.2f}")
