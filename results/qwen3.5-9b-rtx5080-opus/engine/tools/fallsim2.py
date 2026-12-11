import json, math, sys
from collections import Counter
ref = json.load(open('.evo/dev_ref.json'))['prompts']
C = {1: 9.899, 2: 10.218, 3: 10.497, 4: 11.145}
def ngram(ctx, DEP):
    L = len(ctx)
    for N in (3, 2, 1):
        if L <= N or DEP[N] <= 0: continue
        key = ctx[-N:]
        for j in range(L - N - 1, -1, -1):
            if ctx[j:j + N] == key:
                d = ctx[j + N:j + N + DEP[N]]
                if d: return d
    return []
def gapped(ctx, O, dmin):
    L = len(ctx); m = -min(O)
    for dl in range(dmin, L - m + 1):
        if all(ctx[L + o - dl] == ctx[L + o] for o in O): return [ctx[L - dl]]
    return []
def mkfb(pats, dmin=2, mode=True):
    def fb(ctx, P):
        for O in pats:
            d = gapped(ctx, O, dmin)
            if d: return d
        if mode:
            g = ctx[P:] or ctx
            return [Counter(g).most_common(1)[0][0]]
        return []
    return fb
def sim(fb, DEP={1: 2, 2: 2, 3: 3}):
    per = []; nfb = afb = 0
    for p in ref:
        seq = p['prompt'] + p['ref']; P = len(p['prompt']); i = P; cost = 0.0
        while i < len(seq):
            ctx = seq[:i]; d = ngram(ctx, DEP); f = False
            if not d and fb: d = fb(ctx, P); f = bool(d)
            acc = 0
            for k, t in enumerate(d):
                if i + k < len(seq) and seq[i + k] == t: acc += 1
                else: break
            if f: nfb += 1; afb += acc
            cost += C[len(d) + 1]; i += acc + 1
        per.append((len(seq) - P) / cost * 1000)
    return math.exp(sum(math.log(x) for x in per) / len(per)), nfb, afb
V = {
 'A s3,s,m': mkfb([(-3, -2), (-2,)]),
 'B 4,3,s,t3,m': mkfb([(-4, -3, -2), (-3, -2), (-2,), (-3,)]),
 'C s3,s,t3,m': mkfb([(-3, -2), (-2,), (-3,)]),
 'D s3,s,43,t3,m': mkfb([(-3, -2), (-2,), (-4, -3), (-3,)]),
 'E s3,s,m d1': mkfb([(-3, -2), (-2,)], dmin=1),
 'F s3,s,t3,t4,m': mkfb([(-3, -2), (-2,), (-3,), (-4,)]),
 'G s3,s (nomode)': mkfb([(-3, -2), (-2,)], mode=False),
}
for k, fb in V.items():
    g, n, a = sim(fb); print(f"{k:18s} {g:.2f}  fb {n} acc {a} ({100*a/max(1,n):.1f}%)")
best = []
for d1 in (1, 2, 3):
    for d2 in (1, 2, 3):
        for d3 in (2, 3):
            best.append((sim(V['A s3,s,m'], {1: d1, 2: d2, 3: d3})[0], (d1, d2, d3)))
best.sort(reverse=True); print('depths with A:', best[:5])
