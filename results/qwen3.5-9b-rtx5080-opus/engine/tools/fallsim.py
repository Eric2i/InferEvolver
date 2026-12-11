import json, math, sys
from collections import Counter
ref = json.load(open('.evo/dev_ref.json'))['prompts']
C = {1: 9.899, 2: 10.218, 3: 10.497, 4: 11.145}
DEP = {1: 2, 2: 2, 3: 3}
def ngram(ctx):
    L = len(ctx)
    for N in (3, 2, 1):
        if L <= N: continue
        key = ctx[-N:]
        for j in range(L - N - 1, -1, -1):
            if ctx[j:j + N] == key:
                d = ctx[j + N:j + N + DEP[N]]
                if d: return d
    return []
def fb_mode_all(ctx, P): return [Counter(ctx).most_common(1)[0][0]]
def fb_mode_gen(ctx, P):
    g = ctx[P:]
    return [Counter(g).most_common(1)[0][0]] if g else [Counter(ctx).most_common(1)[0][0]]
def fb_skip(ctx, P):   # match ctx[-2] then propose what came 2 after it
    if len(ctx) < 3: return []
    a = ctx[-2]
    for j in range(len(ctx) - 3, -1, -1):
        if ctx[j] == a and j + 2 < len(ctx) - 1: return [ctx[j + 2]]
    return []
def fb_none(ctx, P): return []
def sim(fb, tag):
    per = []; nfb = 0; afb = 0
    for p in ref:
        seq = p['prompt'] + p['ref']; P = len(p['prompt']); i = P; cost = 0.0
        while i < len(seq):
            ctx = seq[:i]; d = ngram(ctx); f = False
            if not d: d = fb(ctx, P); f = bool(d)
            acc = 0
            for k, t in enumerate(d):
                if i + k < len(seq) and seq[i + k] == t: acc += 1
                else: break
            if f: nfb += 1; afb += acc
            cost += C[len(d) + 1]; i += acc + 1
        per.append((len(seq) - P) / cost * 1000)
    g = math.exp(sum(math.log(x) for x in per) / len(per))
    print(f"{tag:10s} geomean {g:.2f} tok/s  fallback steps {nfb} accepted {afb} ({100*afb/max(1,nfb):.1f}%)  " + ' '.join(f"{x:.0f}" for x in per))
for fb, tag in ((fb_none, 'none'), (fb_mode_all, 'mode_all'), (fb_mode_gen, 'mode_gen'), (fb_skip, 'skip')):
    sim(fb, tag)
def fb_skip_mode(ctx, P): return fb_skip(ctx, P) or fb_mode_gen(ctx, P)
def fb_skip3(ctx, P):   # (ctx[-3], ctx[-2]) match -> token 3 after
    if len(ctx) < 4: return []
    a, b = ctx[-3], ctx[-2]
    for j in range(len(ctx) - 4, -1, -1):
        if ctx[j] == a and ctx[j+1] == b and j + 3 < len(ctx) - 1: return [ctx[j + 3]]
    return []
def fb_s3_s_m(ctx, P): return fb_skip3(ctx, P) or fb_skip(ctx, P) or fb_mode_gen(ctx, P)
def fb_skip_mode2(ctx, P):
    d = fb_skip(ctx, P) or fb_mode_gen(ctx, P)
    e = ngram(ctx + d)
    return d + e[:1]
print('---')
for fb, tag in ((fb_skip_mode, 'skip+mode'), (fb_s3_s_m, 's3+s+m'), (fb_skip_mode2, 'sm+ext1')):
    sim(fb, tag)
