#!/usr/bin/env python3
"""Quick dev harness: generate on dev prompts, compare with llama.cpp refs, time decode.
usage: tools/devtest.py [n_prompts] [n_gen] [--score] [--save FILE] [--cmp FILE]
Speed is tokens/s over the decode lines after the first (prefill) line; tok/step = tokens per tok line."""
import json, subprocess, sys, time, os, math
ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = json.load(open(os.path.join(ws, '.evo/dev_ref.json')))
model = json.load(open(os.path.join(ws, '.evo/derived.json')))['model_file']
args = [a for a in sys.argv[1:] if not a.startswith('--')]
opt = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
NP = int(args[0]) if args else 3
NG = int(args[1]) if len(args) > 1 else 64
p = subprocess.Popen([os.path.join(ws, 'engine/bin/evo-engine'), model], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
t0 = time.time(); print('ready:', p.stdout.readline().strip(), f'{time.time()-t0:.1f}s')
outs = {}; speeds = []
cmp = json.load(open(opt('--cmp'))) if opt('--cmp') else None
for k, pr in enumerate(ref['prompts'][:NP]):
    req = {'op': 'generate', 'id': k, 'tokens': pr['prompt'], 'n': NG}
    p.stdin.write(json.dumps(req) + '\n'); p.stdin.flush()
    toks, times, counts = [], [], []
    while True:
        line = json.loads(p.stdout.readline()); now = time.time()
        if line.get('done'): break
        if 'error' in line: print(line); break
        toks += line['tok']; times.append(now); counts.append(len(line['tok']))
    outs[pr['id']] = toks
    r = pr['ref'][:NG]
    match = next((i for i, (a, b) in enumerate(zip(toks, r)) if a != b), min(len(toks), len(r)))
    ntok = sum(counts[1:]); dt = times[-1] - times[0]
    tps = ntok / dt; speeds.append(tps)
    extra = ''
    if cmp is not None: extra = ' SAME' if cmp.get(pr['id']) == toks else ' DIFFERENT-FROM-CMP'
    print(f"{pr['id']:12s} div {match:3d}/{len(r)}  {tps:6.1f} tok/s  {ntok/max(1,len(counts)-1):.2f} tok/step  {dt/max(1,len(counts)-1)*1000:.2f} ms/step{extra}")
    if '--score' in sys.argv:
        seq = pr['prompt'] + pr['ref']
        p.stdin.write(json.dumps({'op': 'score', 'id': 's', 'tokens': seq}) + '\n'); p.stdin.flush()
        am = json.loads(p.stdout.readline())['argmax']
        P = len(pr['prompt'])
        agree = sum(am[P - 1 + i] == pr['ref'][i] for i in range(len(pr['ref']))) / len(pr['ref'])
        print(f"   teacher-forced top1 agreement {agree:.4f} over {len(pr['ref'])}")
print(f"geomean {math.exp(sum(math.log(x) for x in speeds)/len(speeds)):.2f} tok/s")
if opt('--save'): json.dump(outs, open(opt('--save'), 'w'))
p.stdin.write('{"op":"exit"}\n'); p.stdin.flush(); p.wait()
