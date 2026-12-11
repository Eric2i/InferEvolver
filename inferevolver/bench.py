"""Measurement: blocks of fresh engine processes, interleaved A/B, bootstrap confidence intervals.

A block = start the engine, one warm-up request, every prompt once (n tokens each), stop. Paired comparisons
run blocks in the order A B B A A B ..., so drift (clocks, temperature, page cache) hits both sides equally.
"""
import math, random, statistics, time

from .util import log, require_free_gpu, IN_SANDBOX


def geomean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def block(make, prompts, n, lens=None):
    """One engine process: warm-up, then every prompt once. Timing covers the first lens[i] tokens of prompt i
    (the natural answer length; text past the model's end of answer is generated but not timed)."""
    lens = lens or [n] * len(prompts)
    eng = make().start()
    try:
        eng.generate(prompts[0], 32)  # warm-up, not timed
        gens = [eng.generate(p, n) for p in prompts]
    finally:
        eng.stop()
    spans = [g.span(L) or {"tok_s": None, "tok_per_step": None, "step_ms": None} for g, L in zip(gens, lens)]
    return {"rate": [s["tok_s"] for s in spans], "tps": [s["tok_per_step"] for s in spans],
            "step_ms": [s["step_ms"] for s in spans], "ttft": [g.ttft for g in gens],
            "outputs": [g.tokens for g in gens], "load_s": round(getattr(eng, "load_s", 0), 1)}


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summarize(blocks, n_prompts):
    per_prompt = [_med(b["rate"][i] for b in blocks) for i in range(n_prompts)]
    tps = [_med(b["tps"][i] for b in blocks) for i in range(n_prompts)]
    step_ms = [_med(b["step_ms"][i] for b in blocks) for i in range(n_prompts)]
    deterministic = all(b["outputs"] == blocks[0]["outputs"] for b in blocks)
    r = lambda x, d=2: round(x, d) if x is not None else None
    return {"tok_s": r(geomean(per_prompt)), "per_prompt": [r(x) for x in per_prompt],
            "tok_per_step": r(geomean(tps), 3), "tps_per_prompt": [r(x, 3) for x in tps],
            "step_ms": r(geomean(step_ms), 3), "step_ms_per_prompt": [r(x, 3) for x in step_ms],
            "ttft_s": round(statistics.median(t for b in blocks for t in b["ttft"]), 3),
            "blocks": [r(geomean(b["rate"])) for b in blocks], "deterministic": deterministic,
            "outputs": blocks[0]["outputs"], "load_s": blocks[0]["load_s"]}


def measure(make, prompts, n, reps, label, lens=None):
    if not IN_SANDBOX:
        require_free_gpu(wait_s=120)
    blocks = []
    for r in range(reps):
        blocks.append(block(make, prompts, n, lens))
        log(f"  {label} block {r + 1}/{reps}: {geomean(blocks[-1]['rate']):.2f} tok/s")
    return summarize(blocks, len(prompts))


def paired(make_a, make_b, prompts, n, pairs, label_a, label_b, lens=None):
    """Returns summaries of A and B plus the B/A speed ratio with a 95% bootstrap interval."""
    require_free_gpu(wait_s=120)
    order = []
    for i in range(pairs):
        order += ["A", "B"] if i % 2 == 0 else ["B", "A"]
    res = {"A": [], "B": []}
    for side in order:
        make, label = (make_a, label_a) if side == "A" else (make_b, label_b)
        res[side].append(block(make, prompts, n, lens))
        log(f"  {label} block {len(res[side])}/{pairs}: {geomean(res[side][-1]['rate']):.2f} tok/s")
    # ratio samples: prompt i, pair j
    ratios = [[res["B"][j]["rate"][i] / res["A"][j]["rate"][i] for j in range(pairs)] for i in range(len(prompts))
              if all(res[s][j]["rate"][i] for s in "AB" for j in range(pairs))]
    point = geomean([r for row in ratios for r in row])
    rng = random.Random(0)
    boots = []
    for _ in range(4000):
        rows = [ratios[rng.randrange(len(ratios))] for _ in ratios]
        boots.append(geomean([row[rng.randrange(pairs)] for row in rows for _ in range(pairs)]))
    boots.sort()
    return {"A": summarize(res["A"], len(prompts)), "B": summarize(res["B"], len(prompts)),
            "ratio": round(point, 4), "ci95": [round(boots[int(0.025 * len(boots))], 4),
                                                round(boots[int(0.975 * len(boots)) - 1], 4)],
            "order": "".join(order), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
