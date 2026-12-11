#!/usr/bin/env python3
"""Audit how much of a timed 256-token generation lies past the model's natural end of answer.

The timing protocol asks for exactly n tokens. llama.cpp's ignore_eos masks EOS, so its text never ends; an engine
that follows the ABI ("generate exactly n tokens, ignore EOS") emits the EOS token and keeps going, into text that
is not part of any answer (often repetitive, which favours n-gram speculation). This tool runs an engine once over
the dev and eval prompts and reports, per prompt: the first EOS position, the tokens per decode step before and
after it, and decode tok/s over the natural answer only versus over all n tokens.

  python3 tools/eos_audit.py --spec SPEC --engine DIR [--out FILE]
"""
import argparse, json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inferevolver import gates  # noqa: E402
from inferevolver.util import Spec, read_json, require_free_gpu  # noqa: E402

EOS = {248046, 248044}  # <|im_end|>, <|endoftext|> (Qwen3.5 vocabulary)


def rate(chunks, upto):
    """decode tok/s over the chunks whose tokens all lie before position `upto` (same rule as Gen.decode_tok_s)."""
    kept, seen = [], 0
    for t, k in chunks:
        if seen + k > upto:
            break
        kept.append((t, k))
        seen += k
    if len(kept) < 2:
        return None
    return sum(k for _, k in kept[1:]) / (kept[-1][0] - kept[0][0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    spec = Spec(a.spec)
    require_free_gpu(wait_s=120)
    eng = gates.engine(spec, Path(a.engine).resolve(), spec.state / "logs" / "eos-audit.log").start()
    rows = []
    try:
        for setname in ("dev", "eval"):
            prompts = read_json(spec.state / f"{setname}_ref.json")["prompts"]
            eng.generate(prompts[0]["prompt"], 32)  # warm-up
            for it in prompts:
                g = eng.generate(it["prompt"], spec.gen_tokens)
                eos = next((i for i, t in enumerate(g.tokens) if t in EOS), None)
                pos, before, after = 0, [], []
                for _, k in g.chunks:
                    (before if eos is None or pos + k <= eos else after).append(k)
                    pos += k
                rows.append({"set": setname, "id": it["id"], "first_eos": eos,
                             "tok_s_all": round(g.decode_tok_s, 2),
                             "tok_s_answer": round(rate(g.chunks, eos), 2) if eos and rate(g.chunks, eos) else None,
                             "tok_per_step_answer": round(statistics.mean(before), 2) if before else None,
                             "tok_per_step_after_eos": round(statistics.mean(after), 2) if after else None})
    finally:
        eng.stop()
    for r in rows:
        print(json.dumps(r))
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
