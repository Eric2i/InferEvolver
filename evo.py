#!/usr/bin/env python3
"""InferEvolver v0.1: evolve a from-scratch inference engine for one model on one GPU with a coding agent.

  evo.py all      --spec S [--rounds N]   init + prepare + baseline + rounds + final (resumable)
  evo.py init     --spec S                create the workspace repository
  evo.py prepare  --spec S                download the model, probe the GPU, compute the roofline
  evo.py baseline --spec S                llama.cpp: references and baseline speed
  evo.py run      --spec S [--rounds N] [--until K]   evolution rounds (resumes after the last finished round;
                                          --until K stops after round K for review)
  evo.py finish   --spec S                evaluate a round whose agent session outlived its orchestrator
  evo.py final    --spec S                paired comparison of the champion against llama.cpp
  evo.py status   --spec S                ledger so far
  evo.py check    --workspace DIR [--quick]   dev-set gates and speed (what the agent runs)
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inferevolver import loop  # noqa: E402
from inferevolver.util import Spec, die, read_json, set_log  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "init", "prepare", "baseline", "run", "finish", "final", "status", "check"])
    ap.add_argument("--spec")
    ap.add_argument("--workspace")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--until", type=int)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    if a.cmd == "check":
        ws = Path(a.workspace or ".").resolve()
        if not (ws / "evo.yaml").exists():
            die(f"{ws} is not an InferEvolver workspace (no evo.yaml)")
        out = loop.check(Spec(ws / "evo.yaml"), ws, quick=a.quick)
        ok = all(v.get("ok", True) for v in out.values() if isinstance(v, dict) and "ok" in v)
        print("CHECK " + ("PASS" if ok else "FAIL"))
        sys.exit(0 if ok else 1)

    if not a.spec:
        die("--spec is required")
    spec = Spec(a.spec)
    set_log(spec.state / "evo.log")
    rounds = a.rounds or spec["evolution"]["rounds"]
    if a.cmd in ("init", "all"):
        loop.init(spec)
    if a.cmd in ("prepare",) or (a.cmd == "all" and not (spec.state / "derived.json").exists()):
        loop.prepare(spec)
    if a.cmd in ("baseline",) or (a.cmd == "all" and not (spec.state / "baseline.json").exists()):
        loop.baseline(spec)
    if a.cmd in ("run", "all"):
        loop.run(spec, rounds, a.until)
    if a.cmd == "finish":
        loop.finish(spec)
    if a.cmd in ("final", "all"):
        loop.final(spec)
    if a.cmd == "status":
        print(loop.ledger_markdown(spec))
        f = read_json(spec.state / "final.json")
        if f:
            print(json.dumps({k: f[k] for k in ("llama_tok_s", "champion_tok_s", "ratio", "ci95")}))


if __name__ == "__main__":
    main()
