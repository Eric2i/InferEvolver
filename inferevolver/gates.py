"""Gates. A candidate is timed only after it builds, speaks the protocol, and agrees with the reference model.

G0 build        engine/build.sh exits 0 and produces engine/bin/evo-engine
G1 protocol     ready line; generate returns exactly n valid token ids; repeated requests give identical output
G2 fidelity     teacher-forced top-1 agreement with llama.cpp's greedy reference >= fidelity.top1_min
G3 consistency  the tokens produced while being timed equal the engine's own teacher-forced argmax
                (>= fidelity.self_consistency_min), so speed cannot come from emitting wrong tokens
"""
import os, subprocess, time

from .engine import EngineError, EngineProc


def build_env(spec):
    env = dict(os.environ)
    env["CUDA_HOME"] = str(spec.cuda_home)
    env["PATH"] = f"{spec.cuda_home}/bin:" + env.get("PATH", "/usr/bin:/bin")
    env["LD_LIBRARY_PATH"] = f"{spec.cuda_home}/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["EVO_HOST_CXX"] = spec.host_cxx
    return env


def build(spec, engine_dir, log_path, timeout=1800):
    t0 = time.time()
    script = engine_dir / "build.sh"
    if not script.exists():
        return {"ok": False, "why": "engine/build.sh is missing", "s": 0}
    with open(log_path, "ab") as f:
        try:
            r = subprocess.run(["bash", str(script)], cwd=engine_dir, stdout=f, stderr=subprocess.STDOUT,
                               env=build_env(spec), timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"ok": False, "why": f"build timed out after {timeout} s", "s": timeout}
    s = round(time.time() - t0, 1)
    if r.returncode != 0:
        return {"ok": False, "why": f"build.sh exited {r.returncode}", "s": s}
    if not os.access(engine_dir / "bin" / "evo-engine", os.X_OK):
        return {"ok": False, "why": "engine/bin/evo-engine was not produced", "s": s}
    return {"ok": True, "s": s}


def engine(spec, engine_dir, log_path):
    return EngineProc([str(engine_dir / "bin" / "evo-engine"), str(spec.model_file)], cwd=engine_dir,
                      log_path=log_path, mem_max=spec.mem_max, env=build_env(spec))


def protocol(eng, prompt, vocab):
    a = eng.generate(prompt, 16)
    b = eng.generate(prompt, 16)
    if len(a.tokens) != 16:
        return {"ok": False, "why": f"asked for 16 tokens, got {len(a.tokens)}"}
    if any(not isinstance(t, int) or t < 0 or t >= vocab for t in a.tokens):
        return {"ok": False, "why": "token ids out of range"}
    if a.tokens != b.tokens:
        return {"ok": False, "why": "two identical requests gave different tokens (nondeterministic)"}
    s = eng.score(prompt + a.tokens)
    if len(s) != len(prompt) + 16:
        return {"ok": False, "why": f"score returned {len(s)} entries for {len(prompt) + 16} tokens"}
    return {"ok": True, "stray_stdout_lines": eng.junk}


def agreement(eng, items):
    """items: [(prompt ids, continuation ids)]. Fraction of continuation positions where the engine's
    teacher-forced argmax equals the continuation token."""
    hit = tot = 0
    per = []
    for prompt, cont in items:
        am = eng.score(prompt + cont)
        h = sum(1 for i, t in enumerate(cont) if am[len(prompt) - 1 + i] == t)
        per.append(round(h / len(cont), 4))
        hit += h
        tot += len(cont)
    return (hit / tot if tot else 0.0), per


def fidelity(eng, refs, top1_min):
    rate, per = agreement(eng, [(r["prompt"], r["ref"]) for r in refs])
    return {"ok": rate >= top1_min, "top1": round(rate, 4), "per_prompt": per, "min": top1_min}


def consistency(eng, prompts, outputs, minimum):
    rate, per = agreement(eng, list(zip(prompts, outputs)))
    return {"ok": rate >= minimum, "self_consistency": round(rate, 4), "per_prompt": per, "min": minimum}


def safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except EngineError as e:
        return {"ok": False, "why": str(e)}
