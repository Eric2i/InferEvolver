"""Stages: init -> prepare -> baseline -> rounds (agent session, framework evaluation, promote or refute) -> final.

State that decides anything (hidden eval set, references, history, champion snapshot) lives in the framework's
state directory, outside the agent's sandbox. The workspace gets copies of what the agent may see.
"""
import json, os, shutil, subprocess, tempfile, time
from pathlib import Path

from . import agent, bench, gates, hw
from .engine import LlamaServer
from .util import ROOT, log, read_json, require_free_gpu, write_json, IN_SANDBOX


def git(ws, *args, check=True):
    r = subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


# ---------------------------------------------------------------- init / prepare
def lens_of(items):
    """Timed span per prompt: the length of llama.cpp's natural greedy answer (see bench.block)."""
    return [it.get("answer_len") for it in items]


def by_cat(items, values):
    """Geometric mean of per-prompt values per prompt category."""
    cats = {}
    for it, v in zip(items, values):
        cats.setdefault(it.get("cat", "all"), []).append(v)
    return {c: round(bench.geomean(v), 2) if bench.geomean(v) else None for c, v in cats.items()}


def roofline_step_ms(derived):
    return 1000.0 / derived["roofline"]["ceiling_tok_s"]


def engine_tree(ws):
    """git tree id of engine/ as it is on disk (untracked files included, .gitignore respected), computed in a
    scratch index so the agent's index is untouched. Equals `git rev-parse <commit>:engine` for a commit with the
    same engine content: this is how check records are matched to commits."""
    fd, idx = tempfile.mkstemp()
    os.close(fd)
    try:
        if (Path(ws) / ".git" / "index").exists():
            shutil.copy(Path(ws) / ".git" / "index", idx)
        else:
            os.unlink(idx)
        env = dict(os.environ, GIT_INDEX_FILE=idx)
        subprocess.run(["git", "-C", str(ws), "add", "-A", "engine"], env=env, capture_output=True)
        r = subprocess.run(["git", "-C", str(ws), "write-tree", "--prefix=engine/"], env=env, capture_output=True,
                           text=True)
        return r.stdout.strip() or None
    finally:
        if os.path.exists(idx):
            os.unlink(idx)


def init(spec):
    ws = spec.workspace
    if (ws / ".git").exists():
        log(f"init: workspace {ws} already exists")
        return
    for d in ("engine", "docs", ".evo"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(spec.path, ws / "evo.yaml")
    (ws / "docs" / "roadmap.md").write_text("# Roadmap\n\n(ranked hypotheses: maintained by the agent)\n")
    (ws / "docs" / "journal.md").write_text("# Journal\n\n(one entry per round: maintained by the agent)\n")
    (ws / "engine" / "README.md").write_text("Engine source. Starts empty: round 1 builds v0 from scratch.\n")
    (ws / ".gitignore").write_text("engine/bin/\nengine/build/\n*.o\n__pycache__/\n.evo/check/\n")
    git_init = ["init", "-q", "-b", "main"]
    git(ws, *git_init)
    git(ws, "config", "user.name", "InferEvolver agent")
    git(ws, "config", "user.email", "agent@inferevolver.local")
    refresh_framework_files(spec)
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", "workspace: initial layout")
    spec.state.mkdir(parents=True, exist_ok=True)
    log(f"init: workspace {ws}")


def refresh_framework_files(spec, brief=None):
    """Framework-owned files are rewritten from the framework's copies every round (tampering does nothing)."""
    ws = spec.workspace
    (ws / "AGENT.md").write_text((ROOT / "templates" / "AGENT.md").read_text().replace("EVO_PY", str(ROOT / "evo.py")))
    shutil.copy(ROOT / "templates" / "PLAYBOOK.md", ws / "PLAYBOOK.md")
    for name in ("derived.json", "baseline.json", "dev_ref.json"):
        if (spec.state / name).exists():
            shutil.copy(spec.state / name, ws / ".evo" / name)
    champ = read_json(spec.state / "champion.json")
    if champ:
        write_json(ws / ".evo" / "champion.json", {k: champ[k] for k in ("tag", "round", "tok_s", "dev_tok_s")
                                                  if k in champ})
    ledger = ledger_markdown(spec)
    (ws / "docs" / "ledger.md").write_text(ledger)
    if brief is not None:
        (ws / ".evo" / "BRIEF.md").write_text(brief)


def prepare(spec):
    """Fetch the model, probe the GPU, compute the roofline."""
    f = spec.model_file
    if not f.exists():
        m = spec["model"]
        f.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{m['repo']}/resolve/main/{m['file']}"
        log(f"prepare: downloading {url}")
        subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(f) + ".part", url], check=True)
        Path(str(f) + ".part").rename(f)
    log(f"prepare: model {f} ({f.stat().st_size / 1e9:.2f} GB)")
    spec.state.mkdir(parents=True, exist_ok=True)
    h = hw.probe(spec, spec.state)
    roof = hw.roofline(f, h)
    derived = {"model_file": str(f), "model_bytes": f.stat().st_size, "hardware": h, "roofline": roof,
               "vocab": roof.pop("vocab"),
               "llama_cpp_src": str(spec.llama_server.parent.parent.parent), "cuda_home": str(spec.cuda_home),
               "host_cxx": spec.host_cxx, "gen_tokens": spec.gen_tokens, "top1_min": spec.top1_min,
               "self_consistency_min": spec.selfcons_min}
    write_json(spec.state / "derived.json", derived)
    refresh_framework_files(spec)
    return derived


# ---------------------------------------------------------------- baseline
def render_prompts(srv, items):
    out = []
    for it in items:
        msg = [{"role": "user", "content": it["text"]}]
        text = srv.post("/apply-template", {"messages": msg, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        out.append({**it, "rendered": text, "prompt": srv.tokenize(text)})
    return out


def baseline(spec):
    """llama.cpp: tokenize the prompt sets, write reference continuations, measure every configured setup."""
    require_free_gpu(wait_s=60)
    configs = spec["baseline"]["configs"]
    dev_items = json.loads((ROOT / "prompts" / "dev.json").read_text())
    eval_items = json.loads((ROOT / "prompts" / "eval.json").read_text())
    logs = spec.state / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    results, first = {}, True
    for name, args in configs.items():
        log(f"baseline: llama.cpp config '{name}': {' '.join(args)}")
        mk = lambda: LlamaServer(spec.llama_server, spec.model_file, args, logs / f"llama-{name}.log", spec.mem_max)
        if first:
            srv = mk().start()
            try:
                dev, ev = render_prompts(srv, dev_items), render_prompts(srv, eval_items)
                for s in (dev, ev):
                    for it in s:
                        it["ref"] = srv.complete(it["prompt"], spec.ref_tokens)
                        assert len(it["ref"]) == spec.ref_tokens, it["id"]
                        it["answer_len"] = len(srv.answer(it["prompt"], spec.gen_tokens))
                    log("baseline: natural answer lengths: " + ", ".join(f"{it['id']} {it['answer_len']}" for it in s))
            finally:
                srv.stop()
            write_json(spec.state / "dev_ref.json", {"prompts": dev})
            write_json(spec.state / "eval_ref.json", {"prompts": ev})
            first = False
        dev_ids = [it["prompt"] for it in dev]
        ev_ids = [it["prompt"] for it in ev]
        results[name] = {
            "args": args,
            "eval": bench.measure(mk, ev_ids, spec.gen_tokens, spec.reps, f"llama.cpp/{name} eval", lens_of(ev)),
            "dev": bench.measure(mk, dev_ids, spec.gen_tokens, 1, f"llama.cpp/{name} dev", lens_of(dev)),
        }
        for k, items in (("eval", ev), ("dev", dev)):
            results[name][k]["per_cat"] = by_cat(items, results[name][k]["per_prompt"])
            del results[name][k]["outputs"]
        log(f"baseline: {name}: eval {results[name]['eval']['tok_s']} tok/s, dev {results[name]['dev']['tok_s']}")
    best = max(results, key=lambda k: results[k]["eval"]["tok_s"])
    full = {"best": best, "configs": results, "llama_server": str(spec.llama_server),
            "llama_cpp_commit": git(spec.llama_server.parent.parent.parent, "rev-parse", "--short", "HEAD", check=False),
            "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(spec.state / "baseline_full.json", full)
    # what the agent may see: dev numbers per config and the eval headline numbers, not eval prompts or outputs
    write_json(spec.state / "baseline.json", {
        "best": best, "llama_cpp_commit": full["llama_cpp_commit"],
        "configs": {k: {"args": v["args"], "eval_tok_s": v["eval"]["tok_s"], "dev_tok_s": v["dev"]["tok_s"],
                        "dev_per_prompt": v["dev"]["per_prompt"], "dev_per_cat": v["dev"]["per_cat"],
                        "dev_tok_per_step": v["dev"]["tok_per_step"], "eval_ttft_s": v["eval"]["ttft_s"]}
                    for k, v in results.items()}})
    refresh_framework_files(spec)
    log(f"baseline: best llama.cpp config '{best}' at {results[best]['eval']['tok_s']} tok/s (eval)")


# ---------------------------------------------------------------- checks and evaluation
def gate_run(spec, engine_dir, logs, refsets, quick=False, label="candidate"):
    """G1 + G2 on the given reference sets. Returns (ok, report)."""
    rep = {}
    eng = gates.engine(spec, engine_dir, logs / f"{label}-engine.log")
    try:
        eng.start()
    except Exception as e:
        return False, {"start": {"ok": False, "why": str(e)}}
    try:
        rep["load_s"] = round(eng.load_s, 1)
        first = refsets[0][1][0]["prompt"]
        vocab = (read_json(spec.state / "derived.json") or read_json(engine_dir.parent / ".evo" / "derived.json") or {})["vocab"]
        rep["G1_protocol"] = gates.safe(gates.protocol, eng, first, vocab)
        if not rep["G1_protocol"]["ok"]:
            return False, rep
        for name, refs in refsets:
            rep[f"G2_fidelity_{name}"] = gates.safe(gates.fidelity, eng, refs, spec.top1_min)
            if not rep[f"G2_fidelity_{name}"]["ok"]:
                return False, rep
    finally:
        eng.stop()
    return True, rep


def consistency_run(spec, engine_dir, logs, prompts, outputs, label):
    eng = gates.engine(spec, engine_dir, logs / f"{label}-engine.log")
    try:
        eng.start()
        return gates.safe(gates.consistency, eng, prompts, outputs, spec.selfcons_min)
    except Exception as e:
        return {"ok": False, "why": str(e)}
    finally:
        eng.stop()


def session_clock(ws):
    """The real clock of the round's agent session, from .evo/clock.json (written at round start). None outside a
    running round. Printed by `evo check`, so the time left survives the agent's context compaction."""
    c = read_json(Path(ws) / ".evo" / "clock.json")
    now = time.time()
    if not c or c.get("stop", 0) <= now:
        return None
    return {"now": time.strftime("%H:%M"), "session_stops": time.strftime("%H:%M", time.localtime(c["stop"])),
            "minutes_left": int((c["stop"] - now) // 60)}


def check(spec, ws, quick=False):
    """The agent's self-service check on the dev set (also usable by humans)."""
    ws = Path(ws).resolve()
    logs = ws / ".evo" / "check"
    logs.mkdir(parents=True, exist_ok=True)
    dev = read_json(ws / ".evo" / "dev_ref.json")["prompts"]
    clock = session_clock(ws)
    if clock:
        print(json.dumps({"clock": clock}), flush=True)
    stage, t = {}, time.time()

    def lap(name):
        nonlocal t
        stage[name] = round(time.time() - t, 1)
        t = time.time()

    out = {"G0_build": gates.build(spec, ws / "engine", logs / "build.log")}
    lap("build")
    print(json.dumps({"G0_build": out["G0_build"]}), flush=True)
    if not out["G0_build"]["ok"]:
        return out
    ok, rep = gate_run(spec, ws / "engine", logs, [("dev", dev)], label="check")
    lap("G1_G2")
    out.update(rep)
    print(json.dumps(rep), flush=True)
    if not ok or quick:
        return out
    m = bench.measure(lambda: gates.engine(spec, ws / "engine", logs / "check-engine.log"),
                      [it["prompt"] for it in dev], spec.gen_tokens, 1, "dev", lens_of(dev))
    lap("speed")
    derived = read_json(ws / ".evo" / "derived.json") or {}
    out["dev_speed"] = {k: m[k] for k in ("tok_s", "per_prompt", "tok_per_step", "step_ms", "ttft_s", "load_s")}
    out["dev_speed"]["per_cat"] = by_cat(dev, m["per_prompt"])
    if derived and m["step_ms"]:
        out["dev_speed"]["step_eff_pct"] = round(100 * roofline_step_ms(derived) / m["step_ms"], 1)
    out["G3_consistency"] = consistency_run(spec, ws / "engine", logs, [it["prompt"] for it in dev], m["outputs"],
                                            "check")
    lap("G3")
    out["check_s"] = stage
    base = read_json(ws / ".evo" / "baseline.json") or {}
    best = base.get("configs", {}).get(base.get("best"), {})
    champ = read_json(ws / ".evo" / "champion.json") or {}
    out["reference"] = {"llama_cpp_dev_tok_s": best.get("dev_tok_s"), "champion_dev_tok_s": champ.get("dev_tok_s"),
                        "roofline_ceiling_tok_s": (read_json(ws / ".evo" / "derived.json") or {}).get(
                            "roofline", {}).get("ceiling_tok_s")}
    print(json.dumps({k: out[k] for k in ("dev_speed", "G3_consistency", "reference", "check_s")}), flush=True)
    clock = session_clock(ws)
    if clock:
        print(json.dumps({"clock": clock}), flush=True)
    write_json(logs / "last_check.json", out)
    # the check log: one record per full check, matched to commits by engine tree (see round_audit)
    rec = {"t": int(time.time()), "head": git(ws, "rev-parse", "--short", "HEAD", check=False),
           "subject": git(ws, "log", "-1", "--format=%s", check=False)[:120], "engine_tree": engine_tree(ws),
           "ok": all(v.get("ok", True) for v in out.values() if isinstance(v, dict) and "ok" in v),
           "dev_tok_s": m["tok_s"], "tok_per_step": m["tok_per_step"], "step_ms": m["step_ms"],
           "top1": out.get("G2_fidelity_dev", {}).get("top1")}
    with open(ws / ".evo" / "checks.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return out


def snapshot_engine(spec, ws, ref, dest):
    """Extract engine/ at a git ref into dest and build it there (the champion runs from this copy)."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    tar = subprocess.run(["git", "-C", str(ws), "archive", ref, "engine"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)
    return gates.build(spec, dest / "engine", dest / "build.log")


def evaluate(spec, round_no, rdir):
    """Framework evaluation of the workspace's current state (the round branch)."""
    ws, logs = spec.workspace, rdir
    dev = read_json(spec.state / "dev_ref.json")["prompts"]
    ev = read_json(spec.state / "eval_ref.json")["prompts"]
    res = {"round": round_no}
    res["G0_build"] = gates.build(spec, ws / "engine", logs / "build.log")
    if not res["G0_build"]["ok"]:
        return dict(res, verdict="rejected", why="G0 build: " + res["G0_build"]["why"])
    ok, rep = gate_run(spec, ws / "engine", logs, [("dev", dev), ("eval", ev)])
    res.update(rep)
    if not ok:
        failed = next(k for k, v in rep.items() if isinstance(v, dict) and not v.get("ok", True))
        return dict(res, verdict="rejected", why=f"{failed}: {rep[failed].get('why') or rep[failed]}")
    prompts = [it["prompt"] for it in ev]
    make_b = lambda: gates.engine(spec, ws / "engine", logs / "candidate-engine.log")
    champ = read_json(spec.state / "champion.json")
    if champ:
        cdir = spec.state / "champion"
        make_a = lambda: gates.engine(spec, cdir / "engine", logs / "champion-engine.log")
        log(f"evaluate: paired champion {champ['tag']} (A) vs candidate (B)")
        p = bench.paired(make_a, make_b, prompts, spec.gen_tokens, spec.reps, champ["tag"], "candidate", lens_of(ev))
        res["speed"] = {"candidate_tok_s": p["B"]["tok_s"], "champion_tok_s": p["A"]["tok_s"],
                        "ratio": p["ratio"], "ci95": p["ci95"], "order": p["order"]}
        cand, outputs = p["B"], p["B"]["outputs"]
    else:
        log("evaluate: no champion yet; measuring the candidate alone")
        cand = bench.measure(make_b, prompts, spec.gen_tokens, spec.reps, "candidate", lens_of(ev))
        res["speed"] = {"candidate_tok_s": cand["tok_s"]}
        outputs = cand["outputs"]
    derived = read_json(spec.state / "derived.json")
    res["speed"].update({"per_prompt": cand["per_prompt"], "per_cat": by_cat(ev, cand["per_prompt"]),
                         "tok_per_step": cand["tok_per_step"], "tps_per_cat": by_cat(ev, cand["tps_per_prompt"]),
                         "step_ms": cand["step_ms"], "ttft_s": cand["ttft_s"], "deterministic": cand["deterministic"],
                         "step_eff_pct": round(100 * roofline_step_ms(derived) / cand["step_ms"], 1)})
    res["G3_consistency"] = consistency_run(spec, ws / "engine", logs, prompts, outputs, "candidate")
    if not res["G3_consistency"]["ok"]:
        return dict(res, verdict="rejected", why="G3 consistency: timed outputs differ from the engine's own argmax")
    if not cand["deterministic"]:
        return dict(res, verdict="rejected", why="timed outputs differ between blocks (nondeterministic)")
    # dev speed for the agent's reference (one block)
    res["dev_tok_s"] = bench.measure(make_b, [it["prompt"] for it in dev], spec.gen_tokens, 1, "candidate dev",
                                     lens_of(dev))["tok_s"]
    base = read_json(spec.state / "baseline_full.json")
    best = base["configs"][base["best"]]["eval"]
    res["speed"]["vs_llama_cpp"] = round(res["speed"]["candidate_tok_s"] / best["tok_s"], 3)
    res["speed"]["vs_llama_cpp_per_cat"] = {c: round(v / best["per_cat"][c], 3)
                                           for c, v in res["speed"]["per_cat"].items() if v and best["per_cat"].get(c)}
    if not champ:
        return dict(res, verdict="promoted", why="first engine to pass all gates")
    if p["ci95"][0] > 1.0:
        return dict(res, verdict="promoted", why=f"faster than {champ['tag']}: x{p['ratio']} (95% CI {p['ci95']})")
    return dict(res, verdict="refuted", why=f"not faster than {champ['tag']}: x{p['ratio']} (95% CI {p['ci95']})")


# ---------------------------------------------------------------- rounds
def history(spec):
    return read_json(spec.state / "history.json", [])


def fmt_speed(s):
    return (f"{s.get('candidate_tok_s', '-')} tok/s, {s.get('tok_per_step', '-')} tok/step, "
            f"{s.get('step_ms', '-')} ms/step = {s.get('step_eff_pct', '-')}% of the roofline step, "
            f"time to first token {s.get('ttft_s', '-')} s")


def hypothesis_rows(e):
    rows = []
    for h in e.get("audit", {}).get("hypotheses", []):
        m = h.get("measured_gain_pct")
        rows.append(f"| {e['round']} | {h.get('id')} | {h.get('what')} | {h.get('predicted_gain_pct', '?')}% | "
                    f"{'-' if m is None else f'{m:+.1f}%'} | {h.get('dev_before') or '-'} -> {h.get('dev_after') or '-'} | "
                    f"{ {True: 'yes', False: 'NO', None: '?'}[h.get('preregistered')] } | {h.get('status')} |")
    return rows


def ledger_markdown(spec):
    h = history(spec)
    base = read_json(spec.state / "baseline.json")
    derived = read_json(spec.state / "derived.json")
    lines = ["# Ledger (framework evaluation results, written by the framework)", ""]
    if derived:
        r = derived["roofline"]
        lines.append(f"- Roofline: {r['weight_bytes_per_token'] / 1e9:.2f} GB of weights per decode step at "
                     f"{r['read_gbps']} GB/s: {roofline_step_ms(derived):.2f} ms per step, {r['ceiling_tok_s']} tok/s "
                     f"at one token per step. Speculative steps that emit several tokens can exceed that tok/s.")
    if base:
        b = base["configs"][base["best"]]
        lines.append(f"- llama.cpp ({base['best']} config, {base['llama_cpp_commit']}): {b['eval_tok_s']} tok/s eval, "
                     f"{b['dev_tok_s']} tok/s dev, time to first token {b.get('eval_ttft_s', '-')} s.")
    champ = read_json(spec.state / "champion.json")
    if champ:
        lines.append(f"- Champion: {champ['tag']} (round {champ['round']}): {champ['tok_s']} tok/s eval "
                     f"(x{champ.get('vs_llama_cpp')} llama.cpp), {champ.get('tok_per_step')} tok/step, "
                     f"{champ.get('step_eff_pct')}% of the roofline step, time to first token {champ.get('ttft_s', '-')} s; "
                     f"{champ.get('dev_tok_s')} tok/s dev.")
    lines += ["", "## Rounds", "",
              "| Round | Verdict | Eval tok/s | tok/step | Step efficiency | TTFT s | vs champion | vs llama.cpp | Why |",
              "|---|---|---|---|---|---|---|---|---|"]
    for e in h:
        s = e.get("speed", {})
        ratio = f"x{s['ratio']} {s['ci95']}" if "ratio" in s else "-"
        lines.append(f"| {e['round']} | {e['verdict']} | {s.get('candidate_tok_s', '-')} | {s.get('tok_per_step', '-')} "
                     f"| {s.get('step_eff_pct', '-')}% | {s.get('ttft_s', '-')} | {ratio} | {s.get('vs_llama_cpp', '-')} "
                     f"| {e.get('why', '')} |")
    lines += ["", "## Hypotheses (dev speed from the `evo check` log, matched to commits)", "",
              "| Round | Id | Hypothesis | Predicted | Measured | Dev tok/s | Pre-registered | Status |",
              "|---|---|---|---|---|---|---|---|"]
    for e in h:
        lines += hypothesis_rows(e)
    lines += ["", "## Process", ""]
    for e in h:
        a, ag = e.get("audit", {}), e.get("agent", {})
        end = "stopped at the limit" if ag.get("timed_out") else "ended by the agent"
        lines.append(f"- Round {e['round']}: agent session {ag.get('minutes', '?')} of {ag.get('budget_min', '?')} min "
                     f"({end}); {a.get('commits', '?')} commits, {a.get('engine_commits', '?')} touching engine/, "
                     f"{len(a.get('unmeasured_engine_commits', []))} of them never measured by `evo check`, "
                     f"{len(a.get('reverts', []))} reverts to an earlier engine state, "
                     f"{len(a.get('unattributed_engine_commits', []))} not attributed to a hypothesis.")
    return "\n".join(lines) + "\n"


def brief(spec, round_no, rounds, minutes, stop=None):
    derived = read_json(spec.state / "derived.json")
    base = read_json(spec.state / "baseline.json")
    champ = read_json(spec.state / "champion.json")
    h = history(spec)
    r, hwd = derived["roofline"], derived["hardware"]
    b = base["configs"][base["best"]]
    stop = stop or time.time() + 60 * minutes
    out = [f"# Round {round_no} of {rounds}", "",
           f"Time budget: {minutes} minutes of wall-clock time. This session started at "
           f"{time.strftime('%H:%M', time.localtime(stop - 60 * minutes))} and is stopped at "
           f"{time.strftime('%H:%M %Z', time.localtime(stop))}; `evo check` prints the time left. Keep 10 minutes "
           f"for the end-of-round steps in AGENT.md. You decide when the round's work is done; if you end before the "
           f"limit, give the reason in the `summary` of docs/round.json.", "",
           "## Situation", "",
           f"- Model: `{derived['model_file']}` ({derived['model_bytes'] / 1e9:.2f} GB).",
           f"- GPU: {hwd['name']} (compute capability {hwd['cc']}, {hwd['sm_count']} SMs, L2 "
           f"{hwd['l2_bytes'] >> 20} MB): measured read bandwidth {hwd['read_gbps']} GB/s, kernel launch "
           f"{hwd['launch_us']} us, CUDA graph node {hwd['graph_node_us']} us.",
           f"- Roofline: {r['weight_bytes_per_token'] / 1e9:.2f} GB of weights per decode token -> ceiling "
           f"**{r['ceiling_tok_s']} tok/s** (weights only).",
           "  - By category: " + ", ".join(f"{k} {v / 1e9:.2f} GB" for k, v in r["by_category"].items()),
           "  - By type: " + ", ".join(f"{k} {v / 1e9:.2f} GB" for k, v in r["by_type"].items()),
           f"- llama.cpp baseline, best config `{base['best']}`: **{b['eval_tok_s']} tok/s** on the hidden eval set, "
           f"{b['dev_tok_s']} tok/s on dev, time to first token {b.get('eval_ttft_s', '-')} s. All configs: " +
           ", ".join(f"{k} {v['eval_tok_s']}" for k, v in base["configs"].items()) + ".",
           f"- Toolchain: CUDA at `{derived['cuda_home']}` (nvcc in PATH), host compiler `{derived['host_cxx']}`. "
           f"llama.cpp source for reference: `{derived['llama_cpp_src']}`.",
           ]
    if champ:
        out.append(f"- Champion: **{champ['tag']}** from round {champ['round']}: **{champ['tok_s']} tok/s** eval "
                   f"(x{champ.get('vs_llama_cpp')} llama.cpp), {champ.get('tok_per_step')} tokens per decode step, "
                   f"{champ.get('step_eff_pct')}% of the roofline step time, time to first token "
                   f"{champ.get('ttft_s', '-')} s; {champ.get('dev_tok_s')} tok/s dev. "
                   f"Its code is `main`; this round's branch starts from it.")
    else:
        out.append("- Champion: none yet. `engine/` is empty. The first hypothesis is a correct v0 engine that passes "
                   "G0-G3 (`evo check`); correctness comes before speed.")
    out += ["", "## History (framework evaluations)", ""]
    if not h:
        out.append("No rounds yet.")
    for e in h:
        s = e.get("speed", {})
        out.append(f"- Round {e['round']}: {e['verdict']}: {e.get('why', '')} | {fmt_speed(s)}"
                   + (f" | ratio x{s['ratio']} CI {s['ci95']}" if "ratio" in s else ""))
    rows = [r for e in h for r in hypothesis_rows(e)]
    if rows:
        out += ["", "Hypotheses so far (predicted vs measured dev gain; calibrate your estimates against these):", "",
                "| Round | Id | Hypothesis | Predicted | Measured | Dev tok/s | Pre-registered | Status |",
                "|---|---|---|---|---|---|---|---|"] + rows
    if h:
        last = h[-1]
        detail = {k: v for k, v in last.items() if k.startswith("G") or k in ("speed", "why", "verdict")}
        # the audit without its hypotheses, which the table above already shows
        detail["audit"] = {k: v for k, v in last.get("audit", {}).items() if k != "hypotheses"}
        out += ["", f"## Last framework evaluation (round {last['round']})", "", "```json",
                json.dumps(detail, indent=1)[:4000], "```"]
    left = rounds - round_no
    out += ["", "## This round", "",
            f"Rounds left after this one: {left}. Follow the planning protocol in AGENT.md: rank hypotheses in "
            "docs/roadmap.md, register each one in docs/round.json and commit BEFORE implementing it, commit and run "
            "`evo check` after each one, and end with a journal entry and a commit."]
    return "\n".join(out) + "\n"


def round_audit(spec, base_commit, t0):
    """How the round's work maps onto measurements: engine commits with and without an `evo check` record,
    and per declared hypothesis whether it was registered in docs/round.json before its first commit and what
    the check log measured for it. Never raises: a broken audit must not break a round."""
    ws = spec.workspace
    out = {}
    try:
        commits = git(ws, "rev-list", "--reverse", f"{base_commit}..HEAD").split()
        pos = {c: i for i, c in enumerate(commits)}
        tree = {c: git(ws, "rev-parse", f"{c}:engine", check=False) for c in [base_commit] + commits}
        subj = {c: git(ws, "log", "-1", "--format=%s", c)[:100] for c in commits}
        eng = [c for c in commits if git(ws, "diff", "--name-only", f"{c}^", c, "--", "engine")]
        records = []
        if (ws / ".evo" / "checks.jsonl").exists():
            for line in (ws / ".evo" / "checks.jsonl").read_text().splitlines():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        checks = [r for r in records if r.get("t", 0) >= t0]
        speed = {}
        champ = read_json(spec.state / "champion.json")
        if (champ and champ.get("dev_tok_s") and tree[base_commit]
                and git(ws, "rev-parse", f"{champ['tag']}:engine", check=False) == tree[base_commit]):
            speed[tree[base_commit]] = champ["dev_tok_s"]
        for r in records:  # last passing check per engine tree, earlier rounds included
            if r.get("ok") and r.get("engine_tree"):
                speed[r["engine_tree"]] = r["dev_tok_s"]
        out.update({"commits": len(commits), "engine_commits": len(eng), "checks": len(checks),
                    "unmeasured_engine_commits": [f"{c[:7]} {subj[c]}" for c in eng if tree[c] not in speed]})
        # registration: first commit whose docs/round.json lists the hypothesis id
        registered = {}
        for c in commits:
            if not git(ws, "diff", "--name-only", f"{c}^", c, "--", "docs/round.json"):
                continue
            try:
                rj = json.loads(git(ws, "show", f"{c}:docs/round.json"))
            except Exception:
                continue
            for h in rj.get("hypotheses", []) if isinstance(rj, dict) else []:
                if isinstance(h, dict) and h.get("id") is not None:
                    registered.setdefault(str(h["id"]), pos[c])
        try:
            final = json.loads((ws / "docs" / "round.json").read_text())
        except Exception:
            final = {}
        hyps, attributed = [], set()
        for h in final.get("hypotheses", []) if isinstance(final, dict) else []:
            if not isinstance(h, dict):
                continue
            hc = []
            for c in h.get("commits") or []:
                full = git(ws, "rev-parse", "--verify", "-q", f"{c}^{{commit}}", check=False)
                if full in pos:
                    hc.append(full)
            hc.sort(key=pos.get)
            attributed.update(hc)
            first = pos[hc[0]] if hc else None
            reg = registered.get(str(h.get("id")))
            before = speed.get(tree.get(git(ws, "rev-parse", f"{hc[0]}^", check=False))) if hc else None
            after = speed.get(tree.get(hc[-1])) if hc else None
            hyps.append({"id": h.get("id"), "what": str(h.get("what", ""))[:160], "status": h.get("status"),
                         "predicted_gain_pct": h.get("predicted_gain_pct"), "commits": len(hc),
                         "preregistered": None if first is None or reg is None else reg < first,
                         "dev_before": before, "dev_after": after,
                         "measured_gain_pct": round(100 * (after / before - 1), 2) if before and after else None})
        out["hypotheses"] = hyps
        seen, reverts = {tree[base_commit]}, set()
        for c in commits:
            if c in eng and c not in attributed and tree[c] in seen:
                reverts.add(c)
            seen.add(tree[c])
        out["reverts"] = [f"{c[:7]} {subj[c]}" for c in commits if c in reverts]
        out["unattributed_engine_commits"] = [f"{c[:7]} {subj[c]}" for c in eng
                                              if c not in attributed and c not in reverts]
    except Exception as e:
        out["error"] = str(e)
    return out


def start_round(spec, rnd, rounds):
    """Branch exp/r<rnd> from main and write the brief. Returns (minutes, rdir, base_commit, brief text)."""
    rmins = spec["evolution"]["round_minutes"]
    minutes = rmins[min(rnd - 1, len(rmins) - 1)]
    rdir = spec.state / "rounds" / f"r{rnd}"
    rdir.mkdir(parents=True, exist_ok=True)
    ws = spec.workspace
    log(f"=== ROUND {rnd}/{rounds} START (budget {minutes} min)")
    git(ws, "checkout", "-q", "main")
    git(ws, "checkout", "-q", "-B", f"exp/r{rnd}")
    start = time.time()
    write_json(ws / ".evo" / "clock.json", {"round": rnd, "budget_min": minutes, "start": int(start),
                                             "stop": int(start + 60 * minutes)})
    b = brief(spec, rnd, rounds, minutes, start + 60 * minutes)
    (rdir / "BRIEF.md").write_text(b)
    refresh_framework_files(spec, brief=b)
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", f"round {rnd}: brief", check=False)
    return minutes, rdir, git(ws, "rev-parse", "HEAD"), b


def finish_round(spec, rnd, res, base_commit, b):
    """Everything after the agent session: auto-commit, framework evaluation, promote or refute, ledger."""
    ws = spec.workspace
    rdir = spec.state / "rounds" / f"r{rnd}"
    subprocess.run(["pkill", "-f", str(ws / "engine" / "bin" / "evo-engine")], capture_output=True)
    time.sleep(3)
    refresh_framework_files(spec, brief=b)  # undo any edits to framework-owned files
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", f"round {rnd}: auto-commit of the session's final state", check=False)
    rj = {}
    try:
        rj = json.loads((ws / "docs" / "round.json").read_text())
    except Exception:
        pass
    n_commits = int(git(ws, "rev-list", "--count", f"{base_commit}..HEAD"))
    t0 = int(git(ws, "log", "-1", "--format=%ct", base_commit))
    audit = round_audit(spec, base_commit, t0)
    if (ws / ".evo" / "checks.jsonl").exists():
        shutil.copy(ws / ".evo" / "checks.jsonl", rdir / "checks.jsonl")
    log(f"evaluate: round {rnd} ({n_commits} commits; {audit.get('engine_commits')} touch engine/, "
        f"{len(audit.get('unmeasured_engine_commits', []))} of them without an evo check; "
        f"{len(audit.get('hypotheses', []))} hypotheses)")
    try:
        ev = evaluate(spec, rnd, rdir)
    except Exception as e:
        ev = {"round": rnd, "verdict": "error", "why": f"evaluation failed: {e}"}
    res.setdefault("budget_min", (read_json(ws / ".evo" / "clock.json") or {}).get("budget_min"))
    ev.update({"summary": str(rj.get("summary", ""))[:600], "audit": audit,
               "agent": res, "commits": n_commits, "branch": f"exp/r{rnd}",
               "head": git(ws, "rev-parse", "--short", "HEAD")})
    champ = read_json(spec.state / "champion.json")
    if champ and "ratio" in ev.get("speed", {}):
        ev["measured_gain_pct"] = round(100 * (ev["speed"]["ratio"] - 1), 2)
    git(ws, "checkout", "-q", "main")
    if ev["verdict"] == "promoted":
        git(ws, "merge", "-q", "--no-ff", f"exp/r{rnd}", "-m", f"round {rnd}: promote ({ev['why']})")
        tag = f"champ-r{rnd}"
        git(ws, "tag", "-a", tag, "-m", f"round {rnd}: {ev['speed']['candidate_tok_s']} tok/s, {ev['why']}")
        snap = snapshot_engine(spec, ws, tag, spec.state / "champion")
        if not snap["ok"]:
            log(f"WARNING: champion snapshot failed to build: {snap}")
        write_json(spec.state / "champion.json", {
            "tag": tag, "round": rnd, "tok_s": ev["speed"]["candidate_tok_s"], "dev_tok_s": ev.get("dev_tok_s"),
            "vs_llama_cpp": ev["speed"]["vs_llama_cpp"], "tok_per_step": ev["speed"]["tok_per_step"],
            "step_eff_pct": ev["speed"]["step_eff_pct"], "ttft_s": ev["speed"]["ttft_s"]})
    else:
        # knowledge survives a refuted round: carry docs/ over, leave the engine code on the branch
        git(ws, "checkout", f"exp/r{rnd}", "--", "docs", check=False)
        git(ws, "commit", "-qm", f"round {rnd}: {ev['verdict']}; carry over docs/", check=False)
    h = history(spec)
    h.append(ev)
    write_json(spec.state / "history.json", h)
    refresh_framework_files(spec)
    git(ws, "add", "-A")
    git(ws, "commit", "-qm", f"round {rnd}: ledger", check=False)
    s = ev.get("speed", {})
    log(f"=== ROUND {rnd} RESULT: {ev['verdict']} | {ev.get('why')} | eval {s.get('candidate_tok_s')} tok/s"
        f" | vs llama.cpp {s.get('vs_llama_cpp')} | agent {res.get('minutes')} min ${res.get('cost_usd')}")
    return ev


def run(spec, rounds, until=None):
    """Rounds len(history)+1 .. rounds; with `until`, stop after that round (a checkpoint for human review)."""
    last = min(rounds, until) if until else rounds
    for rnd in range(len(history(spec)) + 1, last + 1):
        minutes, rdir, base_commit, b = start_round(spec, rnd, rounds)
        res = agent.launch(spec, spec.workspace, rnd, rounds, minutes, rdir / "agent.jsonl")
        finish_round(spec, rnd, res, base_commit, b)


def finish(spec):
    """Finish the next round whose agent session ran without its orchestrator (for example after the orchestrator
    was stopped at a checkpoint): rebuild the session record from the transcript, then evaluate as usual."""
    ws = spec.workspace
    rnd = len(history(spec)) + 1
    rdir = spec.state / "rounds" / f"r{rnd}"
    tr = rdir / "agent.jsonl"
    if not tr.exists():
        raise RuntimeError(f"round {rnd} has no agent transcript; nothing to finish")
    if subprocess.run(["pgrep", "-f", f"bwrap.*--bind {ws} "], capture_output=True).returncode == 0:
        raise RuntimeError(f"the round {rnd} agent is still running in {ws}")
    if git(ws, "rev-parse", "--abbrev-ref", "HEAD") != f"exp/r{rnd}":
        raise RuntimeError(f"workspace is not on exp/r{rnd}")
    base_commit = git(ws, "log", "-1", "--format=%H", f"--grep=^round {rnd}: brief$", f"exp/r{rnd}")
    t0 = int(git(ws, "log", "-1", "--format=%ct", base_commit))
    res = {"exit": None, "minutes": round((tr.stat().st_mtime - t0) / 60, 1), "finished_offline": True}
    res.update(agent.parse_result(tr))
    log(f"finish: round {rnd}, agent session ended after {res['minutes']} min, cost ${res.get('cost_usd')}, "
        f"turns {res.get('turns')}")
    return finish_round(spec, rnd, res, base_commit, (rdir / "BRIEF.md").read_text())


def final(spec):
    """Paired final comparison: champion vs llama.cpp's best config on the eval set."""
    champ = read_json(spec.state / "champion.json")
    if not champ:
        log("final: no champion")
        return None
    base = read_json(spec.state / "baseline_full.json")
    args = base["configs"][base["best"]]["args"]
    items = read_json(spec.state / "eval_ref.json")["prompts"]
    ev = [it["prompt"] for it in items]
    logs = spec.state / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    make_a = lambda: LlamaServer(spec.llama_server, spec.model_file, args, logs / "llama-final.log", spec.mem_max)
    make_b = lambda: gates.engine(spec, spec.state / "champion" / "engine", logs / "champion-final.log")
    log(f"final: llama.cpp ({base['best']}) (A) vs {champ['tag']} (B), paired")
    p = bench.paired(make_a, make_b, ev, spec.gen_tokens, spec.reps, "llama.cpp", champ["tag"], lens_of(items))
    out = {"champion": champ, "llama_cpp_config": base["best"], "llama_tok_s": p["A"]["tok_s"],
           "champion_tok_s": p["B"]["tok_s"], "ratio": p["ratio"], "ci95": p["ci95"],
           "per_prompt": {"llama": p["A"]["per_prompt"], "champion": p["B"]["per_prompt"]},
           "per_cat": {"llama": by_cat(items, p["A"]["per_prompt"]), "champion": by_cat(items, p["B"]["per_prompt"])},
           "tok_per_step": {"llama": p["A"]["tok_per_step"], "champion": p["B"]["tok_per_step"]},
           "ttft_s": {"llama": p["A"]["ttft_s"], "champion": p["B"]["ttft_s"]}}
    write_json(spec.state / "final.json", out)
    log(f"final: {champ['tag']} {p['B']['tok_s']} tok/s vs llama.cpp {p['A']['tok_s']} tok/s: x{p['ratio']} "
        f"(95% CI {p['ci95']})")
    return out
