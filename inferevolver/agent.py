"""Launch one round of the coding agent: a fresh Claude Code session (no prior context) in a sandbox.

Isolation:
- systemd scope with a memory cap: an overrun kills only the agent and what it started;
- bubblewrap: the whole filesystem is read-only except the workspace, so the agent can neither touch the user's
  files nor the framework, its hidden eval set or its records;
- a clean environment and --safe-mode: no user CLAUDE.md, skills, plugins, hooks or MCP servers, and no session
  memory carried between rounds (~/.claude/projects is a throwaway tmpfs inside the sandbox);
- a wall-clock budget (timeout) and a spending cap (--max-budget-usd).
"""
import json, os, subprocess, time
from pathlib import Path

from .util import ROOT, capped, log

PROMPT = """You are the InferEvolver coding agent for round {round} of {rounds}. You start with no memory of earlier \
rounds: the repository is the memory. First read AGENT.md (standing rules, engine ABI, planning protocol), \
.evo/BRIEF.md (this round's situation and time budget) and PLAYBOOK.md, then work autonomously until the round's \
work is committed. Nobody will answer questions during the round; decide for yourself and write your reasoning \
into docs/."""


def launch(spec, ws, round_no, rounds, minutes, transcript):
    home = Path.home()
    a = spec.d.get("agent", {})
    claude = Path(os.path.realpath(subprocess.run(["bash", "-lc", "command -v claude"], capture_output=True,
                                                  text=True).stdout.strip()))
    path = f"{spec.cuda_home}/bin:{home}/.local/bin:/usr/local/bin:/usr/bin:/bin"
    sandbox = [
        "bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        "--bind", str(ws), str(ws),
        "--bind", str(home / ".claude"), str(home / ".claude"),
        "--bind", str(home / ".claude.json"), str(home / ".claude.json"),
        "--tmpfs", str(home / ".claude" / "projects"), "--tmpfs", str(home / ".cache"),
        "--tmpfs", str(ROOT / "state"), "--ro-bind", "/dev/null", str(ROOT / "prompts" / "eval.json"),
        "--die-with-parent", "--chdir", str(ws), "--clearenv",
        "--setenv", "HOME", str(home), "--setenv", "USER", os.environ.get("USER", "user"),
        "--setenv", "PATH", path, "--setenv", "LANG", "C.UTF-8", "--setenv", "TERM", "dumb",
        "--setenv", "CUDA_HOME", str(spec.cuda_home), "--setenv", "EVO_IN_SANDBOX", "1",
        "--setenv", "DISABLE_AUTOUPDATER", "1",
    ]
    cmd = [str(claude), "-p", PROMPT.format(round=round_no, rounds=rounds),
           "--model", a.get("model", "claude-opus-5-5"), "--effort", a.get("effort", "high"),
           "--safe-mode", "--strict-mcp-config", "--permission-mode", "bypassPermissions",
           "--output-format", "stream-json", "--verbose", "--max-budget-usd", str(a.get("max_budget_usd", 100))]
    stub = os.environ.get("EVO_AGENT_STUB")  # self-test: a script instead of the model, same sandbox
    if stub:
        cmd = ["bash", stub, str(ws), str(round_no)]
        sandbox += ["--setenv", "FAKE_LLAMA_SERVER", os.environ.get("FAKE_LLAMA_SERVER", "")]
    full = ["timeout", "--signal=TERM", "--kill-after=60", f"{minutes}m", *capped(sandbox + ["--"] + cmd, spec.mem_max)]
    log(f"agent: round {round_no}, budget {minutes} min, model {a.get('model', 'claude-opus-5-5')}")
    t0 = time.time()
    with open(transcript, "wb") as f:
        r = subprocess.run(full, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    res = {"exit": r.returncode, "minutes": round((time.time() - t0) / 60, 1), "timed_out": r.returncode == 124}
    res.update(parse_result(transcript))
    log(f"agent: round {round_no} ended after {res['minutes']} min, exit {res['exit']}, "
        f"cost ${res.get('cost_usd')}, turns {res.get('turns')}")
    return res


def parse_result(transcript):
    """The final stream-json line of a session is its result record: cost, turns, error state."""
    for line in reversed(Path(transcript).read_text(errors="replace").splitlines()):
        if line.startswith("{") and '"type":"result"' in line.replace(" ", ""):
            try:
                o = json.loads(line)
                return {"cost_usd": o.get("total_cost_usd"), "turns": o.get("num_turns"),
                        "subtype": o.get("subtype"), "is_error": o.get("is_error")}
            except json.JSONDecodeError:
                return {}
    return {}
