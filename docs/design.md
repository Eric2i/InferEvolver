# InferEvolver v0.1: design

InferEvolver gives a coding agent with a clean context one model and one GPU, and lets it write an inference engine from
scratch, then improve it round after round. The framework does everything around the agent:

- sets the rules;
- measures the baseline and the roofline;
- gates correctness;
- times engines fairly;
- decides promotion;
- records every attempt in git.

The design comes from flash-qwen4-infer, an earlier from-scratch CUDA engine for Qwen4-35B-A3B on the same GPU; its
lessons are the priors in [`templates/PLAYBOOK.md`](../templates/PLAYBOOK.md). This repository is the smallest
version that runs the loop end to end.

## Two goals

1. **Push performance to the engineering limit**: single-stream greedy decode on this GPU, faster than llama.cpp
   and close to the memory-bandwidth roofline.
2. **Planned exploration**: the agent ranks hypotheses from the roofline and from measurements, and writes down each
   one's predicted gain before building it. The framework holds those predictions against its own measurements.

v0.1 keeps only what serves these two goals:

| Kept | Role |
| --- | --- |
| Spec (`evo.yaml`) | model, GPU, baseline configs, fidelity thresholds, rounds and budgets |
| prepare | downloads the model, measures memory bandwidth and launch overhead, counts the bytes each token reads from the GGUF tensor table, and computes the roofline |
| baseline | times every llama.cpp config with the same client, keeps the fastest; generates the greedy reference continuations |
| Gates G0-G3 | build, protocol, fidelity to llama.cpp, self-consistency of the timed output |
| Measurement | fresh processes per block, champion and candidate interleaved A B B A A B, bootstrap 95% intervals, natural answers only, per-category reports |
| Rounds | a fresh agent session per round, in a sandbox; the planning protocol (register before implementing); promote or refute; git branches and tags |
| Process audit | `evo check` records are matched to commits by the content of `engine/`; the ledger lists every hypothesis with its prediction and measurement, and every engine change that was never measured or belongs to no hypothesis |

| Cut from v0.1 | Why |
| --- | --- |
| OpenAI-compatible API, web UI | not needed for the two goals; they can sit on the Engine ABI later |
| Other backends (HIP, Metal) | prove the loop on one NVIDIA GPU first |
| Task-level evaluation (MBPP+, MATH-500) | for milestone certification, not for one experiment |
| Experience library, transfer across projects | a static playbook ([`templates/PLAYBOOK.md`](../templates/PLAYBOOK.md)) stands in |
| Approval queue | one-time confirmations before a run (freeing the GPU, for example) |

## Flow

```
init ─ prepare ─ baseline ─┬─ round r: branch exp/r<r> from main, write the BRIEF
                           │    agent session (sandboxed, time- and budget-capped)
                           │    framework evaluation: G0 → G1 → G2 (dev + hidden eval) → timing → G3
                           │    promoted: merge into main, tag champ-r<r>
                           │    refuted: keep the branch, carry only docs/ back to main
                           └─ final: champion vs llama.cpp, paired
```

## Engine ABI v0

The full text the agent reads is in [`templates/AGENT.md`](../templates/AGENT.md).

- `engine/build.sh` produces `engine/bin/evo-engine <model.gguf>`.
- stdin carries one JSON request per line; stdout carries JSON lines only.
- `generate`: greedy, exactly `n` new tokens, one output line per decode step (one token normally, several when a
  step decides several, as in speculative decoding).
- `score`: teacher forcing; returns the argmax at every position.
- Tokenization and the chat template are the framework's job, so both engines see exactly the same token sequence.

| Request | Response |
| --- | --- |
| `{"op":"generate","id":K,"tokens":[...],"n":N}` | lines `{"id":K,"tok":[ids...]}`, then `{"id":K,"done":true}` |
| `{"op":"score","id":K,"tokens":[...]}` | `{"id":K,"argmax":[...]}` |
| `{"op":"exit"}` | exit with code 0 |

## Timing

- The client timestamps every chunk of tokens on arrival. Decode tok/s = tokens after the first chunk ÷ (last
  chunk − first chunk).
- **Only the model's natural answer is timed.** Each prompt counts its first `answer_len` tokens, the length of
  llama.cpp's greedy answer up to end-of-sequence, on both sides. What an engine generates past EOS (as the ABI
  asks) is not timed. In the first experiment, that repetitive tail inflated n-gram speculation by about 4%
  ([the story](../README.md#the-first-number-was-too-good)).
- The engine writes one line per decode step, which gives tokens per step and time per step. Step efficiency =
  roofline step time (weight bytes ÷ measured bandwidth) ÷ measured step time. With speculation, tok/s can exceed
  the one-token roofline; step efficiency cannot.
- Time to first token is reported next to llama.cpp's (in the brief and the ledger), not scored.
- Prompts: 12 dev and 12 eval, 2 per category (code, math, structured, zh_prose, en_prose, explain), all asking for
  long answers. Speed is reported per category, because what speculation gains depends on the content.
- llama.cpp is timed through its streaming `/completion` endpoint with the same client.
- Model load time is not counted.

## Gates

| Gate | Check | Requirement |
| --- | --- | --- |
| G0 | build | succeeds and produces `engine/bin/evo-engine` |
| G1 | protocol | the right number of tokens; repeated requests give identical output |
| G2 | fidelity | teacher-forced top-1 agreement with llama.cpp's greedy reference continuations ≥ 0.95, on dev and on the hidden eval set |
| G3 | self-consistency | the tokens generated while timed agree with the engine's own `score` argmax ≥ 0.98, so speed cannot come from emitting wrong tokens |

Why 0.95 for G2: in the self-test, llama.cpp agrees with its own reference continuations only 99.2–99.4% of the
time, because batched prefill and token-by-token decoding round differently at near-ties. An independent
implementation needs some margin.

## Isolation

- `systemd-run` caps memory.
- `bwrap` makes the whole file system read-only except the workspace. The framework's state directory (`state/`:
  references, history, archived runs) and `prompts/eval.json` are hidden inside the sandbox. That is as far as it
  goes: the target is engine performance, not a strict generalization test.
- A cleared environment and `--safe-mode`: the user's CLAUDE.md, skills, plugins, hooks and MCP servers are not
  loaded.
- `~/.claude/projects` is a throwaway directory, so no session memory carries over between rounds.
- A wall-clock timeout and `--max-budget-usd`. The brief states when the session started and when it stops; every
  `evo check` prints the real clock and the minutes left (`.evo/clock.json`), so the time survives context
  compaction. The agent may stop early, giving its reason in the `summary` of `docs/round.json`; the ledger records
  each round's minutes and how it ended.

## Planning protocol

- At the start of a round the agent reads the BRIEF: roofline, byte breakdown, baseline, champion, history, every
  hypothesis's prediction and measurement, and the framework's evaluation of the last round.
- It keeps `docs/roadmap.md` as a ranked list: gain × probability ÷ cost.
- A round can test several hypotheses, one at a time: register it in `docs/round.json` (with its predicted gain)
  and commit, then implement, commit and run `evo check`, then record the status (kept, reverted, abandoned) and
  its commits.
- Every `evo check` appends to `.evo/checks.jsonl`, keyed by the git tree of `engine/`, so the framework can tie
  dev speed to a commit. It also prints the seconds each stage took (`check_s`). G3 is the only gate on the
  `generate` path, where speculative decoding lives, so it stays in the check.
- At the end of a round the framework audits: whether each hypothesis was registered first and what it measured;
  which commits changed `engine/` without ever being measured; which changes belong to no hypothesis (a commit that
  restores an earlier `engine/` counts as a revert, not as unattributed work). The results go into the ledger and
  the next round's BRIEF.

## Git

- One `exp/r<N>` branch per round. The agent commits whenever it likes; the framework commits what is left when the
  session ends.
- Promoted: merged into `main` with `--no-ff` and an annotated tag.
- Refuted: the branch stays; `docs/` is carried back to `main`, so the knowledge is not lost.

## Usage

```sh
python3 evo.py all --spec examples/qwen3.5-9b-rtx5080.yaml       # the whole flow, resumable
python3 evo.py all --spec ... --until 1                         # stop after round 1 (a checkpoint), then the paired final
python3 evo.py finish --spec ...                                # evaluate a round whose orchestrator stopped mid-way
python3 evo.py status --spec examples/qwen3.5-9b-rtx5080.yaml    # the ledger
python3 evo.py check --workspace workspaces/<name>               # the agent's dev-set check
```

Requirements:

- Python 3 with PyYAML;
- a CUDA toolkit (its path goes in the spec);
- llama.cpp's `llama-server`;
- `bwrap` and `systemd-run`;
- the Claude Code CLI (`claude`).

The framework self-test runs two full rounds without calling a model API, with `tests/stub_agent.sh` as the agent
and `tests/fake_engine.py` as the engine:

```sh
EVO_AGENT_STUB=$PWD/tests/stub_agent.sh FAKE_LLAMA_SERVER=~/opt/llama.cpp/build/bin/llama-server \
  python3 evo.py run --spec tests/selftest.yaml
```

## Layout

```
evo.py                 CLI
inferevolver/              util / gguf / hw / engine / gates / bench / agent / loop
hw/probe.cu            bandwidth and launch-overhead microbenchmark
templates/             AGENT.md (the agent's rules and the ABI), PLAYBOOK.md (priors)
prompts/               dev.json (visible to the agent), eval.json (hidden from it)
examples/              spec examples
tests/                 the self-test's fake engine and stub agent
tools/eos_audit.py     how much of a timed generation lies past the natural end of the answer
results/               archived runs
state/<name>/          framework state: references, baseline, history, champion snapshots, agent transcripts (not in git)
workspaces/<name>/     the agent's workspace, its own git repository (not in git)
```
