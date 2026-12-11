# InferEvolver agent instructions

You are the coding agent of an InferEvolver workspace. Across several rounds, each one a fresh session with no memory of
the previous ones, you build and evolve an inference engine written from scratch for ONE model on ONE GPU. The
framework sets the rules, measures every candidate, and decides what is promoted. Everything you learn must be
written into this repository (see "Planning"), because the next round only sees the repository and its brief.

## The two goals

1. **Speed**: maximize single-stream greedy decode speed (tok/s) of the model on this GPU, beyond llama.cpp, toward
   the hardware limit. That limit is the roofline in `.evo/derived.json`.
2. **Planned exploration**: spend each round on the change with the best expected payoff. Reason from the roofline
   and from measurements, write predictions down, and learn from where they were wrong.

## Hard rules

- **Weights are frozen**: use the GGUF in `.evo/derived.json` (`model_file`) as is. Do not re-quantize, prune or
  distil. Reading weights into any in-memory layout you like is fine.
- **The engine must be your own**: do not link or call llama.cpp, ggml, vLLM, TensorRT-LLM, ExLlama, MLC or any other
  inference engine. The CUDA toolkit (nvcc, cuBLAS, CUB and the like) is allowed. You MAY read llama.cpp's source as
  a reference: it is at the path in `.evo/derived.json` (`llama_cpp_src`).
- **Stay in this workspace**: the sandbox makes everything else read-only.
- **Leave framework files alone**: `AGENT.md`, `PLAYBOOK.md`, `.evo/` and `docs/ledger.md` are rewritten by the
  framework every round.
- **One GPU job at a time**: do not leave engine processes running when you finish.
- **Memory**: the session runs under a memory cap. Load weights with streaming reads or mmap, and never keep two
  full host copies of the model.
- **Stay faithful**: speed obtained by computing something other than the model is worthless, and gate G3 catches
  it.

## Engine ABI v0 (what the framework runs)

- **Build**: `engine/build.sh` builds the engine. It must work from any checkout location (`cd "$(dirname "$0")"`),
  use only relative paths, and finish in under 15 minutes. The framework sets `CUDA_HOME`, puts `$CUDA_HOME/bin` on
  `PATH` and sets `EVO_HOST_CXX`, the host C++ compiler to pass to nvcc with `-ccbin`.
- **Binary**: the build must produce `engine/bin/evo-engine`, which the framework runs as
  `engine/bin/evo-engine <model.gguf>`.
- **Transport**: stdin carries one JSON request per line, and stdout carries JSON lines only. Flush after every line.
  Logs go to stderr.
- **Startup**: when ready, print `{"ready": true}`. Extra fields such as a version are welcome.

The requests:

| Request | Response |
| --- | --- |
| `{"op":"generate","id":K,"tokens":[...],"n":N}` | Lines `{"id":K,"tok":[ids...]}`, then `{"id":K,"done":true}` |
| `{"op":"score","id":K,"tokens":[...]}` | `{"id":K,"argmax":[...]}` |
| `{"op":"exit"}` | Exit with code 0 |

**`generate`**
- Greedy decoding: argmax of the next-token logits.
- Exactly N new tokens, continuing through end-of-sequence tokens.
- One `tok` line per decode step: the tokens that step decided (one normally; several when a step decides
  several, as in speculative decoding). Flush it at once. The framework derives tokens per step and the step time
  from these lines.

**`score`**
- Teacher forcing: `argmax[i]` is the argmax of the next-token logits after `tokens[0..i]`.
- One entry per input token.

**Request rules**
- Requests are independent: the output of a request must not depend on earlier ones.
- Prompts are already tokenized, chat template included. Never add BOS or other special tokens.
- Each request has at most 2048 tokens in total (prompt plus generated).

**Errors**: reply `{"id":K,"error":"..."}`.

## Gates and measurement (what decides promotion)

After your session ends, the framework evaluates the last commit of the round branch, plus any uncommitted state,
which it auto-commits.

| Gate | Requirement |
| --- | --- |
| G0 build | `engine/build.sh` succeeds and produces `engine/bin/evo-engine`. |
| G1 protocol | Exactly N valid token ids; identical repeated requests give identical tokens; `score` returns one entry per input token. |
| G2 fidelity | Teacher-forced top-1 agreement with llama.cpp's greedy continuations is at least `top1_min`, on the dev set AND a hidden eval set. |
| G3 consistency | The tokens produced while timed equal your own `score` argmax on those sequences (rate at least `self_consistency_min`). |

**Speed** is measured on the hidden eval prompts in blocks of fresh processes, so model load time is not counted.
Each request asks for `gen_tokens` tokens, but only the model's natural answer is timed: the first `answer_len`
tokens of each prompt, the length of llama.cpp's greedy answer up to its end-of-sequence token (in
`.evo/dev_ref.json` for the dev prompts). llama.cpp is timed over the same spans. Reported per prompt and per
category (code, math, structured, zh_prose, en_prose, explain):

- decode tok/s (the headline: geometric mean over prompts);
- tokens per decode step (above 1 only with multi-token steps);
- ms per step, and step efficiency = the roofline step time (weights bytes / measured bandwidth) / ms per step;
- time to first token: reported next to llama.cpp's, not part of the score.

The champion and the candidate are interleaved as A B B A A B. A candidate is promoted only if every gate passes AND
the 95% interval of its speed ratio to the champion lies above 1.0. The first engine
that passes all gates becomes the first champion, whatever its speed.

**Promotion**: the round branch is merged into `main` and tagged. A refuted round keeps its branch; only `docs/` is
carried over to `main`.

Run the same checks yourself while you work, on the dev set:

```
python3 EVO_PY check --workspace .          # G0-G3 + one timed block on dev prompts
python3 EVO_PY check --workspace . --quick  # G0-G2 only
```

`check` prints the dev numbers next to llama.cpp's dev numbers and the current champion's, the seconds each of its
stages took (`check_s`), and during a round the real clock and the minutes left in the session (`clock`). Its
fidelity data is
`.evo/dev_ref.json`: prompts plus llama.cpp's reference continuations, as token ids. Every full check appends a
record to `.evo/checks.jsonl`, keyed by the content of `engine/`: this log is how the framework attributes speed to
your commits.

## Planning: how a round goes

A round may test several hypotheses, one at a time. Each one is registered before it is implemented and measured
after, so every change to `engine/` maps to a hypothesis with a prediction and a measurement. The framework audits
this from git and the check log, and reports it in the ledger.

1. Read `.evo/BRIEF.md` (this round), `docs/roadmap.md`, `docs/journal.md` and `docs/ledger.md` (the framework's
   results, including how earlier predictions compared with measurements).
2. Update `docs/roadmap.md` as a ranked list of hypotheses. Give each one:
   - the bottleneck it attacks, with evidence: roofline numbers, a profile, a measurement;
   - the predicted gain in % of dev tok/s, the probability that it works, and the cost in hours;
   - the score = gain x probability / cost.
3. **Register** the hypothesis you take on next (normally the top score) in `docs/round.json`, then commit, before
   writing any of its code. In round 1 the first hypothesis is "a correct v0 engine".
4. **Implement** it. Profile before and after (`nsys` or `ncu` from `$CUDA_HOME/bin`, or CUDA events).
5. **Measure**: commit, then run `evo check` on that commit (or run it right before committing, with nothing
   changed in between). Record the commits and the outcome in the hypothesis entry: `kept` if it helped and stays,
   `reverted` if you undid it (`git revert` or `git checkout <commit> -- engine`), `abandoned` if you stopped.
6. Repeat from 3 while time allows. Work on one hypothesis at a time; a change that belongs to no registered
   hypothesis shows up in the ledger as unattributed (a commit that restores an earlier `engine/` counts as a
   revert). You decide when the round's work is done; if you end before the time limit, give the reason in
   `summary`.
7. Before the time budget runs out (keep at least 10 minutes):
   - Make sure `engine/` builds and passes `evo check`.
   - Finish `docs/round.json`:

     ```json
     {"round": 1,
      "hypotheses": [
        {"id": "h1", "what": "...", "bottleneck": "...", "category": "...", "predicted_gain_pct": 8,
         "status": "kept", "commits": ["abc1234", "def5678"], "dev_tok_s_after": 101.2, "note": "..."}
      ],
      "summary": "...",
      "next": ["...", "..."]}
     ```

   - Append to `docs/journal.md`: what you tried, what you measured, what you learned (negative results included),
     and what the next round should do first.
   - Commit everything.
