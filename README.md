<p align="center"><a href="https://eric2i.com/InferEvolver/"><img src="assets/readme/hero.webp" width="820" alt="Pushing Inference Engines to the Limit. Your GPU can be more efficient than you think. InferEvolver uses AI to write a CUDA inference engine from scratch and keep optimizing it toward the roofline."></a></p>

<p align="center">
  <a href="https://eric2i.com/InferEvolver/"><img src="assets/btn-project-page.svg" height="38" alt="Project page"></a>
  <a href="results/"><img src="assets/btn-results.svg" height="38" alt="Results"></a>
  <a href="https://eric2i.com/blog/inferevolver/"><img src="assets/btn-blog.svg" height="38" alt="Blog post"></a>
</p>

<p align="center"><a href="https://eric2i.com/InferEvolver/"><img src="assets/readme/race.webp" width="100%" alt="Both engines answering the same code prompt (implement an LRU cache in Python), replayed at their recorded speed: llama.cpp 195 tok/s, done in 2.86 s; the InferEvolver engine 473 tok/s, done in 1.18 s. Tabs show the speedup in each domain: Code 2.43×, Math 2.54×, Chinese writing 2.20×, English writing 2.02×, Science 2.26×, Translation 2.65×."></a></p>

<p align="center"><a href="https://eric2i.com/InferEvolver/">Replay all six domains on the project page</a></p>

## Recipe

InferEvolver is a loop around a coding agent. You describe the target; the framework runs the agent in sandboxed rounds, checks every change it makes and keeps only what measures faster.

<p align="center"><img src="assets/readme/recipe.webp" width="100%" alt="A loop around the current CUDA inference engine, fed by a language model (the model to run) and your GPU (every version runs on it). Propose: the agent's idea and its expected gain. Write: the agent writes the CUDA. Check: does it agree with llama.cpp? Measure: is it faster on your GPU? A faster engine replaces the current one, a slower one is reverted. The engine is drawn as a stack with one layer per kept version. For Qwen4-35B-A3B on one RTX 5080 the loop went from 43 tok/s at v0 to 327–530 tok/s at v10, past llama.cpp (122–141) and the theoretical NTP bound (≈310): 2.34× llama.cpp, geometric mean of decode speed over six domains."></p>

<details>
<summary>What's inside a loop</summary>

InferEvolver is a loop around a coding agent. You name a model file and a GPU; the agent starts from an empty folder, writes an engine, shows that it agrees with llama.cpp, then changes it one hypothesis at a time. A change stays only if it measures faster and the output still agrees.

<p align="center"><img src="assets/loop.svg" width="100%" alt="A round: 1 Brief: roofline, byte budget, baseline, champion, and every past prediction next to its measurement. 2 Propose: rank hypotheses, commit one with its predicted gain before writing code. 3 Check: evo check after each commit runs gates G0-G3 and dev speed, keyed to the engine tree. 4 Measure: hidden eval prompts, fresh processes, interleaved A B B A A B; promoted only if the 95% interval of the speed ratio lies above 1.0."></p>

Each round is a new agent session in a sandbox, with no memory of earlier rounds: the repository is the memory. The agent never sees the hidden eval prompts, the reference outputs or the framework's state. The framework builds what the agent leaves behind, runs four gates, times it against the champion, and merges it into `main` only if it is faster with 95% confidence.

| Gate | Check |
|---|---|
| G0 | builds and produces the engine binary |
| G1 | the requested number of tokens; repeated requests give identical output |
| G2 | teacher-forced top-1 agreement with llama.cpp ≥ 0.95, on dev and on hidden eval prompts |
| G3 | the tokens it generated while timed agree with its own argmax ≥ 0.98 (no speed from wrong tokens) |

</details>

## General-purpose engines are not optimal

General engines serve every model on every GPU, so their kernels fit no single pair perfectly. An engine written for one model on one card can spend every byte of bandwidth on that model. Qwen4-35B-A3B is a 35B mixture of experts whose experts do not fit in the card's 16 GB.

<p align="center"><img src="assets/readme/why.webp" width="100%" alt="llama.cpp (general engine, this machine's fastest config) against the InferEvolver engine (written for Qwen4-35B-A3B on this RTX 5080). Memory: every layer's experts in host RAM with an 8 GiB cache of recently used experts in VRAM, against experts placed in VRAM by how often they are used, a per-layer cache for the rest, misses copied in from host RAM by a background thread. Kernels: general CUDA kernels shared by every model and GPU, against int8 dot-product kernels for every quantization in the file, fused, run as CUDA graphs. Drafting: the model's own MTP head with 2 drafts per step, against the same head with up to 3 drafts gated by its confidence, ranked through a 2-bit copy of the output head. Output: drafts verified in one batched step, against the same with the arithmetic of a single step, so the output is identical to plain greedy decoding. Speed: 145–218 tok/s by domain, below the theoretical NTP bound of ≈310 tok/s, against 312–554 tok/s, up to 4 tokens per pass. 1× against 2.34×."></p>

<sub>Theoretical NTP bound: next-token prediction (NTP) reads the weights once per token, so it cannot be faster than the card's measured read bandwidth over the weight bytes per token: 916.7 GB/s over 2.95 GB, ≈310 tok/s. KV-cache traffic and launch overhead come on top. Multi-token prediction (MTP) drafts tokens and verifies several in one pass, which is how the engine reaches 312–554 tok/s.</sub>

## Results

Qwen4-35B-A3B: a 35B mixture of experts (256 experts, 8 active) with Gated DeltaNet layers and an MTP head. Its 15 GB of expert weights do not fit on a 16 GB card beside everything else. Every line of the engine was written by the agent; both engines run on the same machine.

<p align="center"><img src="assets/readme/tiles.webp" width="100%" alt="InferEvolver vs llama.cpp: 2.34×, 413.0 vs 176.7 tok/s, geometric mean over six domains, median of 3 runs each. Peak decode speed: 554 tok/s on the math prompt, median of 3 runs; llama.cpp 218; theoretical NTP bound ≈310. Fidelity: 96.5% teacher-forced top-1 agreement with llama.cpp over 734 positions; MBPP+ and MATH-500 scores level with llama.cpp's."></p>

<p align="center"><img src="assets/qwen4.svg" width="100%" alt="Qwen4-35B-A3B on one RTX 5080, decode tok/s by domain, median of 3 runs, InferEvolver engine (MTP, ours) vs llama.cpp (MTP): Code 473 vs 194 (2.43×), Math 554 vs 218 (2.54×), Chinese writing 318 vs 145 (2.20×), English writing 312 vs 155 (2.02×), Science 380 vs 168 (2.26×), Translation 503 vs 190 (2.65×). Geometric mean 413 vs 177 tok/s, 2.34×."></p>

The speedup follows how predictable the text is: 83–95% of drafts are accepted in math, translation and code, 44% in open-ended writing.

<p align="center"><img src="assets/readme/ladder.webp" width="100%" alt="From the first correct engine to the final one: decode speed of each tagged version on the run's own benchmark (256 tokens after a short prompt, five prompts) against hours after v0. v0 43 tok/s, correct; v1 147; v2 184; v3 202; v4 with MTP drafts 261–292; v5 289–375; v6 300–400; v7 314–418; v8 317–425; v9 324–523; v10 327–530. llama.cpp with MTP: 122–141 tok/s; theoretical NTP bound ≈310."></p>

<p align="center">Every version on this chart is a tagged commit in <a href="https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080">InferEvolver-Qwen4-35B-A3B-RTX5080</a>.</p>

### Optimizations the agent found on its own

<p align="center"><img src="assets/readme/notes.webp" width="100%" alt="A correct engine first: v0, 43 tok/s with naive kernels, checked against llama.cpp. Int8 kernels on repacked weights: 43 → 121 tok/s. Hot experts cached in VRAM: 4.4 misses per token, 98.8% of the all-hit bound. CUDA graphs: no gain, the GPU, not launch overhead, was the bottleneck. Weights into L2 ahead of time: 185 → 196 tok/s. MTP self-speculation: first cut 201 tok/s, no gain; 261–292 once the verify step was fixed. A 2-bit copy of the output head for drafts: draft 0.64 → 0.36 ms, acceptance unchanged. MoE gate/up fused with down: slower, 379 → 354 tok/s on code, reverted. Up to 4 verified tokens per step: held-out prompts 405.5 → 428.1 tok/s."></p>

Most of the bytes read per token are not experts: the 8 routed experts are 0.52 GB of the 2.95 GB, the dense layers 1.88 GB. Caching experts could only remove the PCIe stalls; past the NTP bound of ≈310 tok/s the engine needed more than one token per pass over the weights.

<details>
<summary>All numbers, and how they were measured</summary>

| Domain | llama.cpp tok/s | InferEvolver tok/s | Speedup | Drafts accepted |
|---|---|---|---|---|
| Code | 194.5 | 472.9 | 2.43× | 83% |
| Math | 218.3 | 553.6 | 2.54× | 95% |
| Chinese writing | 144.7 | 317.7 | 2.20× | 44% |
| English writing | 154.7 | 312.1 | 2.02× | 44% |
| Science | 168.4 | 379.8 | 2.26× | 61% |
| Translation | 190.0 | 503.0 | 2.65× | 84% |
| **Geometric mean** | **176.7** | **413.0** | **2.34×** | |

| Benchmark | llama.cpp | InferEvolver | McNemar p |
|---|---|---|---|
| MBPP+ base (378) | 87.3% | 86.8% | 0.774 |
| MBPP+ base + plus (378) | 74.1% | 74.3% | 1.000 |
| MATH-500 (500) | 92.8% | 93.2% | 0.851 |

| Version | Hours after v0 | Plain tok/s | With MTP | What changed |
|---|---|---|---|---|
| [v0](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v0) | 0 | 43 | | from scratch: GGUF reader, quant decoders, decode engine; agrees with llama.cpp |
| [v1](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v1) | 0.3 | 147 | | repacked weights, int8 dp4a kernels, fusion, frequency-based expert placement |
| [v2](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v2) | 1.0 | 184 | | per-layer LRU expert cache in VRAM, host DMA thread |
| [v3](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v3) | 1.7 | 202 | | PDL and L2 weight prefetch, event-free cache handshake, CUDA graph |
| [v4](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v4) | 2.6 | 222 | 261–292 | MTP self-speculation, 2-token batched verification |
| [v5](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v5) | 8.0 | 232 | 289–375 | 2-bit proxy draft head, confidence-gated second draft |
| [v6](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v6) | 9.2 | 240 | 300–400 | batched verification kernels |
| [v7](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v7) | 9.9 | 244 | 314–418 | exact latency trims in the small kernels |
| [v8](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v8) | 10.0 | | 317–425 | GDN state replay records |
| [v9](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v9) | 15.0 | 248 | 324–523 | up to 4 verified tokens per step, draft gates tuned on held-out prompts |
| [v10](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080/tree/v10) | 22.7 | 248 | 327–530 | expert-cache coherence; 398 tok/s over five prompts |

Each engine runs behind its own OpenAI-compatible streaming endpoint; one client sends the same message, greedy, thinking off, up to 512 tokens, no prompt cache, one warm-up request, then 3 runs per prompt. Decode tok/s = (tokens − 1) ÷ (last chunk − first chunk). llama.cpp (`9b2d800`) runs this machine's production config: `--spec-type draft-mtp --spec-draft-n-max 2`, q8_0 KV cache, `--n-cpu-moe 40 --moe-cache-mib 8192`, `-fa on`, with the context cut from 131,072 to 4,096 to leave more VRAM for its expert cache. The engines are not bitwise equal (top-1 agreement 96.5%, mean KL 0.0266 against llama.cpp's CPU backend; llama.cpp's own CUDA backend: 0.022), so greedy text can part ways at a near-tie; speed is computed over each engine's own output. MBPP+ and MATH-500: greedy, thinking off, up to 2,048 tokens, the same token ids for both engines. Every streamed chunk with its timestamp is in [`results/qwen4-35b-a3b-rtx5080`](results/qwen4-35b-a3b-rtx5080).

InferEvolver produced this run end to end: a correct v0 checked against llama.cpp, then one change at a time, each version benchmarked and tagged. The agent wrote every line. The engine is exact up to 2,051 positions, so its context is 2,048 tokens. Its source is in [InferEvolver-Qwen4-35B-A3B-RTX5080](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080), one tagged commit per version from v0 to v10.

</details>

## Run it on your model and GPU

Write a spec for your model and card, then start the loop. It needs a CUDA toolkit, llama.cpp's `llama-server` as the reference, `bwrap` and `systemd-run` for the sandbox, and the Claude Code CLI.

```yaml
# spec.yaml, abridged; full examples in examples/
model:
  repo: your-org/your-model-GGUF     # the GGUF both engines read
  file: your-model-Q8_0.gguf
gpu:
  expect: RTX 5080                   # the card it will run on
baseline:
  llama_server: ~/opt/llama.cpp/build/bin/llama-server
evolution:
  rounds: 5
  round_minutes: [180, 90]           # v0 from scratch, then 90 min each
agent:
  model: claude-opus-5-5
  max_budget_usd: 100                # per round
```

```sh
pip install pyyaml
python3 evo.py all --spec spec.yaml      # prepare, baseline, every round, paired final (resumable)
python3 evo.py status --spec spec.yaml   # the ledger: every hypothesis, prediction, measurement
```

[`examples/qwen3.5-9b-rtx5080.yaml`](examples/qwen3.5-9b-rtx5080.yaml) is a full spec: the one behind the fully automated [Qwen3.5-9B run](results/qwen3.5-9b-rtx5080-opus). The framework, gates, timing and isolation are described in [`docs/design.md`](docs/design.md); the agent's rules and the engine ABI are in [`templates/AGENT.md`](templates/AGENT.md).

## Citation

```bibtex
@misc{xiong2026inferevolver,
  author       = {Zhen Xiong},
  title        = {{InferEvolver}: Pushing Inference Engines to the Limit},
  year         = {2026},
  howpublished = {\url{https://github.com/Eric2i/InferEvolver}},
  note         = {GitHub repository}
}
```

---

<sub>Related work: <a href="https://arxiv.org/abs/2502.10517">KernelBench</a> measures whether LLMs write efficient GPU kernels one at a time; <a href="https://arxiv.org/abs/2506.13131">AlphaEvolve</a> evolves programs with LLM-proposed changes scored by automatic evaluators. Baselines and reference outputs come from <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>.</sub>
