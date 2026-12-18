# Qwen4-35B-A3B on an RTX 5080: InferEvolver engine v10

The InferEvolver engine for Qwen4-35B-A3B (UD-Q3_K_XL GGUF, no requantization) on one 16 GB RTX 5080 with 30 GB of DDR5. This folder holds the measurements. The engine's source, one tagged commit per version from v0 to v10, is in [InferEvolver-Qwen4-35B-A3B-RTX5080](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080).

| File | What it holds |
|---|---|
| [`speed.json`](speed.json) | the speed table below |
| [`streams/llama.json`](streams/llama.json), [`streams/inferevolver.json`](streams/inferevolver.json) | every run of every prompt: each streamed chunk with its arrival time, usage, server timings |
| [`quality/llama.scores.jsonl`](quality/llama.scores.jsonl), [`quality/inferevolver.scores.jsonl`](quality/inferevolver.scores.jsonl) | per-sample results on MBPP+ (378) and MATH-500 (500) |

## Speed by domain

Decode tok/s, median of 3 runs. "First run" is each prompt's first run after one warm-up request.

| Domain | llama.cpp | InferEvolver | Speedup | Time to first token, s (llama.cpp / InferEvolver) | First run (llama.cpp / InferEvolver) | Output tokens (llama.cpp / InferEvolver) | Drafts accepted |
|---|---|---|---|---|---|---|---|
| Code | 194.5 | 472.9 | **2.43×** | 0.23 / 0.10 | 164.5 / 454.8 | 512 / 512 | 83% |
| Math | 218.3 | 553.6 | **2.54×** | 0.25 / 0.12 | 187.4 / 537.6 | 512 / 512 | 95% |
| Chinese writing | 144.7 | 317.7 | **2.20×** | 0.18 / 0.06 | 125.6 / 311.8 | 361 / 402 | 44% |
| English writing | 154.7 | 312.1 | **2.02×** | 0.22 / 0.08 | 135.7 / 304.4 | 373 / 343 | 44% |
| Science | 168.4 | 379.8 | **2.26×** | 0.23 / 0.08 | 145.6 / 372.6 | 512 / 512 | 61% |
| Translation | 190.0 | 503.0 | **2.65×** | 0.26 / 0.14 | 151.7 / 479.8 | 142 / 141 | 84% |
| **Geometric mean** | **176.7** | **413.0** | **2.34×** | | | | |

The speedup follows the MTP draft acceptance rate. Math, translation and code are predictable (83–95% accepted, 2.4–2.65×); open-ended writing is not (44%, 2.0–2.2×).

**Configurations**

- **llama.cpp** `9b2d800`, this machine's production settings, its fastest configuration here: `--spec-type draft-mtp --spec-draft-n-max 2`, q8_0 KV cache, `--n-cpu-moe 40 --moe-cache-mib 8192`, `-fa on`. One change: context 4,096 instead of 131,072, which leaves more VRAM for its expert cache and favours llama.cpp.
- **InferEvolver engine v10** (`evo-engine`): MTP self-speculation, up to 4 verified tokens per step, context 2,048.

**Requests, the same for both**

- One client sends the same message to each engine's OpenAI-compatible `/v1/chat/completions` streaming endpoint.
- Greedy (temperature 0), thinking off, at most 512 output tokens, prompt cache off.
- One warm-up request per engine, then 3 runs per prompt.

**Timing**

- The client records the arrival time of every streamed chunk.
- Decode tok/s = (output tokens − 1) ÷ (last chunk time − first chunk time).
- Time to first token includes HTTP, template rendering and prefill. The prompts are 35–88 tokens, so it mostly reflects fixed overhead, not long-prompt prefill speed.

**Why the texts differ.** The two engines are not bitwise equal (top-1 agreement 96.5%), so greedy decoding can take different paths at a near-tie, and writing answers differ in length. Speed is computed over each engine's own output.

**A discarded recording.** The first InferEvolver recording ran against a server instance that was also serving other requests. One request queued for 6.4 s and every prompt's first run was about half speed; neither reproduced on a freshly started server. That recording was discarded as a whole. The client now checks for queueing: if client time to first token minus server prefill time exceeds 0.5 s, the run is repeated.

## Quality

Same model file, same prompt token ids (rendered with the model's chat template, thinking off), greedy, prompt + output ≤ 2,048 tokens; a sample that hits the cap is scored wrong. The llama.cpp reference here is `llama-server` with f16 KV, `-fa on`, `--n-cpu-moe 40`, no speculative decoding, repetition and DRY penalties off.

| Benchmark | llama.cpp | InferEvolver | Only llama.cpp right | Only InferEvolver right | McNemar p |
|---|---|---|---|---|---|
| MBPP+ base | 330/378 = 87.3% [83.6, 90.3] | 328/378 = 86.8% [83.0, 89.8] | 7 | 5 | 0.774 |
| MBPP+ base + plus | 280/378 = 74.1% [69.4, 78.2] | 281/378 = 74.3% [69.7, 78.5] | 5 | 6 | 1.000 |
| MATH-500 | 464/500 = 92.8% [90.2, 94.8] | 466/500 = 93.2% [90.6, 95.1] | 13 | 15 | 0.851 |

Brackets are Wilson 95% intervals; p is an exact two-sided McNemar test on the discordant pairs. No difference is detectable: every gap is at most 2 samples (0.53 points), and every p ≥ 0.77.

- MBPP+ (EvalPlus v0.2.0): the completion up to the first closing fence goes through `evalplus.sanitize` and `evalplus.evaluate`, in a sandbox with no network. MATH-500: `math_verify`.
- Truncated at 2,048: MBPP+ 1 vs 1; MATH-500 13 (llama.cpp) vs 14 (InferEvolver).
- Token-identical outputs: MBPP+ 8/378, MATH-500 42/500. Greedy paths part at the first near-tie (median first divergence: output token 35 on MBPP+, 28 on MATH-500), so this compares two equally valid samples of the same model, not identical texts.
- With MTP speculation the InferEvolver engine produced byte-identical output to its plain greedy decoding on all 878 prompts, so it has the same scores.

## Correctness

Teacher-forced against llama.cpp's CPU backend over 734 positions: mean KL 0.0266, top-1 agreement 96.5%. llama.cpp's own CUDA backend scores KL 0.022 on the same check. The engine is exact only up to 2,051 positions (beyond that the model's attention selects a sparse subset, which InferEvolver does not implement), hence its 2,048-token context.

## Versions

Plain and MTP decode speed from the run's own benchmark (256 tokens after a short prompt, steady state), with hours since v0.

| Version | Hours | Plain tok/s | With MTP | What changed |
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

Eleven versions, v0 to v10, all produced by InferEvolver; the agent wrote every line.

## Limits

- One machine, one model, one stream at a time.
- Speed is the median of 3 runs per prompt, unpaired, over 6 prompts, not the paired A B B A A B timing on hidden prompts used for the Qwen3.5-9B run.
- Context limited to 2,048 tokens.
