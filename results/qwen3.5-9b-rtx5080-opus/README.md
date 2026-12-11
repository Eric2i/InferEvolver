# Qwen3.5-9B Q8_0 on RTX 5080, coding agent Claude Opus 5.5 (claude -p)

The framework code in this repository is the code that ran this experiment (rules: natural-answer timing, step
metrics, preregistered hypotheses with the check-log audit, session clock in `evo check`). Rounds 1-2 ran on
2026-12-10, rounds 3-5 on 2026-12-11.

| Round | Agent time | Verdict | Eval tok/s | vs champion | vs llama.cpp (paired final) |
| --- | --- | --- | --- | --- | --- |
| 1 | 86.4 of 180 min | promoted (champ-r1) | 112.82 | - | x1.204 [1.138, 1.283] |
| 2 | 45.0 of 90 min | promoted (champ-r2) | 117.14 | x1.038 [1.019, 1.059] | x1.246 [1.158, 1.353] |
| 3 | 45.8 of 90 min | promoted (champ-r3) | 122.94 | x1.050 [1.037, 1.066] | - |
| 4 | 41.6 of 90 min | promoted (champ-r4) | 125.25 | x1.019 [1.011, 1.029] | x1.333 [1.227, 1.468] |
| 5 | 40.1 of 90 min | refuted | 125.86 | x1.005 [1.000, 1.011] | - |

The paired final ran after rounds 1, 2 and 5; after round 5 the champion was still champ-r4 (125.25 vs 93.98 tok/s,
1.288 tokens per step). Five rounds: 258.9 agent minutes, $31.07.

llama.cpp (plain, the faster of plain / ngram): 93.97 tok/s on the eval set.

| Path | What it holds |
| --- | --- |
| [`engine/`](engine) | the final engine (champ-r4): one CUDA file, its build script and tools, with a [walkthrough](engine/README.md) |
| `workspace.bundle` | the engine's whole git history: `git clone workspace.bundle engine-repo` (tags champ-r1 to champ-r4; branch exp/r5 holds the round that was not promoted) |
| [`history.json`](history.json) | the framework's evaluations, with audits |
| [`final.json`](final.json) | the paired final against llama.cpp |
| [`baseline.json`](baseline.json), [`champion.json`](champion.json), [`derived.json`](derived.json) | llama.cpp baseline, champion record, roofline and byte budget |
| [`docs/`](docs) | the agent's journal and roadmap, its last `round.json`, the framework's ledger |
| [`rounds/`](rounds) | each round's brief and `evo check` logs |

## Every measured change

<p align="center"><img src="../../assets/evolution.svg" width="100%" alt="Dev decode speed after each of the 36 measured changes over 258.9 agent minutes in 5 rounds: from a correct from-scratch engine at 93.17 tok/s, level with llama.cpp (93.95), to 125.56 tok/s at the end of round 4, above the 108.7 tok/s one-token-per-step roofline. Round 5 reached 126.38 on dev but was not significantly faster on the hidden prompts, so it was not promoted. Four changes measured slower or no faster were reverted. The biggest steps were n-gram self-speculation (+9.2%), fused, concatenated projections (+5.0%) and round 3's new draft sources (+5.7% over the round)."></p>

<p align="center">A fully automated run of the framework. Five fresh Claude sessions, 259 minutes and $31.07:<br>a from-scratch CUDA engine for Qwen3.5-9B that decodes <b>1.33×</b> faster than llama.cpp (95% CI 1.23–1.47).</p>

## Results

<p align="center"><img src="../../assets/results.svg" width="100%" alt="InferEvolver vs llama.cpp, paired on the hidden eval prompts: 1.33× (95% CI 1.23–1.47), 125.25 vs 93.98 tok/s. Fidelity: 99.1% teacher-forced top-1 agreement with llama.cpp on the hidden eval set (99.4% dev), 100% self-consistency. Agent cost: $31.07, 258.9 minutes over 5 sessions (86 of 180, 45 of 90, 46 of 90, 42 of 90, 40 of 90)."></p>

<p align="center"><img src="../../assets/categories.svg" width="100%" alt="InferEvolver decode speed by answer category, against llama.cpp at about 94 tok/s in every category: Code 127.45 tok/s (×1.36), Math 147.13 tok/s (×1.57), Structured output 154.57 tok/s (×1.65), Chinese prose 106.27 tok/s (×1.13), English prose 109.4 tok/s (×1.16), Explanations 114.57 tok/s (×1.22). Speculation drafts from text already in the prompt or answer, so code, math and structured output gain most."></p>

Single stream, greedy. Kernels give **1.08×**: a one-token step takes 9.87 ms, against 10.64 ms per token in llama.cpp and a 9.20 ms weights-only floor. Lossless self-speculation gives the other **1.24×**: drafts come from n-grams in the prompt and the answer, and when nothing matches, from a pool of corrected token pairs, the previous step's rejected prediction or skip-gram matches. A multi-token step is verified with the same arithmetic as a single step, so the output is bit-identical to plain greedy decoding. Drafts come from text already seen, which is why code, math and structured output gain most, and prose least. This GGUF has no multi-token-prediction head, and llama.cpp's own n-gram mode was slower than plain decoding here (92.3 tok/s). The engine is one CUDA file of 1,972 lines: [`engine/`](engine).

<details>
<summary>All numbers</summary>

| Round | Agent session | Cost | Hypotheses | Dev tok/s | Eval tok/s | Tokens / step | Step efficiency | vs champion | vs llama.cpp |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 86 of 180 min · 143 turns | $13.79 | 15: 11 kept, 4 reverted | 93.17 → 112.02 | 112.82 | 1.168 | 88.8% | first champion | 1.20× [1.14, 1.28] |
| 2 | 45 of 90 min · 75 turns | $5.41 | 10: 8 kept, 2 abandoned | 112.02 → 116.24 | 117.14 | 1.195 | 90.2% | 1.038× [1.019, 1.059] | 1.25× [1.16, 1.35] |
| 3 | 46 of 90 min · 66 turns | $4.89 | 10: 5 kept, 5 abandoned | 116.24 → 122.88 | 122.94 | 1.274 | 88.7% | 1.050× [1.037, 1.066] | — |
| 4 | 42 of 90 min · 62 turns | $4.16 | 7: 5 kept, 2 abandoned | 122.88 → 125.56 | 125.25 | 1.288 | 89.5% | 1.019× [1.011, 1.029] | 1.33× [1.23, 1.47] |
| 5 | 40 of 90 min · 53 turns | $2.82 | 5: 3 kept, 2 abandoned | 125.56 → 126.38 | 125.86 | 1.296 | 89.3% | 1.005× [1.000, 1.011]: not promoted | — |

The last column is the paired final against llama.cpp (A B B A A B, 95% bootstrap interval); it ran after rounds 1, 2 and 5, and after round 5 the champion was still round 4's engine. A round is promoted only if the interval of its speed ratio over the champion lies above 1.0. Step efficiency is the weights-only step time (8.44 GB ÷ 916.7 GB/s = 9.20 ms) over the measured step time.

| Category | llama.cpp tok/s | InferEvolver tok/s | Speedup | Tokens / step |
|---|---|---|---|---|
| Code | 93.97 | 127.45 | 1.36× | 1.31 |
| Math | 93.97 | 147.13 | 1.57× | 1.52 |
| Structured output | 93.98 | 154.57 | 1.65× | 1.59 |
| Chinese prose | 93.97 | 106.27 | 1.13× | 1.08 |
| English prose | 93.98 | 109.40 | 1.16× | 1.12 |
| Explanations | 93.98 | 114.57 | 1.22× | 1.18 |
| **Geometric mean** | **93.98** | **125.25** | **1.33×** | **1.288** |

| Setting | Value |
|---|---|
| Model | Qwen3.5-9B, `Q8_0` GGUF (9.53 GB): 32 layers, 24 Gated DeltaNet + 8 gated attention, vocabulary 248,320 |
| GPU | RTX 5080, 84 SMs, 916.7 GB/s measured read bandwidth |
| Roofline | 8.44 GB of weights per token: 9.20 ms per step, 108.7 tok/s at one token per step |
| Baseline | llama.cpp `9b2d800`, `-ngl 99 -fa on`: 93.97 tok/s (with `--spec-type ngram-simple`: 92.26) |
| Agent | Claude Opus 5.5 through `claude -p`, effort high, a fresh session per round |
| Prompts | 12 dev (visible) + 12 eval (hidden), 2 per category; only the natural answer is timed |
| Gates, champion (round 4) | G2 top-1 0.9941 dev, 0.9909 eval; G3 1.0000 |
| Process | 106 commits over five rounds, 40 changing the engine, every one measured by `evo check`; none outside a registered hypothesis |
| Time to first token | 0.317 s vs 0.046 s for llama.cpp (prefill runs one token at a time; reported, not scored) |

</details>

## Planned, then measured

<p align="center"><img src="../../assets/calibration.svg" width="100%" alt="Predicted against measured dev-speed gain for every hypothesis the agent measured; each panel is zoomed to its own range (round 1 up to 8% predicted; rounds 2 and 3–5 up to 2%, with round 2's int8 activations, predicted 4%, at the edge). Round 1: 14 hypotheses, median measured/predicted 0.28×, 4 slower or no faster; Round 2: 8 hypotheses, median measured/predicted 1.03×, 0 slower or no faster; Rounds 3–5: 13 hypotheses, median measured/predicted 1.15×, 1 slower or no faster. Round 1's n-gram speculation beat its prediction (+9.2% vs +7%); later rounds, each a fresh session that read the ledger, made smaller bets on a faster engine."></p>

Before it writes code, the agent ranks hypotheses by gain × probability ÷ cost and commits its prediction. Round 1 overshot: the median change delivered 0.28× of its predicted gain, and 4 of 14 measured slower or no faster. Round 2, a fresh session that read round 1's ledger, predicted smaller gains and hit them: median 1.03×, none slower. Rounds 3–5 bet smaller still on a faster engine and mostly beat their predictions (13 measured, median 1.15×, one no faster). One run of five rounds, so read it as an observation, not a law.

<details>
<summary>All 47 hypotheses</summary>

| Id | Round | Change | Predicted | Measured | Status |
|---|---|---|---|---|---|
| h1 | 1 | Correct v0 engine, written from scratch | — | 93.17 tok/s | kept |
| h2 | 1 | CUDA graphs and a pipelined decode loop | +4% | +0.9% | kept |
| h3 | 1 | Concatenated projections, norms fused into the matvecs | +5% | +5.0% | kept |
| h4 | 1 | Split-K attention | +2% | +0.8% | kept |
| h5 | 1 | Programmatic dependent launch on every kernel | +3% | −1.2% | reverted |
| h6 | 1 | One fused Gated DeltaNet kernel per layer | +1.5% | +0.7% | kept |
| h7 | 1 | Last blocks prefetch the next matvec's weights into L2 | +2% | +1.5% | kept |
| h8 | 1 | RMSNorm scale applied after the dot product | +1% | −2.3% | reverted |
| h9 | 1 | Prefetch the next projection during GDN and attention | +1.5% | ±0.0% | reverted |
| h10 | 1 | N-gram self-speculative decoding, bit-identical verification | +7% | +9.2% | kept |
| h11 | 1 | Cheaper 2-token verification steps | +1.5% | +0.4% | kept |
| h12 | 1 | 2-row residual matvecs for 3+ tokens, deeper drafts | +0.5% | +0.1% | kept |
| h13 | 1 | Last-block RMSNorm epilogue for multi-token steps | +1% | −2.7% | reverted |
| h14 | 1 | Single-token steps commit the GDN state at once | +0.3% | +0.2% | kept |
| h15 | 1 | Each GDN head split over a 4-block cluster | +0.7% | +0.2% | kept |
| h16 | 2 | Int8 activations with dp4a in norm-fed matvecs | +4% | +1.1% | kept |
| h17 | 2 | Gate/up writes int8, down projection reads it with dp4a | +1% | +0.2% | kept |
| h18 | 2 | Draft depth 3 behind 3-gram matches | +0.4% | +0.3% | kept |
| h19 | 2 | L2 prefetch of a warp's own rows before the int8 prologue | +0.5% | no change in a step benchmark | abandoned |
| h20 | 2 | Per-16 scales, 16-row gate/up blocks | +0.4% | +0.5% | kept |
| h21 | 2 | GDN and attention outputs written as int8 | +0.3% | +0.4% | kept |
| h22 | 2 | One-barrier RMSNorm sum in the int8 prologue | +0.2% | +0.3% | kept |
| h23 | 2 | Grid cap chosen per step width | +0.15% | +0.1% | kept |
| h24 | 2 | Draft depth 2 behind 1-gram matches | +0.45% | +0.7% | kept |
| h25 | 2 | Attention combine folded into the split kernel | +0.25% | +0.04 ms per step in a step benchmark | abandoned |
| h26 | 3 | Persisting L2 window over the GDN state | +0.8% | 1 token flat, 2–4 tokens slower in a step benchmark | abandoned |
| h27 | 3 | L2 prefetch from a forked graph branch | +1.5% | no change in a step benchmark | abandoned |
| h28 | 3 | Skip-gram fallback drafts when no n-gram matches | +1.5% | +2.2% | kept |
| h29 | 3 | The rejected column's prediction reused as the next draft | +0.5% | +1.6% | kept |
| h30 | 3 | Column-parallel int8 prologue for multi-token steps | +0.5% | +0.2% | kept |
| h31 | 3 | Next step launched before the token is written | +0.3% | no change (A/B) | abandoned |
| h32 | 3 | Lookahead pool of corrected bigrams as drafts | +0.3% | +1.1% | kept |
| h33 | 3 | Pool drafts extended by one token | +0.4% | +0.4% | kept |
| h34 | 3 | Pool drafts before 1-gram drafts | +0.2% | −0.25% (A/B) | abandoned |
| h35 | 3 | Skip-gram drafts before the reused prediction | +0.1% | −1.5% (A/B) | abandoned |
| h36 | 4 | Two rows per warp in int8 matvecs at 3+ tokens | +0.6% | +0.6% | kept |
| h37 | 4 | Draft depth 3 behind every n-gram match | +0.4% | +0.8% | kept |
| h38 | 4 | Two rows per warp at 2 tokens | +0.3% | 2-token step +0.07 ms | abandoned |
| h39 | 4 | Gate/up loop unrolled 3× for 1–2 tokens | +0.2% | +0.2% | kept |
| h40 | 4 | Matvec unroll chosen per step width | +0.3% | +0.4% | kept |
| h41 | 4 | Tail prefetch from the last 64 blocks | +0.15% | +0.08% | kept |
| h42 | 4 | Sequential-column gate/up prologue at 2 tokens | +0.1% | 2-token step +0.12 ms | abandoned |
| h43 | 5 | Grid-stride gate/up over 16-row groups at 3+ tokens | +0.4% | +0.1% | kept |
| h44 | 5 | Register caps through launch bounds | +0.2% | +0.05% | kept |
| h45 | 5 | One-row residual matvec at 3 tokens | +0.15% | no change or slower | abandoned |
| h46 | 5 | One pool-chained token behind single-token drafts | +0.3% | +0.5% | kept |
| h47 | 5 | Pool-chain extension behind short n-gram drafts | +0.15% | no change | abandoned |

Measured gains are dev tok/s from one `evo check` block each, matched to commits by the framework. Round 5's kept changes stayed on its branch: the round was not promoted. The agent's own reasoning is in [`journal.md`](docs/journal.md); the framework's audit is in [`ledger.md`](docs/ledger.md).

</details>

## What the agent found

- **A correct engine first** &nbsp; `9 minutes in: 93.17 tok/s, level with llama.cpp`
- **CUDA graphs** &nbsp; `+0.9%: the GPU was already fed`
- **Programmatic dependent launch** &nbsp; `−1.2%, reverted`
- **Prefetch the next matvec's weights into L2** &nbsp; `+1.5%`
- **Self-speculation with bit-identical verification** &nbsp; `+9.2%`
- **Int8 activations** &nbsp; `a 4-token step: 1.50× → 1.13× the cost of one token`
- **Last-block-done fusions** &nbsp; `slower twice: −2.7%, then +0.04 ms per step`
- **Drafts when nothing matches** &nbsp; `+5.7% in round 3: skip-grams, reused predictions, corrected token pairs`
- **Two rows per warp, only for wide steps** &nbsp; `a 4-token step: 11.06 → 10.53 ms`
- **Faster, but not proven** &nbsp; `round 5: +0.49%, interval down to 1.000, not promoted`

The cost of verifying several tokens at once was not DRAM or arithmetic: fp32 activations saturated L1 bandwidth. The agent worked this out by counting bytes per SM clock, and the count matched the measured cost curve.

## The first number was too good

A pilot round reported 131.97 tok/s, 1.41× llama.cpp. Following the ABI, the engine generated past its end-of-sequence token into repetitive text, where n-gram drafts were accepted 4–5 tokens at a time; llama.cpp masks that token and never sees such text. On one Chinese prompt the engine ran at 104.7 tok/s over the answer and 135.4 over all 256 tokens. Since then both engines are timed over the natural answer only, and the hidden prompts were rebuilt (6 categories, long answers). Re-measured under these rules, the pilot engine ran at 121.26 tok/s (1.29×). Every Qwen3.5-9B number above comes from a fresh run under the final rules.
