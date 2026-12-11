# Round 2 of 5

Time budget: 90 minutes of wall-clock time. This session started at 19:10 and is stopped at 20:40 EST; `evo check` prints the time left. Keep 10 minutes for the end-of-round steps in AGENT.md. You decide when the round's work is done; if you end before the limit, give the reason in the `summary` of docs/round.json.

## Situation

- Model: `~/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf` (9.53 GB).
- GPU: NVIDIA GeForce RTX 5080 (compute capability 12.0, 84 SMs, L2 64 MB): measured read bandwidth 916.7 GB/s, kernel launch 1.29 us, CUDA graph node 0.41 us.
- Roofline: 8.44 GB of weights per decode token -> ceiling **108.7 tok/s** (weights only).
  - By category: output head 1.08 GB, embedding (1 row/token) 0.00 GB, linear attention (GDN) 1.72 GB, attention 0.50 GB, ffn 5.13 GB
  - By type: Q8_0 8.43 GB, F32 0.00 GB
- llama.cpp baseline, best config `plain`: **93.97 tok/s** on the hidden eval set, 93.95 tok/s on dev, time to first token 0.047 s. All configs: plain 93.97, ngram 92.26.
- Toolchain: CUDA at `~/envs/cuda-13.0-build/nvidia/cu13` (nvcc in PATH), host compiler `g++-15`. llama.cpp source for reference: `~/opt/llama.cpp`.
- Champion: **champ-r1** from round 1: **112.82 tok/s** eval (x1.201 llama.cpp), 1.168 tokens per decode step, 88.8% of the roofline step time, time to first token 0.317 s; 112.0 tok/s dev. Its code is `main`; this round's branch starts from it.

## History (framework evaluations)

- Round 1: promoted: first engine to pass all gates | 112.82 tok/s, 1.168 tok/step, 10.356 ms/step = 88.8% of the roofline step, time to first token 0.317 s

Hypotheses so far (predicted vs measured dev gain; calibrate your estimates against these):

| Round | Id | Hypothesis | Predicted | Measured | Dev tok/s | Pre-registered | Status |
|---|---|---|---|---|---|---|---|
| 1 | h1 | Correct v0 CUDA engine: GGUF mmap loader, Q8_0 weights repacked into aligned int8 + fp16 scale arrays, warp-per-row fp32 matvec, GDN (conv1d + delta rule) and g | 0% | - | - -> 93.17 | yes | kept |
| 1 | h2 | Capture the decode step as CUDA graphs (prefill / score / generate variants) and pipeline the generate loop: enqueue step k+1 before waiting for step k's token  | 4% | +0.9% | 93.17 -> 93.98 | yes | kept |
| 1 | h3 | Fewer, larger kernels: concatenate the GDN input projections (qkv 8192 + z 4096 + beta 32 + alpha 32 = 12352 rows) and the attention q/k/v (10240 rows) into one | 5% | +5.0% | 93.98 -> 98.71 | yes | kept |
| 1 | h4 | Split-K (flash-decode) attention: grid 16 heads x 32 position chunks with per-chunk (max, sum, acc) partials, then a fixed-order combine kernel applying the sig | 2% | +0.8% | 98.71 -> 99.52 | yes | kept |
| 1 | h5 | Programmatic Dependent Launch on every kernel of the step (griddepcontrol.launch_dependents at kernel start, griddepcontrol.wait before touching activations) pl | 3% | -1.2% | 99.52 -> 98.31 | yes | reverted |
| 1 | h6 | One fused GDN kernel per layer (block per v head, 512 threads): conv1d via a 4-slot ring history (no cross-block race; only the block h<16 writes the shared q/k | 1.5% | +0.7% | 99.52 -> 100.19 | yes | kept |
| 1 | h7 | Tail prefetch: the last NPF blocks of each matvec, after finishing their own rows, bulk-prefetch the first ~2 MB of the NEXT matvec's weights (and matching scal | 2% | +1.5% | 100.19 -> 101.69 | yes | kept |
| 1 | h8 | rmsnorm prologue without shared-memory staging: matvec computes dot(W, x*nw) directly from global/L1 and applies the 1/rms scale after the loop (block-reduced s | 1% | -2.3% | 101.69 -> 99.36 | yes | reverted |
| 1 | h9 | Prefetch during DRAM-light kernels: gdn_fused (32 blocks) and attn_split (512 blocks) prefetch the next projection's weights (ssm_out / wo) into L2 from offset  | 1.5% | +0.0% | 101.69 -> 101.7 | yes | reverted |
| 1 | h10 | Self-speculative decoding with n-gram drafts (lookup N=3,2,1 in prompt+output, up to 3 draft tokens) verified in one batched step (T<=4 columns per weight read) | 7% | +9.2% | 101.69 -> 111.02 | yes | kept |
| 1 | h11 | Cheaper T=2 verification steps: rmsnorm of the T columns fused into the T-column matvec prologue (shared-memory staging, same arithmetic as norm_rows) instead o | 1.5% | +0.4% | 111.02 -> 111.45 | yes | kept |
| 1 | h12 | Cheaper T>=3 verification + deeper drafts behind longer matches: residual matvecs (ffn_down, ssm_out, wo) for T>=3 with 2 rows per warp (input loads shared by b | 0.5% | +0.1% | 111.45 -> 111.61 | yes | kept |
| 1 | h13 | For T>=2 steps, the last block of each residual matvec (ssm_out, wo, ffn_down; threadfence + atomic counter) computes the next rmsnorm of the T columns (same ar | 1% | -2.7% | 111.61 -> 108.63 | yes | reverted |
| 1 | h14 | T=1 steps commit the GDN state after their token (always accepted) instead of deferring it; only steps with drafts defer and get replayed. Removes one replayed  | 0.3% | +0.2% | 111.61 -> 111.81 | yes | kept |
| 1 | h15 | Split each GDN v-head over a 4-block thread-block cluster (32 state columns per block, 128 threads): 128 blocks instead of 32 on 84 SMs. Columns of the delta ru | 0.7% | +0.2% | 111.81 -> 112.02 | yes | kept |

## Last framework evaluation (round 1)

```json
{
 "G0_build": {
  "ok": true,
  "s": 6.1
 },
 "G1_protocol": {
  "ok": true,
  "stray_stdout_lines": 0
 },
 "G2_fidelity_dev": {
  "ok": true,
  "top1": 0.9935,
  "per_prompt": [
   0.9844,
   1.0,
   0.9922,
   1.0,
   1.0,
   1.0,
   0.9844,
   0.9922,
   0.9844,
   0.9922,
   0.9922,
   1.0
  ],
  "min": 0.95
 },
 "G2_fidelity_eval": {
  "ok": true,
  "top1": 0.9909,
  "per_prompt": [
   1.0,
   0.9844,
   1.0,
   1.0,
   1.0,
   0.9844,
   0.9766,
   1.0,
   0.9766,
   0.9766,
   0.9922,
   1.0
  ],
  "min": 0.95
 },
 "speed": {
  "candidate_tok_s": 112.82,
  "per_prompt": [
   115.3,
   113.17,
   129.2,
   128.5,
   139.44,
   116.23,
   101.31,
   101.48,
   102.45,
   100.9,
   107.32,
   106.25
  ],
  "per_cat": {
   "code": 114.23,
   "math": 128.85,
   "structured": 127.31,
   "zh_prose": 101.39,
   "en_prose": 101.67,
   "explain": 106.78
  },
  "tok_per_step": 1.168,
  "tps_per_cat": {
   "code": 1.19,
   "math": 1.38,
   "structured": 1.36,
   "zh_prose": 1.02,
   "en_prose": 1.03,
   "explain": 1.09
  },
  "step_ms": 10.356,
  "ttft_s": 0.317,
  "deterministic": true,
  "step_eff_pct": 88.8,
  "vs_llama_cpp": 1.201,
  "vs_llama_cpp_per_cat": {
   "code": 1.215,
   "math": 1.371,
   "structured": 1.355,
   "zh_prose": 1.079,
   "en_prose": 1.083,
   "explain": 1.136
  }
 },
 "G3_consistency": {
  "ok": true,
  "self_consistency": 1.0,
  "per_prompt": [
   1.0,
   1.0,
   1.0,
   1.0,
   1.0,
   1.0,
   1.0,
   1.0,
   1.0,
   1.0,
   1.0,
   1.0
  ],
  "min": 0.98
 },
 "verdict": "promoted",
 "why": "first engine to pass all gates",
 "audit": {
  "commits": 40,
  "engine_commits": 19,
  "checks": 15,
  "unmeasured_engine_commits": [],
  "reverts": [
   "584cc87 h5 reverted: engine back to h4 (25346dc); PDL/prefetch/preload all slower",
   "655865b h8 reverted: engine back to h7 (129e8ff)",
   "f49d086 h9 reverted: null result, engine back to h7 (129e8ff)",
   "95c9c77 h13 reverted: engine back to h12 (c110cea)"
  ],
  "unattributed_engine_commits": []
 }
}
```

## This round

Rounds left after this one: 3. Follow the planning protocol in AGENT.md: rank hypotheses in docs/roadmap.md, register each one in docs/round.json and commit BEFORE implementing it, commit and run `evo check` after each one, and end with a journal entry and a commit.
