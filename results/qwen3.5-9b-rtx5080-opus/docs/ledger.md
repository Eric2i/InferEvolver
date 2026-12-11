# Ledger (framework evaluation results, written by the framework)

- Roofline: 8.44 GB of weights per decode step at 916.7 GB/s: 9.20 ms per step, 108.7 tok/s at one token per step. Speculative steps that emit several tokens can exceed that tok/s.
- llama.cpp (plain config, 9b2d800): 93.97 tok/s eval, 93.95 tok/s dev, time to first token 0.047 s.
- Champion: champ-r4 (round 4): 125.25 tok/s eval (x1.333 llama.cpp), 1.288 tok/step, 89.5% of the roofline step, time to first token 0.318 s; 125.56 tok/s dev.

## Rounds

| Round | Verdict | Eval tok/s | tok/step | Step efficiency | TTFT s | vs champion | vs llama.cpp | Why |
|---|---|---|---|---|---|---|---|---|
| 1 | promoted | 112.82 | 1.168 | 88.8% | 0.317 | - | 1.201 | first engine to pass all gates |
| 2 | promoted | 117.14 | 1.195 | 90.2% | 0.319 | x1.038 [1.0191, 1.0587] | 1.247 | faster than champ-r1: x1.038 (95% CI [1.0191, 1.0587]) |
| 3 | promoted | 122.94 | 1.274 | 88.7% | 0.319 | x1.0496 [1.0367, 1.0659] | 1.308 | faster than champ-r2: x1.0496 (95% CI [1.0367, 1.0659]) |
| 4 | promoted | 125.25 | 1.288 | 89.5% | 0.318 | x1.0188 [1.0114, 1.0288] | 1.333 | faster than champ-r3: x1.0188 (95% CI [1.0114, 1.0288]) |
| 5 | refuted | 125.86 | 1.296 | 89.3% | 0.317 | x1.0049 [1.0, 1.0106] | 1.339 | not faster than champ-r4: x1.0049 (95% CI [1.0, 1.0106]) |

## Hypotheses (dev speed from the `evo check` log, matched to commits)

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
| 2 | h16 | int8 activations: every matvec (T=1 and T>1, same code) quantizes its fp32 input (after the fused rmsnorm when present) to int8 with a per-32 absmax scale (llam | 4% | +1.1% | 112.02 -> 113.3 | yes | kept |
| 2 | h17 | gateup (gate/up + swiglu) writes its output already quantized: 32 rows per block (4 per warp), block-level absmax per 32 rows -> int8 ff + per-32 scale in globa | 1.0% | +0.2% | 113.3 -> 113.54 | yes | kept |
| 2 | h18 | Re-tune n-gram draft depth for the new step costs: depth 3 behind 3-gram matches (was 2); 2 behind 2-gram, 1 behind 1-gram unchanged. | 0.4% | +0.3% | 113.54 -> 113.89 | yes | kept |
| 2 | h19 | Hide the int8 prologue latency: before q8_stage, each warp of the norm-fed int8 matvecs (mvq_kernel PRO 1, mvq_gu_kernel) issues per-lane prefetch.global.L2 for | 0.5% | - | - -> - | ? | abandoned |
| 2 | h20 | ff quantized with one scale per 16 rows (instead of 32) so the quantizing gateup kernel needs only 16 rows per block (one row pair per warp): 768 blocks instead | 0.4% | +0.5% | 113.89 -> 114.48 | yes | kept |
| 2 | h21 | Producer-side int8 for the other residual matvec inputs: gdn_cluster_kernel (warp 0 of each block holds 32 consecutive outputs of a head) and attn_combine (per  | 0.3% | +0.4% | 114.48 -> 114.89 | yes | kept |
| 2 | h22 | Shorter int8 prologue: rmsnorm sum of squares with one barrier (each warp writes its partial to a per-column smem slot, every thread adds the 8 partials in a fi | 0.2% | +0.3% | 114.89 -> 115.24 | yes | kept |
| 2 | h23 | Grid cap of the grid-stride int8 matvecs chosen per T (each T has its own graph): T=1 uncapped, T=2 1344 blocks, T>=3 672 (was 672 for all). | 0.15% | +0.1% | 115.24 -> 115.39 | yes | kept |
| 2 | h24 | Draft depth 2 behind 1-gram matches (was 1): depths (1-gram, 2-gram, 3-gram) = (2, 2, 3). | 0.45% | +0.7% | 115.39 -> 116.24 | yes | kept |
| 2 | h25 | Fold attn_combine into attn_split: each split block publishes its (m, l, acc) partial, threadfence + atomic counter per (head, column); the last of the 32 chunk | 0.25% | - | - -> - | ? | abandoned |
| 3 | h26 | Persisting L2 access-policy window over the GDN recurrent state ssm_state (50.3 MB contiguous): cudaLimitPersistingL2CacheSize = 40 MB (device max), window = ss | 0.8% | - | - -> - | ? | abandoned |
| 3 | h27 | Side-branch L2 prefetch during DRAM-idle latency kernels: in each graph, after gdn_in (resp. att_qkv) fork a second stream that runs a tiny prefetch-only kernel | 1.5% | - | - -> - | ? | abandoned |
| 3 | h28 | Fallback drafts for steps without any n-gram match (N=3,2,1 all fail): 1 draft token from a gapped-context cascade: (h[-3], h[-2]) matched earlier -> the token  | 1.5% | +2.2% | 116.24 -> 118.79 | yes | kept |
| 3 | h29 | Jacobi reuse of a rejected column: when the previous step rejected its draft at column 1 (acc == 1, T >= 2), res[1] is the model's argmax after the wrong token  | 0.5% | +1.6% | 118.79 -> 120.69 | yes | kept |
| 3 | h30 | Column-parallel int8 prologue: q8_stage<T, PRO 1> loads x of all T columns first (T x 4 float4 per thread), reduces all T sums of squares behind ONE barrier (pe | 0.5% | +0.2% | 120.69 -> 120.97 | yes | kept |
| 3 | h31 | Hide host work behind the GPU in the speculative loop: split spec_step into launch + wait; after a step completes, compute acceptance, update hist, build the ne | 0.3% | - | - -> - | ? | abandoned |
| 3 | h32 | Lookahead pool of counterfactual bigrams: after every step rejected at column acc, store pool[buf[acc]] = res[acc] (the model's argmax after the rejected token) | 0.3% | +1.1% | 120.97 -> 122.34 | yes | kept |
| 3 | h33 | Richer lookahead pool: (a) record pool[buf[c]] = res[c] for every column c >= acc of a rejected step (not only the first rejected column); (b) extend a pool dra | 0.4% | +0.4% | 122.34 -> 122.88 | yes | kept |
| 3 | h34 | Pool before weak n-gram drafts: when the n-gram draft comes only from a 1-gram match (N=3 and N=2 failed) and the lookahead pool has the last token, draft the p | 0.2% | - | - -> - | ? | abandoned |
| 3 | h35 | Gapped matches before the Jacobi token: when no n-gram/pool draft exists, try the h28 gapped stages (s3, s; not the generated-token mode) before the h29 Jacobi  | 0.1% | - | - -> - | ? | abandoned |
| 4 | h36 | 2 rows per warp in the int8 matvec (new mvq2_kernel<T, PRO, EPI>, adjacent row pair per warp, grid-stride over pairs) for T >= 3 steps: norm-fed gdn_in / att_qk | 0.6% | +0.6% | 122.88 -> 123.6 | yes | kept |
| 4 | h37 | Re-tune n-gram draft depths for the h36 step costs (T=1..4 9.899/10.20/10.404/10.555 ms). Registered as (3,2,3) (depthsim best 114.51); devtest A/B chose (3,3,3 | 0.4% | +0.8% | 123.6 -> 124.64 | yes | kept |
| 4 | h38 | Rows per warp chosen per matvec family at T=2: residual matvecs (ffn_down / ssm_out / wo, PRO 2 input from L1) use mvq2_kernel (2 rows per warp) already at T=2  | 0.3% | - | - -> - | ? | abandoned |
| 4 | h39 | gateup (mvq_gu_kernel) main-loop unroll chosen per T: 3 for T <= 2, 2 for T >= 3 (was 2 for all T). | 0.2% | +0.2% | 124.64 -> 124.93 | yes | kept |
| 4 | h40 | Per-T main-loop unroll for the other int8 matvecs, compile-time macros U1N/U1R/U2N/U2R/U3/U4 (T, family: N = norm-fed mvq_kernel PRO 1, R = residual PRO 2; U3/U | 0.3% | +0.4% | 124.93 -> 125.46 | yes | kept |
| 4 | h41 | Re-tune the runtime launch knobs for the round-4 kernels: tail prefetch issued by the last 64 blocks of each matvec (was 32), 2 MB unchanged; T=2 grid cap 1344  | 0.15% | +0.1% | 125.46 -> 125.56 | yes | kept |
| 4 | h42 | gateup T=2 prologue: sequential-column q8_stage (PAR=false, one barrier per column) instead of the h30 column-parallel one, re-checked with the h39 unroll 3 mai | 0.1% | - | - -> - | ? | abandoned |
| 5 | h43 | Grid size chosen per T for (a) the residual int8 matvecs (ffn_down / ssm_out / wo; mvq_kernel grid-stride cap at T<=2, mvq2_kernel cap at T>=3) and (b) gateup ( | 0.4% | +0.1% | 125.56 -> 125.69 | yes | kept |
| 5 | h44 | Register cap per T via __launch_bounds__(256, MINB) for the int8 matvecs whose register count limits residency: mvq2_kernel at T=4 (176 regs -> 1 block/SM; try  | 0.2% | +0.1% | 125.69 -> 125.75 | yes | kept |
| 5 | h45 | Per-family rows-per-warp threshold: the residual family (ffn_down / ssm_out / wo via mvres) gets its own threshold (EVO_2RR, default = r2t = 3) so T=3 residual  | 0.15% | - | - -> - | ? | abandoned |
| 5 | h46 | Extend short non-n-gram drafts: after a Jacobi (h29) or fallback (h28) 1-token draft, and after a pool (h32/h33) draft, append tokens up to a total depth EXT (e | 0.3% | +0.5% | 125.75 -> 126.38 | yes | kept |
| 5 | h47 | Pool-chain extension in two more places: (a) behind n-gram drafts shorter than maxd (the match ran into the end of the history), extend by pool[last] up to dept | 0.15% | - | - -> - | ? | abandoned |

## Process

- Round 1: agent session 86.4 of 180 min (ended by the agent); 40 commits, 19 touching engine/, 0 of them never measured by `evo check`, 4 reverts to an earlier engine state, 0 not attributed to a hypothesis.
- Round 2: agent session 45.0 of 90 min (ended by the agent); 21 commits, 8 touching engine/, 0 of them never measured by `evo check`, 0 reverts to an earlier engine state, 0 not attributed to a hypothesis.
- Round 3: agent session 45.8 of 90 min (ended by the agent); 19 commits, 5 touching engine/, 0 of them never measured by `evo check`, 0 reverts to an earlier engine state, 0 not attributed to a hypothesis.
- Round 4: agent session 41.6 of 90 min (ended by the agent); 14 commits, 5 touching engine/, 0 of them never measured by `evo check`, 0 reverts to an earlier engine state, 0 not attributed to a hypothesis.
- Round 5: agent session 40.1 of 90 min (ended by the agent); 12 commits, 3 touching engine/, 0 of them never measured by `evo check`, 0 reverts to an earlier engine state, 0 not attributed to a hypothesis.
