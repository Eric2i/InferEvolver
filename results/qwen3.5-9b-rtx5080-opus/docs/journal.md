# Journal

(one entry per round: maintained by the agent)

## Round 1 (2026-12-10): v0 engine, then 93.17 -> 112.02 tok/s dev

### What exists now
- `engine/src/main.cu` (single CUDA file, ~1300 lines) + `engine/src/json.h` (tiny JSON parser). `engine/build.sh`
  builds in ~3 s (sm_120, falls back to `g++-15` when `EVO_HOST_CXX` is unset).
- Loader: GGUF parsed by hand, tensors read with `pread` into a 256 MB pinned buffer, Q8_0 repacked on the GPU into
  `int8 q[rows][K]` + `half d[rows][K/32]` (aligned 16-byte loads). Several tensors with the same input are
  concatenated by rows at load: GDN `in_proj` = attn_qkv | attn_gate(z) | ssm_beta | ssm_alpha (12352 rows), attention
  `wqkv` = q+gate | k | v (10240 rows). Load ~3 s.
- Model math follows llama.cpp `src/models/qwen35.cpp` / `delta-net-base.cpp` / ggml-cpu `gated_delta_net`:
  v head h uses k head `h % 16`; l2norm = x/sqrt(sum x^2 + eps); conv1d kernel 4 + silu; gate g = softplus(alpha+dt)*ssm_a,
  state decays by exp(g); gated rmsnorm with silu(z); attention q is interleaved per head [q(256) | gate(256)], q/k
  rmsnorm per head, NeoX rope on the first 64 of 256 dims (IMROPE with text positions [p,p,p,0] reduces to this),
  output * sigmoid(gate). All in fp32 (KV cache and GDN state fp32).
- One step = one CUDA graph (variants: T=1 without logits / with logits / with logits+feed-next, T=2..4 with logits).
- Matvec: one warp per row, int4 loads of weights, fp32 dot with fp32 activations. Prologue variants: plain, rmsnorm
  (normalized input staged in smem per block). Epilogues: store, residual add, swiglu (gate+up dual). The last 32
  blocks of each matvec prefetch the first 2 MB of the NEXT matvec's weights into L2 (`cp.async.bulk.prefetch.L2`).
- GDN: one kernel per layer per step (`gdn_cluster_kernel<T>`: each v head split over a 4-block cluster, 32 state
  columns per block; `EVO_OLDGDN=1` selects the older one-block-per-head `gdn_step_kernel<T>`): conv (8-slot input
  ring), l2norm, delta rule, gated norm.
- Attention: prep (norm+rope+cache write), split-K over 32 position chunks, deterministic combine with gate.
- Speculative decoding (default on, `EVO_NOSPEC=1` disables): n-gram draft from prompt+output (most recent match of
  the last 3, then 2, then 1 tokens; depth 2 after a 3/2-gram match, 1 after a 1-gram match), verified by one
  T-column step. Every T-column kernel keeps the per-column arithmetic of T=1, so verification is bit-identical to
  single steps (output token-identical to `EVO_NOSPEC=1` on all dev prompts; G3 = 1.0). GDN rollback: a step with
  drafts stores the state BEFORE its tokens and keeps their (k, v, exp g, beta) as pending; the next step replays
  the accepted ones first. T=1 steps commit immediately.
- `score` and prefill run T=1 steps (async, no host sync); generate is synchronous per step (host drafts).
- Debug/measurement modes (env): `EVO_PROF=1` per-kernel event profile at position 300; `EVO_BENCH=1` matvec
  microbenchmark (overhead over bytes/BW per call); `EVO_STEPBENCH=1` cost of a T-column step for T=1..4
  (+`EVO_PROF=1` for per-kernel); `EVO_SPECTEST=1` losslessness test (teacher-forced argmax via T-steps vs T=1 steps,
  with partial acceptance); `EVO_NOGRAPH`, `EVO_NOSPEC`, `EVO_DEPTH=d1,d2,d3`, `EVO_PFKB`, `EVO_NPF`.
- Tools: `tools/devtest.py N_PROMPTS N_GEN [--score] [--save f] [--cmp f]` (tokens/s, tokens/step, identity check
  against a saved run); `tools/specsim.py` (simulates draft policies on the dev refs with measured step costs).

### Results (dev, `evo check`, single block each)
| id | change | predicted | measured | status |
|---|---|---|---|---|
| h1 | v0 engine | ~65 tok/s | 93.17 | kept |
| h2 | CUDA graphs + pipelined loop | +4% | +0.9% (93.98) | kept |
| h3 | concat projections, norms folded into matvec prologues | +5% | +5.0% (98.71) | kept |
| h4 | split-K attention | +2% | +0.8% (99.52) | kept |
| h5 | PDL (+ L2 prefetch of own rows / register preload) | +3% | -1.2% (98.31) | reverted |
| h6 | fused GDN conv+delta+gated norm | +1.5% | +0.7% (100.19) | kept |
| h7 | tail prefetch of successor weights into L2 | +2% | +1.5% (101.69) | kept |
| h8 | rmsnorm scale after the dot (no smem staging) | +1% | -2.3% (99.36) | reverted |
| h9 | prefetch next projection during GDN/attention kernels | +1.5% | 0.0% (101.70) | reverted |
| h10 | n-gram self-speculative decoding | +7% | +9.2% (111.02) | kept |
| h11 | cheaper T=2 steps (unroll; smem norm tried, slower) | +1.5% | +0.4% (111.45) | kept |
| h12 | 2-row residual matvec for T>=3, depth 2 behind 2/3-gram | +0.5% | +0.1% (111.61) | kept |
| h13 | last-block rmsnorm epilogue for T>=2 | +1% | -2.7% (108.63) | reverted |
| h14 | T=1 steps commit GDN state immediately | +0.3% | +0.2% (111.81) | kept |
| h15 | GDN head split over 4-block clusters (128 blocks, DSMEM norm sum, bit-identical) | +0.7% | +0.2% (112.02) | kept |

Final: 112.02 tok/s dev, 1.164 tokens/step, 10.39 ms/step, per category code 113.5, math 120.2, structured 129.3,
zh_prose 100.6, en_prose 102.7, explain 108.4. G2 top1 0.9935, G3 1.0 throughout.

### What I learned (including negatives)
- A plain warp-per-row fp32-dequant matvec already streams at ~912 GB/s on big matrices (measured peak 916.7). The
  loss is per kernel: ~2.6-3.5 us over bytes/BW for a plain 4096x4096 matvec, +1.4 us with the rmsnorm prologue,
  ~6 us with the gated-norm prologue (EVO_BENCH). ~129 matvecs per step -> ~0.4-0.6 ms.
- CUDA graphs gave only ~1%: the GPU was already fed; the overhead is device-side ramp/tail, not host launches.
- PDL did NOT help (10.18 vs 10.11 ms at pos 300) and register-preloading weights before `griddepcontrol.wait` was
  much worse (occupancy). Bulk-prefetching a kernel's OWN rows right before reading them costs +0.35 ms. But having
  the LAST blocks of a matvec prefetch the NEXT matvec's first 2 MB during the tail gains 1.5%. Prefetch issued by a
  short kernel extends that kernel by about the transfer time (a block does not retire before its bulk prefetch
  completes), so it cannot hide transfers in small kernels (h9 null).
- Folding rmsnorm into the matvec via smem staging is good for T=1 (16 KB) but bad for T>=2 (32-64 KB smem per block
  kills occupancy). Computing dot(W, x*nw) from L1 and scaling after is slower than staging. Adding any epilogue code
  (block_sum, extra registers, static smem) to the matvec kernels slows ALL instantiations; keep kernels lean.
- Tail prefetch re-swept after h15 (EVO_NPF/EVO_PFKB): 32 blocks x 2 MB stays best; 48x3 MB / 64x4 MB gain <=10 us
  at T=1 but cost 50-110 us at T=2 (the T-column tail is longer); 16x1 MB loses 35 us at T=1.
- Matvec block size: 8 warps (1 row per warp) beats 4 and 16. Grid cap / grid-stride made no difference.
- n-gram drafts on these prompts: a 1-gram lookup predicts 12.6% of tokens (precision 25%), 2-gram 8.6% (47%).
  Prose ~0. With measured step costs (T=2 +6%, T=3 +26%, T=4 +50%) the best policy is 1 draft token, 2 behind
  longer matches (specsim x1.083; measured +9.6% total over plain decode). Frequency-based draft choice and
  adaptive per-request gating do not help (x1.079 either way). llama.cpp's own ngram config got nothing (92.26).
- gdn_step is a latency chain (loads -> conv -> l2norm -> delta -> norm, several barriers), not SM-bound: 4x more
  blocks (h15) saved only ~0.5 us of ~9 us per layer. Shortening the chain is the only lever left there.
- GDN state traffic (fp32, 50 MB read + 50 MB written per token) is ~0.11 ms of every step and is not in the
  weights-only roofline: practical T=1 floor ~9.31 ms; we are at ~9.85.

### Profile at the end (T=1, position 300, EVO_PROF; events add ~2.4 us each)
gateup 3.99 ms (858 GB/s), down 2.04 (839), gdn_in 1.53 (844), head 1.18 (913), gdn_out 0.57 (752), att_qkv 0.43,
gdn_step 0.21-0.25, att_o 0.19, attention small kernels 0.13, argmax+embed 0.01. Unprofiled 9.87 ms/step.

### What the next round should do first
1. Read `docs/roadmap.md`. Run `EVO_STEPBENCH=1 engine/bin/evo-engine <model>` and `EVO_SPECTEST=1` to see the
   current step costs and confirm losslessness before changing anything.
2. Highest expected value: make verification steps cheaper (int8 activations with dp4a in every matvec, same
   arithmetic for T=1 and T>1), then re-tune draft depth with `tools/specsim.py` (update COST from STEPBENCH).
3. Any change to a matvec/GDN/attention kernel must keep `EVO_SPECTEST` at 0 mismatches and devtest `--cmp`
   SAME against a `EVO_NOSPEC=1` run, otherwise G3 is at risk.

## Round 2 (2026-12-10): int8 activations; 112.0 -> 116.25 tok/s dev

### Diagnosis that drove the round
STEPBENCH at the start: T=1 9.855, T=2 10.436, T=3 12.440, T=4 14.733 ms. In the T=4 profile, the single-matrix
norm-fed matvecs nearly doubled (gdn_in 1.53 -> 2.85, head 1.18 -> 2.21) while the dual gateup rose only 10%. Model:
at ~900 GB/s an SM consumes ~0.67 weight int4 (16 B) per clock and each needs 64 B of fp32 activations per column
from L1/smem (~128 B/clk/SM): 33% / 67% / 100% / 134% of L1 bandwidth at T=1..4, which matches the measured cost
curve. ffn_down's fp32 input at T=4 (192 KB) does not even fit L1. Fix: int8 activations (4x fewer bytes, dp4a).

### What changed in the engine (all lossless: EVO_SPECTEST 0 mismatches T=1..4 after every step; G3 1.0)
- `mvq_kernel<T, PRO, EPI>`: one row per warp, 16 weights per lane per load, 4 dp4a per column,
  `acc = fma(float(sumi), dw * dx, acc)`. PRO 1: prologue `q8_stage` = rmsnorm (one-barrier block sum, h22) +
  quantization into smem (xq[T][K] int8 | xd[T][K/32] float, d = amax/127, q = rint(x * 127/amax)). PRO 2: input
  already quantized in global memory with one scale per 16 (xq[TMAX][K] | xd[TMAX][K/16]), no prologue.
- `mvq_gu_kernel<T>`: gate/up + swiglu, 16 rows per block (one row pair per warp: 4 weight streams per activation
  load), writes ff already quantized (per-16 scales) into `qff`. `ffn_down` reads it with mvq PRO 2.
- `gdn_cluster_kernel` and `attn_combine_kernel` also write their outputs quantized (`q16_store`, per-16 groups of
  lanes) into `qo` / `qatt`; `ssm_out` / `wo` read them with mvq PRO 2 (the fp32 outputs are still written).
- Grid cap of the norm-fed mvq launches depends on T (grid-stride): T=1 none, T=2 1344, T>=3 672 (h23).
- Draft depths (behind 1-, 2-, 3-gram matches) = (2, 2, 3) (was (1, 2, 2)).
- Env switches kept for A/B: `EVO_FP32ACT=1` (whole old fp32 path), `EVO_NOQ8FF=1`, `EVO_NOQ8O=1`, `EVO_Q8RES=1`
  (prologue quantization for residual matvecs, slow), `EVO_GCAP=n` (one cap for all T).
- Old fp32 kernels (mv_kernel, mvT_kernel, mvT2r_kernel, norm_rows) remain as the EVO_FP32ACT fallback.
- New tool: `tools/depthsim.py T1 T2 T3 T4` simulates per-N draft depths with measured step costs (ms).

### Results (dev, `evo check`, one block each)
| id | change | predicted | measured | status |
|---|---|---|---|---|
| h16 | int8 activations + dp4a for norm-fed matvecs (prologue quantization) | +4% | +1.1% (113.30) | kept |
| h17 | gateup emits int8 ff, ffn_down dp4a from global | +1% | +0.2% (113.54) | kept |
| h18 | depth 3 behind 3-gram | +0.4% | +0.3% (113.89) | kept |
| h19 | per-lane L2 prefetch of own first rows before the prologue | +0.5% | null in STEPBENCH A/B | abandoned |
| h20 | per-16 ff scales, 16-row gateup blocks (768 instead of 384) | +0.4% | +0.5% (114.48) | kept |
| h21 | GDN / attention outputs emitted int8, ssm_out / wo dp4a | +0.3% | +0.36% (114.89) | kept |
| h22 | one-barrier rmsnorm sum in the int8 prologue | +0.2% | +0.3% (115.24) | kept |
| h23 | grid cap per T | +0.15% | +0.13% (115.39) | kept |
| h24 | depth 2 behind 1-gram | +0.45% | +0.75% (116.25) | kept |
| h25 | attn_combine folded into attn_split (last-block-done) | +0.25% | +0.04 ms/step slower in STEPBENCH | abandoned |

Step costs (STEPBENCH, pos 300): start 9.855 / 10.436 / 12.440 / 14.733 -> end 9.899 / 10.221 / 10.503 / 11.147 ms
(relative 1 / 1.032 / 1.061 / 1.126). Final dev: 116.25 tok/s, 1.188 tok/step, 10.22 ms/step; code 122.5,
math 128.1, structured 139.4, zh_prose 100.3, en_prose 102.5, explain ~109.8. G2 top1 0.9928-0.9954 over the round
(q8 activations are what llama.cpp's own mmvq does; fidelity did not drop).

### What I learned (including negatives)
- The T>1 cost was L1/smem bandwidth on fp32 activations, not DRAM or ALU. Counting bytes per SM clock predicted
  the cost curve exactly; int8 activations removed it (T=4 head 2.21 -> 1.21 ms, ffn_down 3.18 -> 2.34).
- Prologue quantization in every block is fine for K=4096 norm-fed matvecs (~1-2 us per call at T=1) but terrible
  for plain-input matvecs with K=12288 (ffn_down: 512 blocks each re-quantize 48 KB x T; T=1 +0.13 ms, T=4 6.5 ms).
  Quantize once in the producer's epilogue instead (needs a producer whose block holds whole q8 groups).
- Producer layout matters: a gateup block with 4 rows per warp processed sequentially was slower (T=2 4.14 -> 4.56)
  than 2 rows interleaved per pass; 384 blocks (32 rows) lost ~0.04 ms at T=1 vs 768 blocks (16 rows).
- int8 removes I2F work: at T=1 ffn_down got 0.025 ms faster and gdn_out 0.026 faster; the dual gateup at T=1 is
  still ~0.02 ms slower than the fp32 one (prologue).
- Per-lane prefetch.global.L2 of a warp's first lines before the prologue: T=1 +0.02, T>1 -0.02..-0.04 ms (null).
- Last-block-done fusion of attn_combine into attn_split: +0.04 ms at every T. Serializing the combine in one block
  per head costs more than the kernel boundary; do not use last-block patterns to save launches (r1 h13, r2 h25).
- Tail prefetch (32 blocks x 2 MB) is still optimal after the kernel changes (NPF 16..96, 1..4 MB all within 0.01 ms).
- Grid-stride caps: uncapped is best at T=1 but costs +0.3/+0.6 ms at T=3/T=4; choose per T (graphs are per T).
- Draft policy: cheaper verification made deeper drafts profitable (h18, h24 together +1.05%). Longest-suffix-match
  drafting (up to 8 tokens) simulates exactly the same as the current N=3,2,1 lookup. Prose loses slightly with
  depth 2 behind 1-gram (each rejected draft costs +3-6% of a step) but the geomean gains.

### Profile at the end (T=1, pos 300, EVO_PROF; events add ~2.4 us each; unprofiled 9.900 ms)
gateup 4.013 (853 GB/s), ffn_down 2.033 (842), gdn_in 1.547 (834), head 1.186 (911), gdn_out 0.541 (791),
att_qkv 0.430 (829), gdn_step 0.218, att_o 0.180 (793), attention small kernels 0.138, argmax+embed 0.013.
Matvec sum 9.93 ms vs 9.20 ms at 916.7 GB/s: ~0.7 ms of per-kernel ramp/tail over ~129 matvecs is the main loss.

### What the next round should do first
1. Run `EVO_STEPBENCH=1` and `EVO_SPECTEST=1` to confirm the baseline (9.90 / 10.22 / 10.50 / 11.15 ms; 0 mismatches).
2. Attack per-matvec ramp/tail (~0.7 ms at T=1). Round 1 showed PDL and preloads hurt; ideas not yet tried:
   fusing GDN out-projection + gateup prologue chain differently, a persistent kernel per layer with a grid barrier
   (risky), or merging the attention small kernels (0.14 ms) into fewer launches.
3. After any change to step costs, re-run `tools/depthsim.py` with the new STEPBENCH numbers.

## Round 3 (2026-12-11): draft sources; 116.24 -> 122.88 tok/s dev

### Diagnosis that drove the round
Start: STEPBENCH T=1..4 = 9.898 / 10.218 / 10.497 / 11.145 ms (= end of round 2). The GGUF has no MTP/nextn tensors
(block_count 32), so no self-draft head. Two kernel-side ideas were tested first and refuted (below); the decisive
observation was the step-cost curve itself: a T=2 step costs only +3.2% over T=1, so a 1-token draft pays as soon as
it is accepted more than ~3% of the time. Before this round ~770 dev decode steps drafted nothing (no n-gram match).

### What changed in the engine (all host-side draft policy except h30; lossless: SPECTEST 0 mismatches, G3 1.0)
Draft order per step (`main.cu`, speculative loop):
1. n-gram (N=3,2,1, most recent match, depths (2,2,3)) - unchanged;
2. h32/h33 lookahead pool: `pool[d] = res[acc]` is recorded for every rejected draft token d (the model's argmax
   after d); if the current last token is a pool key, draft pool[last] and one more token (pool chain, else the
   n-gram draft of hist+[pool token]);
3. h29 Jacobi token: argmax of the rejected column of the previous step (prediction after the wrong token);
4. h28 gapped cascade: (h[-3], h[-2]) matched earlier -> token 3 after; h[-2] matched -> token 2 after; else the
   most frequent generated token.
h30: `q8_stage<T, PRO 1, PAR>` loads/reduces all T columns behind one barrier; used by mvq_gu_kernel (all T) and by
mvq_kernel only for T >= 3 (for T=2 it changed mvq_kernel<2,1,*> from 80 to 64 registers and made it slower).
Env switches: EVO_NOFB, EVO_NOJAC, EVO_NOPOOL, EVO_NOPOOLEXT, EVO_POOLALL (off), EVO_FBSTAT=1 (per-source
acceptance on stderr, also pool vs Jacobi shadow stats). Tools: tools/fallsim.py, fallsim2.py (fallback policies on
dev refs), tools/treesim.py (tree verification estimate).

### Results (dev, `evo check`, one block each; devtest = tools/devtest.py 12 256, very stable: +-0.03 tok/s)
| id | change | predicted | measured | status |
|---|---|---|---|---|
| h26 | persisting-L2 window (40 MB) over the 50 MB GDN state | +0.8% | T=1 flat, T>1 +0.06..0.26 ms | abandoned |
| h27 | side-branch (forked graph) L2 prefetch of ssm_out / wo during gdn_step / attention | +1.5% | null (STEPBENCH +-0.005) | abandoned |
| h28 | gapped-context fallback draft when no n-gram matches | +1.5% | +2.2% (118.79) | kept |
| h29 | Jacobi reuse of the rejected column's argmax | +0.5% | +1.6% (120.69) | kept |
| h30 | column-parallel int8 prologue (gateup all T, mvq T>=3) | +0.5% | +0.23% (120.97) | kept |
| h31 | launch next step before writing the tok line | +0.3% | null (devtest A/B/A/B) | abandoned |
| h32 | lookahead pool of counterfactual bigrams | +0.3% | +1.1% (122.34) | kept |
| h33 | pool drafts + 1 extension token (POOLALL variant null) | +0.4% | +0.44% (122.88) | kept |
| h34 | pool before 1-gram n-gram drafts | +0.2% | -0.25% (devtest) | abandoned |
| h35 | gapped stages before the Jacobi token | +0.1% | -1.5% (devtest) | abandoned |

Final dev: 122.88 tok/s, 1.275 tok/step, 10.372 ms/step; code 127.2, math 134.1, structured 149.8, zh_prose 107.3,
en_prose 107.8, explain 116.6. STEPBENCH 9.899 / 10.203 / 10.482 / 11.056 ms. G2 top1 0.9941 (unchanged), G3 1.0.

### What I learned (including negatives)
- Draft policy beat kernel work by 25x this round (+5.5% vs +0.2%). With cheap verification, the question is not
  "is there a reliable draft" but "is there any guess above ~3%". Prose went 1.02-1.04 -> ~1.08-1.10 tok/step.
- Acceptance per source (devtest EVO_FBSTAT): n-gram 24.7%; pool 36% (when available, ~100 of ~2500 steps);
  Jacobi 10.9%; gapped cascade 7% (18.6% on the few steps left for it after Jacobi). Order matters: putting the
  gapped matches before Jacobi lost 1.5% (and changes which drafts get rejected, i.e. what the pool learns); putting
  the pool before 1-gram matches lost 0.25% (the real most-recent follower is better than a counterfactual one).
- Recording pool pairs from the columns AFTER the first rejected one is useless (more wrong context).
- Extending low-precision drafts (cascade, Jacobi) by a second token loses (sim: 115.50 -> 113.75); extending the
  36% pool draft wins (+0.45%). Rule: a 3rd column (+2.7%) needs P(first) x P(second) > ~3%.
- Tree verification (several alternative first tokens) with history-derived candidates loses in simulation
  (main 115.70, +1 alt 115.49, +2 alts 114.46): alternatives are too weak for the column cost.
- Draft depths re-swept with the new sources (EVO_DEPTH): (2,2,3) still best; (2,3,3) -0.1%, (1,2,3) -0.6%.
- Persisting L2 (device max 40 MB) for the GDN state does nothing at T=1: gdn_step is a latency chain during which
  DRAM is idle anyway, and the carve-out hurts T>1 (less normal L2).
- With 60% of ssm_out's bytes prefetched into L2, mv_gdn_out was only 1.1 us/layer faster: the matvec's per-kernel
  loss is not DRAM latency/bandwidth. Do not expect L2 tricks to fix ramp/tail.
- Host side is not a bottleneck: pipelined NOSPEC T=1 9.89 ms/step vs synchronous spec step 9.899; writing the tok
  line after launching the next step changed nothing.
- h30 lesson: a prologue change can alter the register allocation and schedule of the MAIN loop (80 -> 64 regs for
  mvq_kernel<2,1,*>, +0.06 ms each for gdn_in/att_qkv); check per-kernel profiles at every T, not only the total.

### What the next round should do first
1. `EVO_STEPBENCH=1`, `EVO_SPECTEST=1` and `EVO_FBSTAT=1 python3 tools/devtest.py 12 256` to confirm the baseline
   (9.899 / 10.203 / 10.482 / 11.056 ms; 0 mismatches; devtest ~122.9).
2. Almost every step is now a T=2 step, so the T=2 overhead (+0.30 ms = 3%) is paid everywhere: profile T=2 vs T=1
   per kernel (`EVO_STEPBENCH=1 EVO_PROF=1`) and attack ffn_down (+1.9 us/call with no prologue), gateup, gdn_step.
3. More model-derived drafts in the spirit of the pool (highest precision source): e.g. a 2-token-keyed pool, or
   spending a cheap extra column on lookahead guesses whose outputs fill the pool.

## Round 4 (14:35-16:05 budget; work ended ~15:20)

Start: champ-r3, dev 122.88 (devtest 122.90), STEPBENCH T=1..4 9.901 / 10.204 / 10.484 / 11.057 ms (re-measured, same
as the end of r3). No ncu/nsys in this toolkit: every decision below is from CUDA-event profiles (EVO_PROF), STEPBENCH
and devtest.

### What I changed (all lossless: EVO_SPECTEST 0 mismatches at T=1..4 after each kernel change; G2 0.9941, G3 1.0)
- h36 `mvq2_kernel<T, PRO, EPI>`: the int8 matvec with an adjacent row pair per warp (grid-stride over pairs); per-row
  arithmetic identical to `mvq_kernel`. Used at T >= 3 (`r2t`, EVO_2RT) for the norm-fed matvecs (gdn_in, att_qkv,
  head; grid cap 336 = 4 blocks/SM, EVO_GCAP2) and the residual ones through `mvres<T>()` (ffn_down, ssm_out, wo;
  256 blocks). gateup already had 2 rows x 2 matrices per warp.
- h37 draft depths (1-gram, 2-gram, 3-gram) = (3, 3, 3) (was (2, 2, 3)).
- h39 `mvq_gu_kernel` main loop `#pragma unroll (T <= 2 ? 3 : 2)`.
- h40 unroll macros `U1N U1R U2N U2R U3 U4` (T, family; N = norm-fed mvq_kernel PRO 1, R = residual PRO 2, U3/U4 =
  mvq2_kernel). Only U2R changed (4 -> 6). `engine/build.sh` passes `$EVO_XFLAGS` to nvcc so sweeps need no edits:
  `(cd engine && EVO_XFLAGS="-DU2R=5" ./build.sh)`. Remember to rebuild without it afterwards.
- h41 tail prefetch from the last 64 blocks of each matvec (was 32), 2 MB.

### Results (dev, `evo check`, one block each)
| id | change | predicted | measured | status |
|---|---|---|---|---|
| h36 | 2 rows per warp int8 matvec at T >= 3 | +0.6% | +0.6% (123.60) | kept |
| h37 | depths (3,3,3) | +0.4% | +0.84% (124.64) | kept |
| h38 | 2 rows per warp at T = 2 (per family) | +0.3% | T=2 +0.07 ms (residual), noise (norm-fed) | abandoned |
| h39 | gateup unroll 3 at T <= 2 | +0.2% | +0.23% (124.93) | kept |
| h40 | mvq unroll per T/family (T=2 residual 6) | +0.3% | +0.42% (125.46) | kept |
| h41 | tail prefetch from 64 blocks | +0.15% | +0.08% (125.56) | kept |
| h42 | sequential-column gateup prologue at T=2 | +0.1% | T=2 +0.12 ms | abandoned |

Final dev 125.56 tok/s (+2.2% over champ-r3 dev), 1.292 tok/step, 10.293 ms/step; code 131.5, math 136.8,
structured 156.8, zh_prose 108.1, en_prose 109.0, explain 117.9. STEPBENCH 9.867 / 10.073 / 10.367 / 10.531 ms.

### What I learned (including negatives)
- At T >= 3 the one-row-per-warp int8 matvec was issue-bound (T activation loads + T x 7 ALU ops per 16 weights):
  sharing each activation load between 2 rows took T=4 from 11.057 to 10.555 ms (-0.5 ms, more than predicted) but
  T=3 only -0.08 ms. At T <= 2 it is the opposite: 2 rows per warp halves the block count (256 residual blocks) and
  loses (+0.07 ms at T=2, +0.1 ms at T=1). Rows per warp must be chosen per T.
- Grid caps for mvq2 at T >= 3: 336 > 168 > 672 > 1008/1344 (by 0.1-0.2 ms at T=4).
- Cheaper deep steps change the best draft policy: (3,3,3) gained +0.84% on dev, all of it on code/math/structured.
  depthsim put (3,2,3) and (3,3,3) within 0.07% of each other; devtest A/B decided. The sims remain good for ranking
  but not for picking among near-ties (they lack pool/Jacobi).
- Unroll factors matter at the 1% level per kernel and interact with T: gateup unroll 3 helps T=1/2 but hurts T=4
  (+0.06 ms); the residual mvq at T=2 likes 5-7 (12 is +0.2 ms); mvq2 at T >= 3 is best at 4 (2/3/6/8 all worse by
  0.1-0.5 ms). Sweep per T, never one value for all T.
- Simulation-only drops: per-request adaptive n-gram depth (tools/adaptsim.py: +0.16% best), TMAX = 5 with a 4th
  draft token (+0.17% at an optimistic T=5 cost of 10.75 ms). Engine data point: depth 1 everywhere helps prose
  prompts by ~1% but loses 5-12% on code/struct, so a static per-category split is not available (no category at
  run time) and the online version is too slow to converge in 128 tokens.
- Remaining T=2 penalty over T=1 (EVO_PROF, ms/step): gateup +0.079, att_qkv +0.030, gdn_step +0.023, ffn_down +0.022,
  gdn_out +0.018, gdn_in +0.015, attn_split +0.014, head +0.012 (total ~0.23). T=4: gateup +0.13, gdn_step +0.12,
  ffn_down +0.12, gdn_out +0.10, gdn_in +0.08, attn_split +0.05.

### What the next (final) round should do first
1. Confirm the baseline: `EVO_STEPBENCH=1` (9.867 / 10.073 / 10.367 / 10.531 ms), `EVO_SPECTEST=1` (0 mismatches),
   `python3 tools/devtest.py 12 256` (~125.5).
2. Cheap sweeps with `EVO_XFLAGS` / env knobs, per T: U2N at T=2 with other grid caps; separate 1-row vs 2-row
   choice for the residual family at T=3 (h36 switched both families together at T >= 3); gateup with 2 row pairs
   per warp at T >= 3 (it is +0.13 ms at T=4).
3. Then the larger items: attention prep fused into split (0.16 ms/step), the gdn_step chain at T >= 2.
4. Keep the round short and safe: it is the last one, and a regression cannot be fixed afterwards.

## Round 5 (15:22-16:52 budget; work ended ~16:10, final round)

Start: champ-r4, dev 125.56, STEPBENCH T=1..4 9.867 / 10.075 / 10.369 / 10.530 ms (re-measured = end of r4).
New tool: `tools/occ/occ.cu` (includes the engine with `main` renamed, prints registers and blocks/SM per kernel via
`cudaOccupancyMaxActiveBlocksPerMultiprocessor`). `tools/sweep.sh VAR v1 v2 ..` (STEPBENCH per env value) and
`tools/xsweep.sh "-DX=1" ..` (STEPBENCH per compile flag set, rebuilds plain at the end).

### Results (dev, `evo check`, one block each; devtest = tools/devtest.py 12 256 geomean)
| id | change | predicted | measured | status |
|---|---|---|---|---|
| h43 | gateup grid-stride over 16-row groups at T >= 3, grid 672; residual grid sweep | +0.4% | +0.1% (125.69) | kept |
| h44 | register caps: `__launch_bounds__` min blocks 5 for norm-fed mvq T=1, 2 for mvq2 T=4 | +0.2% | +0.05% (125.75) | kept |
| h45 | 1-row residual at T=3 (own threshold); gateup unroll re-sweep | +0.15% | null / worse | abandoned |
| h46 | one pool-chained extra token behind Jacobi / fallback drafts | +0.3% | +0.5% (126.38) | kept |
| h47 | pool-chain extension behind short n-gram drafts; pool-only h33b token | +0.15% | null | abandoned |

Final dev 126.38 tok/s (+0.65% over champ-r4's 125.56 dev), 1.303 tok/step, 10.308 ms/step; code 132.8, math 137.0,
structured 160.0, zh_prose 108.4, en_prose 109.3, explain 118.2. STEPBENCH 9.857 / 10.070 / 10.298 / 10.501 ms.
G2 0.9941, G3 1.0, SPECTEST 0 mismatches at T=1..4 after every kernel change.

### What I learned (including negatives)
- Wave quantization is NOT what costs time in the residual matvecs: 512 blocks at 4/SM (1.52 waves) beats every
  grid that fits one wave (336, 256) or has more blocks. Memory-bound grid-stride kernels prefer more, smaller blocks.
- But gateup at T >= 3 (2 blocks/SM, 768 blocks = 4.57 waves) gains from grid-stride with 672 blocks (exactly 4 waves):
  T=3 10.455 -> 10.297 ms. Writing gateup as a grid-stride loop costs 0.05-0.07 ms at T <= 2 even at the same grid
  (codegen), so the loop is compiled per T (T <= 2 keeps one group per block).
- `__launch_bounds__(256, 1)` is NOT the same as `__launch_bounds__(256)`: an explicit 1 raised register use
  (58 -> 84 for mvq<1,1,0>) and lowered occupancy. Leave the second argument out (0) unless you want a cap.
  Caps that force spills are very costly (mvq2 T=3 at 3/SM +0.67 ms; gateup T>=3 at 3/SM +0.13/+0.24 ms).
- The draft side still had more value than the kernels: with T=3 only +2.2% over T=2, one pool-chained token behind
  the 1-token Jacobi/fallback drafts pays (+0.5%), but a 1-token n-gram lookup as the extension source is worse than
  the pool chain alone, and a 3rd token loses. Depth (3,3,3) is still best; pool ext on/off is neutral now.
- Gains this round are ~+0.65% dev, likely too small for the evaluation CI to clear 1.0 against champ-r4.

### If there were a next round
1. The remaining per-step overhead is per-matvec ramp/tail (~0.7 ms at T=1 over 9.20 ms roofline). The biggest single
   items: gateup ~6 us/call over bytes/BW (prologue recomputed per block), gdn_in ~5 us/call. A persistent
   gateup+down kernel or an amortized prologue at T <= 2 without the codegen penalty of the loop form.
2. gdn_step chain at T >= 2 (+0.10 ms at T=4 over T=2) and attention split at T=4 (+0.04 ms).
3. Draft policy: tokens/step is 1.30; prose categories are at 1.08-1.12. Only model-derived drafts (pool, Jacobi)
   still pay; consider recording more counterfactual pairs per step only from the first rejected column (h33a null).
