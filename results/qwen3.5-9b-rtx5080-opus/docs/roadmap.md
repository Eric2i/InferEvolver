# Roadmap

Ranked hypotheses. Score = predicted gain (% dev tok/s) x probability / cost (hours).
Roofline: 8.44 GB of weights per token at 916.7 GB/s -> 9.20 ms/step -> 108.7 tok/s at 1 token/step.
GDN recurrent state adds 50 MB read + 50 MB write per token (~0.11 ms): practical single-token floor ~9.31 ms.
llama.cpp: 93.95 tok/s dev.

## State after round 1 (commit 64ff747, see journal for details)
- Dev 112.02 tok/s (1.164 tokens/step, 10.39 ms/step). T=1 step 9.85 ms (93.4% of weights roofline).
- Verification step cost (EVO_STEPBENCH, pos 300): T=1 9.854, T=2 10.436, T=3 12.436, T=4 14.735 ms.
- The harness tok/s is decode only (from the first emitted chunk on); prefill speed only affects ttft and check time.
- Draft policy: n-gram (3,2,1), depth 2 behind 3/2-gram matches, 1 behind 1-gram. Simulated geomean x1.083 vs plain.

## T=1 profile (EVO_PROF, pos 300, ms/step incl. ~2.4 us event overhead per kernel)
gateup 3.99 | down 2.04 | gdn_in 1.53 | head 1.18 | gdn_out 0.57 | att_qkv 0.43 | gdn_step 0.25 | att_o 0.19 |
attn prep/split/combine 0.13 | argmax+embed 0.01.
EVO_BENCH per-call overhead over bytes/BW: plain matvec ~2.6-3.5 us, rmsnorm prologue +1.4 us.

## Where a T=2 verification step spends its extra 0.58 ms (EVO_STEPBENCH + EVO_PROF, after h15)
norm_rows 0.26 (65 launches x ~4 us; T=1 folds the norm into the matvec prologue) | ffn_down +0.26 | gdn_out +0.12 |
gdn_step +0.04 | att_o +0.03; gateup is not slower (3.92 vs 3.99). At T=4: gdn_in 2.85, head 2.21, att_qkv 0.80 (x1.9):
the plain T-column matvec becomes ALU bound past T=2 -> int8 activations (rank 1) target exactly this.
Removing norm_rows without the occupancy/epilogue penalties of h11/h13 would be worth ~0.26 ms per T>1 step
(~0.5% overall at the current draft rate); e.g. a 1-column-per-block prologue that keeps fp32 x*nw*scale identical.


## Round 2 analysis (19:20, before h16)
STEPBENCH at start: T=1 9.855, T=2 10.436, T=3 12.440, T=4 14.733 ms. T=4 profile vs T=1: gdn_in 2.85 vs 1.53, head
2.21 vs 1.18, att_qkv 0.80 vs 0.43, ffn_down 3.18 vs 2.04, gateup 4.38 vs 3.99 (dual: 2 weight bytes per activation load).
Model: at ~900 GB/s an SM consumes ~0.67 weight int4 (16 B) per clock; each needs 64 B of fp32 activations PER COLUMN
from L1/smem (~128 B/clk/SM): T=1 33%, T=2 67%, T=3 100%, T=4 134% of L1 bandwidth -> exactly the measured cost
curve. ffn_down's fp32 input at T=4 (192 KB) does not even fit L1. Also: int8->fp32 conversion (I2F, 16/clk/SM) is
used at ~67% of its rate at T=1 for every matvec.
=> h16 (rank 1, now with evidence): int8 activations (per-32 absmax scale, llama.cpp q8_1 rounding) staged in shared
memory by every matvec's prologue (rmsnorm / plain), dp4a dot products. Same code for T=1 and T>1 (G3-safe).
Predicted: T=4 step -> ~10.6 ms, T=3 ~10.3, T=2 ~10.0; T=1 unchanged +-1%. With the current draft policy ~+3% dev;
with deeper drafts re-tuned by specsim maybe +5%. P=0.6, cost 1 h. Score 3.

## State after round 2 (commit 9caaf2f, see journal)
- Dev 116.25 tok/s (1.188 tokens/step, 10.22 ms/step). STEPBENCH T=1..4: 9.899 / 10.221 / 10.503 / 11.147 ms
  (relative 1 / 1.032 / 1.061 / 1.126). int8 activations everywhere (dp4a), lossless across T.
- T=1 profile: matvecs 9.93 ms profiled vs 9.20 at full bandwidth -> ~0.7 ms of per-kernel ramp/tail over ~129
  matvecs; gdn_step 0.22; attention small kernels 0.14; GDN state traffic ~0.11 (not in the weights roofline).
- Drafts: n-gram (N=3,2,1) depths (2,2,3) = simulated optimum (tools/depthsim.py). Prose ~1.0 tok/step.

## Ranked hypotheses for round 3+

| Rank | Hypothesis | Bottleneck / evidence | Gain % | P | Cost h | Score |
|---|---|---|---|---|---|---|
| 1 | Attention: prep fused into split (q norm/rope per block, new k/v computed by the owning chunk); NOT combine via last-block-done (r2 h25: +0.04 ms) | 3 kernels x 8 layers = 0.14 ms/step; ~2 boundaries x 8 x ~3 us removable | +0.5 | 0.5 | 1.0 | 0.25 |
| 2 | Fewer matvec boundaries: GDN in_proj and attention wqkv are separate from the preceding ffn_down only by the rmsnorm; try computing ffn_down + next layer's norm-fed matvec as one kernel with a grid-wide flag barrier (deterministic) | ~5 us ramp/tail x 129 matvecs = 0.7 ms | +2 | 0.2 | 2.5 | 0.16 |
| 3 | Cheaper GDN step (latency chain conv -> l2norm -> delta -> norm, 9 us x 24 layers) | 0.22 ms/step | +0.5 | 0.3 | 1.0 | 0.15 |
| 4 | gateup T=1 still 0.02 ms slower than fp32 (prologue); head/gdn_in prologue | small | +0.2 | 0.4 | 0.5 | 0.16 |
| 5 | Host gap in the synchronous speculative loop (draft for both outcomes ahead of time) | ~20 us/step between graphs | +0.2 | 0.6 | 0.5 | 0.24 |
| 6 | T=4 steps for prefill/score (bit-identical) | not timed; faster checks/ttft only | 0 | 0.9 | 0.5 | enabler |

## Do not retry (measured in rounds 1-2)
- PDL on every kernel (+0.1 ms); register preload of weights before griddepcontrol.wait (+0.9-1.4 ms).
- cp.async.bulk.prefetch.L2 of a kernel's own rows at entry (+0.35 ms); prefetch issued from short kernels (null).
- rmsnorm scale applied after the dot reading x*nw from L1 (-2.3%); smem-staged T-column norm (T=2 +0.6 ms).
- Extra epilogue code in mvT (last-block norm): slows every instantiation (-2.7%).
- MV_WARPS 4 or 16 (8 is best); grid caps; 2-row-per-warp matvec for T=2 (only helps T>=3).
- More blocks for the GDN step beyond the h15 4-block cluster (it is latency-chain bound).
- Draft policies: frequency-based continuation, adaptive gating, depth >= 2 behind 1-gram matches.
- (r2) Quantizing a plain fp32 input in every block's prologue (ffn_down K=12288: T=1 +0.13 ms, T=4 x2); quantize in
  the producer instead. Sequential 4-rows-per-warp producer blocks (slower than 2 interleaved rows).
- (r2) Per-lane prefetch.global.L2 of a warp's own first weight lines before the int8 prologue (null).
- (r2) Longest-suffix-match drafting up to 8 tokens (same as N=3,2,1); tail-prefetch re-sweeps (flat).
- (r2) attn_combine folded into attn_split via last-block-done counter (h25: +0.04 ms/step at every T).

## Round 3 plan (13:50, 90-minute round)
Start: STEPBENCH T=1..4 = 9.898 / 10.218 / 10.497 / 11.145 ms (same as end of r2). GGUF has no MTP/nextn tensors
(block_count 32, no `nextn` names), so no self-draft head: drafts stay n-gram.
New evidence: `cudaDevAttrMaxPersistingL2CacheSize` = 40 MB on this RTX 5080 (L2 64 MB), max window 128 MB. The GDN
recurrent state (`ssm_state`, 24 x 32 x 128 x 128 fp32 = 50.3 MB, one contiguous buffer) is read and rewritten every
step and currently evicted by the 8.4 GB weight stream: ~100 MB DRAM traffic/step = ~0.11 ms at 916.7 GB/s.

| Rank | Id | Hypothesis | Bottleneck / evidence | Gain % | P | Cost h | Score |
|---|---|---|---|---|---|---|---|
| 1 | h26 | Persisting L2 access-policy window over `ssm_state` (40 MB carve-out, hitRatio 40/50.3) set on every kernel node of the captured graphs | ~80 of 100 MB state DRAM traffic/step (~0.09 ms) + shorter gdn_step read latency | +0.8 | 0.5 | 0.4 | 1.0 |
| 2 | h27 | Host gap of the synchronous speculative loop: overlap draft computation/host bookkeeping with the step | ~20 us/step between graphs | +0.2 | 0.5 | 0.5 | 0.2 |
| 3 | h28 | Attention prep fused into split | 0.14 ms/step in 3 small kernels x 8 layers | +0.5 | 0.4 | 1.0 | 0.2 |

13:50 h26 measured: no T=1 gain at any carve-out (16-40 MB), T>1 +0.06..+0.26 ms -> abandoned. Conclusion: DRAM is
idle during the GDN/attention latency chains. That makes a parallel prefetch branch the next best bet:
| 1 | h27 | Side-branch (forked graph stream) L2 prefetch of ssm_out / wo beyond the 2 MB tail prefetch, running concurrently with gdn_step / attention small kernels, joined before the projection | DRAM idle ~7 us x 24 + ~15 us x 8 per step; a ~6 MB prefetch saves ~4-6 us per GDN layer if L2 reads are ~2x DRAM | +1.5 | 0.4 | 0.7 | 0.86 |

13:52 h27 measured: null (gdn_out saves only ~1.1 us/layer with 60% of its bytes in L2; the join extends gdn_step).
New lever from simulation (tools/fallsim.py): T=2 costs only +3.2%, so steps WITHOUT any n-gram match (~770 on dev)
should still draft 1 token whenever P(accept) > 3.2%. Gapped-context fallback cascade accepts ~7%: sim +2.0%.
| 1 | h28 | Fallback 1-token draft (skip-gram (h-3,h-2)->+3, h-2->+2, else mode of generated) when no n-gram matches | ~770 undrafted dev steps, break-even acceptance 3.2%, sim acceptance 7.0% | +1.5 | 0.7 | 0.4 | 2.6 |
| 2 | h29 | Jacobi reuse: after a rejected draft at column 1, use that column's argmax (prediction after the wrong token) as the next step's draft when no n-gram matches | free information; acceptance unknown (needs the engine to measure) | +0.5 | 0.3 | 0.5 | 0.3 |

## State after round 3 (engine = commit 8986f86, see journal)
- Dev 122.88 tok/s (1.275 tok/step, 10.372 ms/step). STEPBENCH T=1..4 9.899 / 10.203 / 10.482 / 11.056 ms.
- Draft order: n-gram (2,2,3) > lookahead pool (+1 ext) > Jacobi token > gapped cascade/mode. Nearly every step is
  T>=2 now. Acceptance: n-gram 25%, pool 36% (rare), Jacobi 11%, cascade 7%.
- Measured nulls: persisting L2 for GDN state, side-branch L2 prefetch, emit reorder, tree verification (sim),
  pool before 1-gram, gapped before Jacobi, POOLALL, depth changes.

## Ranked hypotheses for round 4+

| Rank | Hypothesis | Bottleneck / evidence | Gain % | P | Cost h | Score |
|---|---|---|---|---|---|---|
| 1 | Cheaper T=2 step: per-kernel T=2 vs T=1 profile; ffn_down +1.9 us/call w/o prologue, gateup +3 us, gdn_step +1.2 us/layer | T=2 paid on ~every step: +0.30 ms (3%) | +1.0 | 0.4 | 1.0 | 0.40 |
| 2 | More pool coverage: 2-token keyed pool entries / pool chain depth tuning / pool from prompt-phase counterfactuals | pool 36% acceptance but ~4% of steps | +0.8 | 0.4 | 0.7 | 0.46 |
| 3 | Lookahead-style extra column: append a guess column whose output only feeds the pool (cost +2.7%/step) | needs pool hit-rate x precision gain > 2.7% | +1.0 | 0.2 | 1.5 | 0.13 |
| 4 | Persistent per-layer matvec kernel (deterministic grid barrier) to remove kernel boundaries | ~0.4 ms ramp/tail over ~129 matvecs; L2 residency does not help (h27) | +3 | 0.15 | 3 | 0.15 |
| 5 | Attention prep fused into split | 0.14 ms/step in small kernels | +0.3 | 0.4 | 1 | 0.12 |

## Do not retry (round 3)
- Persisting-L2 access-policy window over the GDN state (any carve-out 16-40 MB; T>1 slower).
- Forked-graph prefetch of the next projection during gdn_step/attention (join extends gdn_step; L2 hits barely help).
- Writing the tok line after launching the next step (host gap is ~9 us; null).
- Tree verification with history-derived alternative first tokens (sim: loses).
- Pool draft before a 1-gram n-gram draft (-0.25%); gapped matches before the Jacobi token (-1.5%); pool pairs from
  columns after the first rejected one (null); a 2nd token behind cascade/Jacobi drafts (sim: loses).
- Column-parallel prologue in mvq_kernel T=2 (register/schedule change makes the main loop slower).

## Round 4 plan (14:50, 90-minute round)
Baseline re-measured: STEPBENCH T=1..4 9.901 / 10.204 / 10.484 / 11.057 ms; devtest 122.90 tok/s (12 x 256).
Per-kernel T=4 vs T=1 (EVO_PROF): gdn_in +0.32 ms, ffn_down +0.29, gdn_step +0.12, gdn_out +0.10, att_qkv +0.09,
gateup +0.17 (gateup already shares each activation load between 2 rows x 2 matrices). In int8 mode every other
matvec (mvq_kernel, PRO 1 and PRO 2) is one row per warp at every T: per 16 weights, T activation loads (smem or
L1) + T x (4 dp4a + I2F + FMUL + FFMA) -> issue-bound at T >= 3.
No ncu/nsys in this toolkit (CUDA events only).
Checked and dropped before registering: per-request adaptive n-gram depth (tools/adaptsim.py: best +0.16% in sim,
noise; prose gains with depth 1 are offset by code/struct losses and the online estimate is too slow).

| Rank | Id | Hypothesis | Bottleneck / evidence | Gain % | P | Cost h | Score |
|---|---|---|---|---|---|---|---|
| 1 | h36 | 2 rows per warp for int8 matvecs at T >= 3 (norm-fed gdn_in / att_qkv / head and residual ffn_down / ssm_out / wo): one activation load per 2 rows, same per-row arithmetic (lossless across T) | T=4 +1.16 ms over T=1, 2/3 of it in 1-row mvq kernels; depthsim: T3 -0.10/T4 -0.30 ms -> +0.5%, -0.15/-0.45 -> +0.8% (code/math/struct) | +0.6 | 0.5 | 0.7 | 0.43 |
| 2 | h37 | Attention prep fused into split | 0.16 ms/step at T=2 in 3 small kernels x 8 layers | +0.3 | 0.4 | 1.0 | 0.12 |
| 3 | - | Adaptive depth (per request) | sim +0.16% | +0.1 | 0.3 | 0.3 | 0.1 |

## State after round 4 (engine = commit a5d740e, see journal)
- Dev 125.56 tok/s (1.292 tok/step, 10.293 ms/step). STEPBENCH T=1..4 9.867 / 10.073 / 10.367 / 10.531 ms
  (relative 1 / 1.021 / 1.051 / 1.067). Depths (3,3,3). mvq2 (2 rows/warp) at T >= 3; unroll per T via U* macros.
- Measured round-4 outcomes (predicted -> measured): h36 +0.6 -> +0.6, h37 +0.4 -> +0.84, h39 +0.2 -> +0.23,
  h40 +0.3 -> +0.42, h41 +0.15 -> +0.08; h38/h42 null/negative.

## Ranked hypotheses for round 5

| Rank | Hypothesis | Bottleneck / evidence | Gain % | P | Cost h | Score |
|---|---|---|---|---|---|---|
| 1 | Per-family rows/warp at T=3 (residual 1-row vs 2-row) + gateup 2 row pairs per warp at T >= 3 | gateup +0.13, ffn_down +0.12, gdn_out +0.10 ms at T=4 | +0.3 | 0.4 | 0.5 | 0.24 |
| 2 | Further per-T knob sweeps (U2N with grid caps, mvq2 caps per T) | unroll/caps moved steps 0.05-0.1 ms in r4 | +0.2 | 0.4 | 0.4 | 0.2 |
| 3 | Attention prep fused into split | 0.16 ms/step in 3 small kernels x 8 layers | +0.3 | 0.4 | 1.0 | 0.12 |
| 4 | gdn_step at T >= 2 (replay + new tokens sequential: +0.02 ms at T=2, +0.12 at T=4) | latency chain | +0.2 | 0.3 | 1.0 | 0.06 |
| 5 | Draft policy re-check under the new costs (2nd token behind pool/Jacobi) | T=3 only +2.9% over T=2 now | +0.2 | 0.3 | 0.5 | 0.12 |

## Do not retry (round 4)
- 2 rows per warp at T <= 2 for either family (residual: +0.07 ms at T=2, +0.1 ms at T=1; norm-fed: noise).
- One unroll factor for all T (gateup 3 hurts T=4; mvq2 anything but 4 is worse at T >= 3; residual 12 at T=2 +0.2 ms).
- Sequential-column gateup prologue at T=2 (+0.12 ms).
- mvq2 grid cap above 336 at T >= 3; tail prefetch 1 MB / 4 MB / off; T=2 grid cap other than 1344.
- Per-request adaptive n-gram depth (sim +0.16%), TMAX=5 drafts (sim +0.17%).

## Round 5 plan (15:38, 90-minute round, last round: keep it short and safe)
Baseline re-measured: STEPBENCH T=1..4 9.867 / 10.075 / 10.369 / 10.530 ms (= end of r4).
Per-call overhead over bytes/BW (EVO_PROF T=2, minus ~2.4 us event cost): gateup ~6 us/call, ffn_down ~2.7 us,
gdn_in ~5 us, gdn_out ~3.4 us. New evidence (tools/occ/occ.cu, cudaOccupancyMaxActiveBlocksPerMultiprocessor):
- residual mvq<T<=2, PRO 2>: 64/56 regs -> 4 blocks/SM = 336 resident; grid 512 -> 1.52 waves.
- mvq2<4,2,1> (residual T=4): 176 regs -> 1 block/SM = 84 resident; grid 256 -> 3.05 waves (last wave 4 blocks).
  mvq2<3,2,1>: 102 regs -> 2/SM -> 1.52 waves.
- gateup mvq_gu<1|2>: 4/SM (336), mvq_gu<3|4>: 2/SM (168); fixed grid 768 (FF/16) -> 2.29 / 4.57 waves, and the
  q8 prologue is recomputed by each of the 768 blocks.

| Rank | Id | Hypothesis | Bottleneck / evidence | Gain % | P | Cost h | Score |
|---|---|---|---|---|---|---|---|
| 1 | h43 | Grid size per T for the residual matvecs (grid-stride cap) and gateup (made grid-stride over 16-row groups, so the prologue is amortized), chosen by STEPBENCH sweep | wave quantization above; ~0.1-0.3 ms of per-call tails at T=2/4 | +0.4 | 0.4 | 0.5 | 0.32 |
| 2 | h44 | Register cap per T (__launch_bounds__ min blocks) for mvq2 T=4 (176 regs, 1 block/SM), gateup T>=3 (2/SM), mvq T=2 norm-fed (3/SM) | occupancy probe | +0.2 | 0.35 | 0.3 | 0.23 |
| 2b | h46 | Extend 1-token Jacobi/fallback (and pool) drafts to depth 2-3 via pool chain / 1-gram lookup | T=3 now only +2.2% over T=2 | +0.3 | 0.3 | 0.4 | 0.23 |
| 3 | - | gateup 2 row pairs per warp at T >= 3 | gateup +0.06 ms at T=4 vs T=2 | +0.15 | 0.3 | 0.7 | 0.06 |
| 3 | - | attention prep fused into split | 0.16 ms/step in 3 small kernels x 8 layers | +0.3 | 0.4 | 1.0 | 0.12 |

## State after round 5 (engine = commit 8c5d7e1, see journal)
- Dev 126.38 tok/s (1.303 tok/step, 10.308 ms/step). STEPBENCH T=1..4 9.857 / 10.070 / 10.298 / 10.501 ms.
- Measured round-5 outcomes (predicted -> measured): h43 +0.4 -> +0.1, h44 +0.2 -> +0.05, h45 +0.15 -> null,
  h46 +0.3 -> +0.5, h47 +0.15 -> null. Kernel-geometry predictions were too optimistic again; the draft one too
  pessimistic.

## Do not retry (round 5)
- Residual matvec grids other than 512 (T<=2) / 256 (T>=3); gateup grid-stride loop at T<=2 (+0.05-0.07 ms).
- Explicit `__launch_bounds__` min blocks of 1 (more registers); caps beyond those in h44 (spills).
- 1-row residual at T=3 (+0.47 ms); gateup unroll other than 3 (T<=2) / 2 (T>=3).
- n-gram lookup as a draft-extension source; 3rd extension token; pool-chain extension behind n-gram drafts;
  depths (2,3,3) / (3,2,3).
