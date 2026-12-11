# Playbook: priors from earlier InferEvolver-style projects

These are priors, not rules. They come from flash-qwen4-infer, a from-scratch CUDA engine for Qwen4-35B-A3B on an
RTX 5080 that went from 43 tok/s (first correct version) to 202 tok/s plain and 312-554 tok/s with self-speculation,
2.0-2.65x llama.cpp. Trust measurements on this machine over anything written here.

## Order of work that paid off

1. **Correct first.** A plain, obviously correct engine validated against the reference before any optimization.
   Every later step is a diff against something known to be right.
2. **Count bytes.** At batch 1, decode is bound by DRAM bandwidth: time per token >= weight bytes read per token /
   bandwidth. The roofline in `.evo/derived.json` gives the ceiling. When a target is above the ceiling, only an
   algorithmic change (reading the weights once for several tokens) can reach it.
3. **Matrix-vector kernels near bandwidth.** 128-bit coalesced loads, quantized weights consumed in their storage
   format (int8 dot products with dp4a, or dequantize in registers), enough independent loads in flight per SM, and
   all SMs busy. For skinny shapes, split the reduction (split-K) so the grid fills the GPU.
4. **Launch overhead.** A token costs a few hundred kernels; at about 100+ tok/s, launch latency becomes a visible
   share.
   - Fix it with CUDA graphs for the decode step, by fusing small ops (norm+quantize, residual adds,
     activation+gating, gate/up projections that share an input), and with Programmatic Dependent Launch.
   - In flash-qwen4-infer, graphs plus fusion took 184 to 202 tok/s.
5. **Algorithmic step.**
   - Speculative decoding verified by the model itself raises tok/s above the plain ceiling. Verification of T
     tokens costs about one weight read.
   - It is lossless only if the batched verification is bit-identical to single-token steps. Check that explicitly
     (T = 1..4 against T = 1).
   - Drafts can come from a draft head if the GGUF has one, or from n-grams in the prompt and output (cheap, but low
     acceptance on free text).

## Measurement lessons

- Single runs lie. Use paired, interleaved runs and intervals; `evo check` gives one block, while the official
  evaluation interleaves several.
- The first request after a load is slower, because of caches and clocks. Warm up.
- Greedy outputs of two engines diverge at near-ties, so compare speed over the same lengths, not the same text.

## Things that did NOT pay off there (measured, then reverted)

- A fusion that lowers occupancy or adds register pressure can be slower than the two kernels it replaced.
- Splitting a small kernel finer (more blocks) when it was already latency-bound.
- Skipping work based on runtime statistics, when the skip check costs as much as the work.

## Linear-attention (Gated DeltaNet) layers, if the model has them

- The recurrent state (per head: k_dim x v_dim, fp32) is read and written every token. Count it in the byte budget.
- A depthwise causal conv1d (kernel 4) precedes the delta rule; its last 3 inputs are state too.
- Get the exact gating, normalization and ordering from the reference implementation
  (`src/models/` in the llama.cpp source) rather than from memory.
