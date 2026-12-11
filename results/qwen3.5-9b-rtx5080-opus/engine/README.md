# The champion engine, `champ-r4`

The engine the agent wrote and promoted, copied from tag `champ-r4` of [`../workspace.bundle`](../workspace.bundle).
Every line of it was written by the agent: one CUDA file, plus a small JSON parser.

| File | Lines | What it is |
|---|---|---|
| [`src/main.cu`](src/main.cu) | 1,972 | GGUF loader, Q8_0 repacking, 16 kernels, CUDA graphs, drafting, the stdin/stdout ABI |
| [`src/json.h`](src/json.h) | 94 | JSON parser for the request lines |
| [`build.sh`](build.sh) | 15 | `nvcc -O3 -arch=sm_120`, builds in a few seconds |
| [`tools/`](tools) | 353 | the agent's own measurement and draft-policy simulators (they expect to sit in an InferEvolver workspace) |

It is built for one model and one GPU: Qwen3.5-9B Q8_0 (24 Gated DeltaNet and 8 gated attention layers) on an RTX
5080 (`sm_120`). It decodes one stream, greedily, with at most 2,048 tokens per request. It has no server: the
framework talks to it over [Engine ABI v0](../../../docs/design.md#engine-abi-v0).

```sh
./build.sh                                              # needs nvcc (CUDA 12.8+) for sm_120
echo '{"op": "generate", "tokens": [...], "n": 64}' | bin/evo-engine Qwen3.5-9B-Q8_0.gguf
```

## How it decodes

- **Weights**: Q8_0 tensors are repacked at load into aligned `int8 q[rows][K]` + `half d[rows][K/32]`. Tensors that
  share an input are concatenated by rows: the GDN input projection (qkv, z, beta, alpha: 12,352 rows) and the
  attention q/gate, k, v (10,240 rows).
- **Matvecs**: one warp per row for steps of 1-2 tokens, two adjacent rows per warp for 3-4 tokens (sharing each
  activation load between two rows; at 1-2 tokens that halves the block count and loses). 16-byte weight loads. Activations are quantized to int8 (absmax / 127, the same
  scheme as llama.cpp's `mmvq`) and multiplied with `dp4a`. RMSNorm is fused into the matvec prologue. The producer
  kernels (gate/up with SwiGLU, GDN, attention) write their outputs already quantized for the next matvec.
- **L2 tail prefetch**: the last 64 blocks of each matvec prefetch the first 2 MB of the next matvec's weights.
- **Gated DeltaNet**: one fused kernel per layer (conv1d, L2 norm, delta rule, gated norm). Each value head is split
  over a 4-block thread-block cluster, with the norm reduced through distributed shared memory.
- **Attention**: split-K over 32 position chunks, then a fixed-order combine (deterministic).
- **CUDA graphs**: one graph per step width T = 1..4.
- **Self-speculation**: each step tries draft sources in order until one gives a draft:
  1. n-gram lookups in the prompt and the output (the last 3, 2, then 1 tokens; up to 3 drafted tokens);
  2. a lookahead pool: whenever a draft token is rejected, the model's actual next token after it is remembered, and
     the pair is drafted (plus one chained token) the next time that token appears;
  3. the rejected column's own prediction from the previous step, reused as a draft;
  4. skip-gram matches that ignore the last token (the two tokens before it, then the one before it), and finally
     the most frequent generated token.

  A T-token verification step keeps the per-column arithmetic of a single-token step, so the output
  is bit-identical to plain greedy decoding (G3 self-consistency 1.0). GDN state rollback: a step with drafts keeps
  the state from before its tokens, and the next step replays the accepted ones.

Step cost (`EVO_STEPBENCH=1`, position 300): 9.87 ms for one token, 10.07 / 10.37 / 10.53 ms to verify 2 / 3 / 4.
The weights-only floor is 9.20 ms. Because a second token costs only about 2% more, a draft pays as soon as it is
accepted a few percent of the time; on the hidden prompts the engine averages 1.29 tokens per step.

## Switches

Debugging and A/B switches the agent left in (environment variables):

| Switch | Effect |
|---|---|
| `EVO_NOSPEC=1` | plain greedy decoding, no drafts |
| `EVO_SPECTEST=1` | losslessness test: teacher-forced argmax through T-token steps vs single steps |
| `EVO_STEPBENCH=1` | cost of a T-token step for T = 1..4 (add `EVO_PROF=1` for a per-kernel profile) |
| `EVO_PROF=1` | per-kernel event profile of one step at position 300 |
| `EVO_BENCH=1` | matvec microbenchmark: overhead over bytes / bandwidth |
| `EVO_DEPTH=a,b,c` | draft depth behind 1-, 2- and 3-gram matches (default 3,3,3) |
| `EVO_NOPOOL`, `EVO_NOPOOLEXT`, `EVO_POOLALL`, `EVO_NOJAC`, `EVO_NOFB` | turn off the lookahead pool, its chained token, pool-first order, the reused prediction, the skip-gram fallback |
| `EVO_FBSTAT=1` | acceptance per draft source, on stderr |
| `EVO_FP32ACT=1` | the round 1 fp32-activation path |
| `EVO_NOGRAPH=1` | launch kernels directly instead of through CUDA graphs |
| `EVO_NPF`, `EVO_PFKB` | number of prefetching blocks and kilobytes per block |
| `EVO_GCAP=n`, `EVO_GCAP2=n` | grid caps for the one-row and two-row matvecs |
| `EVO_2RT=n` | smallest step width that uses two rows per warp (default 3) |
| `EVO_OLDGDN`, `EVO_FUSEDNORM`, `EVO_NO2R`, `EVO_NOQ8FF`, `EVO_NOQ8O`, `EVO_Q8RES` | earlier kernel variants, kept for A/B |

The agent's reasoning behind each change is in [`../docs/journal.md`](../docs/journal.md) and
[`../docs/round.json`](../docs/round.json). The full history (106 commits up to `champ-r4`, plus the branch of
round 5, which was not promoted; tags `champ-r1` to `champ-r4`) is in the bundle:

```sh
git clone ../workspace.bundle inferevolver-workspace && cd inferevolver-workspace && git log --oneline --graph
```
