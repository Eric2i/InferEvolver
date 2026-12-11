# Round 1 of 5

Time budget: 180 minutes of wall-clock time from the start of this session; the session is stopped at the limit. Keep 10 minutes for the end-of-round steps in AGENT.md.

## Situation

- Model: `~/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf` (9.53 GB).
- GPU: NVIDIA GeForce RTX 5080 (compute capability 12.0, 84 SMs, L2 64 MB): measured read bandwidth 916.7 GB/s, kernel launch 1.29 us, CUDA graph node 0.41 us.
- Roofline: 8.44 GB of weights per decode token -> ceiling **108.7 tok/s** (weights only).
  - By category: output head 1.08 GB, embedding (1 row/token) 0.00 GB, linear attention (GDN) 1.72 GB, attention 0.50 GB, ffn 5.13 GB
  - By type: Q8_0 8.43 GB, F32 0.00 GB
- llama.cpp baseline, best config `plain`: **93.97 tok/s** on the hidden eval set, 93.95 tok/s on dev. All configs: plain 93.97, ngram 92.26.
- Toolchain: CUDA at `~/envs/cuda-13.0-build/nvidia/cu13` (nvcc in PATH), host compiler `g++-15`. llama.cpp source for reference: `~/opt/llama.cpp`.
- Champion: none yet. `engine/` is empty. This round's job is a correct v0 engine that passes G0-G3 (`evo check`). Correctness first; speed comes in later rounds.

## History (framework evaluations)

No rounds yet.

## This round

Rounds left after this one: 4. Follow the planning protocol in AGENT.md: rank hypotheses in docs/roadmap.md, register each one in docs/round.json and commit BEFORE implementing it, commit and run `evo check` after each one, and end with a journal entry and a commit.
