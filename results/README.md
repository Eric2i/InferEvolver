# Results

| Run | Engine | Speedup over llama.cpp | How it was measured |
| --- | --- | --- | --- |
| [Qwen4-35B-A3B, RTX 5080](qwen4-35b-a3b-rtx5080) | [evo-engine, v0 to v10](https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080) | 2.34× geometric mean over 6 domains (2.02–2.65×), 413 vs 177 tok/s | median of 3 runs per prompt, streamed through the same client; MBPP+ and MATH-500 quality |
| [Qwen3.5-9B, RTX 5080](qwen3.5-9b-rtx5080-opus) | [one CUDA file](qwen3.5-9b-rtx5080-opus/engine) | 1.33× [1.23, 1.47], 125.25 vs 93.98 tok/s | paired A B B A A B on 12 hidden prompts, 95% bootstrap interval |
