"""Hardware probe and the decode roofline (bytes read per token / measured bandwidth)."""
import json, os, subprocess
from collections import defaultdict

from . import gguf
from .util import ROOT, capped, log


def probe(spec, out_dir):
    nvcc = spec.cuda_home / "bin" / "nvcc"
    exe = out_dir / "probe"
    subprocess.run([str(nvcc), "-O3", "-arch=native", "-ccbin", spec.host_cxx, "-o", str(exe),
                    str(ROOT / "hw" / "probe.cu")], check=True)
    env = dict(os.environ, LD_LIBRARY_PATH=str(spec.cuda_home / "lib"))
    r = subprocess.run(capped([str(exe)], spec.mem_max), capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"probe failed: {r.stdout} {r.stderr}")
    hw = json.loads(r.stdout.strip().splitlines()[-1])
    smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,clocks.max.memory,clocks.max.sm,power.limit",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    hw["nvidia_smi"] = smi
    log(f"hw: {hw['name']} cc {hw['cc']}, {hw['sm_count']} SMs, read {hw['read_gbps']} GB/s, "
        f"launch {hw['launch_us']} us, graph node {hw['graph_node_us']} us")
    return hw


def category(name):
    if name == "token_embd.weight":
        return "embedding (1 row/token)"
    if name.startswith("output"):
        return "output head"
    part = name.split(".", 2)[-1]
    if part.startswith("ffn_"):
        return "ffn"
    if part.startswith("ssm_") or part in ("attn_qkv.weight", "attn_gate.weight"):
        return "linear attention (GDN)"
    if part.startswith("attn_") or part.startswith("post_attention"):
        return "attention"
    return "other"


def roofline(model_file, hw):
    meta, tensors = gguf.read(model_file)
    by_cat, by_type = defaultdict(int), defaultdict(int)
    for t in tensors:
        n = t.nbytes
        if t.name == "token_embd.weight":
            n = t.nbytes // t.shape[1]  # one row per token
        by_cat[category(t.name)] += n
        by_type[t.type] += n
    total = sum(by_cat.values())
    gbps = hw["read_gbps"]
    arch = meta.get("general.architecture")
    keys = {k: v for k, v in meta.items() if k.startswith(arch + ".") and not isinstance(v, str) or k in (
        "general.architecture", "general.name", "general.file_type")}
    r = {
        "weight_bytes_per_token": total,
        "by_category": dict(by_cat), "by_type": dict(by_type),
        "read_gbps": gbps,
        "ceiling_tok_s": round(gbps * 1e9 / total, 1),
        "note": "weights only; recurrent/KV state traffic and launch overhead come on top",
        "model_meta": keys, "n_tensors": len(tensors),
        "vocab": next(t.shape[1] for t in tensors if t.name in ("output.weight", "token_embd.weight")),
    }
    log(f"roofline: {total / 1e9:.2f} GB of weights per token at {gbps} GB/s -> ceiling {r['ceiling_tok_s']} tok/s")
    return r
