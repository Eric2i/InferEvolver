"""Shared helpers: spec loading, paths, logging, memory-capped processes."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent          # the framework repository
IN_SANDBOX = os.environ.get("EVO_IN_SANDBOX") == "1"     # set for the agent's own `evo check` runs


def expand(p):
    return Path(os.path.expanduser(str(p))).resolve()


class Spec:
    """evo.yaml plus the paths derived from it."""

    def __init__(self, path):
        self.path = expand(path)
        self.d = yaml.safe_load(self.path.read_text())
        self.name = self.d["name"]
        m = self.d["model"]
        self.model_file = expand(m["dir"]) / m["file"]
        self.cuda_home = expand(self.d["gpu"]["cuda_home"])
        self.host_cxx = self.d["gpu"].get("host_compiler", "g++")
        self.llama_server = expand(self.d["baseline"]["llama_server"])
        self.workspace = expand(self.d.get("workspace", ROOT / "workspaces" / self.name))
        self.state = expand(self.d.get("state", ROOT / "state" / self.name))
        self.mem_max = self.d.get("limits", {}).get("memory_max", "26G")
        o, f = self.d["objective"], self.d["fidelity"]
        self.gen_tokens, self.reps = int(o.get("gen_tokens", 256)), int(o.get("reps", 3))
        self.top1_min, self.selfcons_min = float(f["top1_min"]), float(f["self_consistency_min"])
        self.ref_tokens = int(f.get("ref_tokens", 128))

    def __getitem__(self, k):
        return self.d[k]


def read_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(p)


_log_file = None


def set_log(path):
    global _log_file
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _log_file = open(path, "a", buffering=1)


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    if _log_file:
        _log_file.write(line + "\n")


def capped(cmd, mem_max):
    """Prefix a command so it runs in its own memory-capped systemd scope (the kernel kills only that scope on
    overrun). Inside the agent sandbox the whole session is already capped, so the command runs as is."""
    if IN_SANDBOX or not shutil.which("systemd-run"):
        return list(cmd)
    return ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={mem_max}", "-p", "MemorySwapMax=0", *cmd]


def gpu_apps():
    """Compute processes currently on the GPU, as (pid, name, MiB)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    apps = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            apps.append((int(parts[0]), parts[1], int(parts[2])))
    return apps


def require_free_gpu(wait_s=0):
    """Measurements are only valid with no other process on the GPU."""
    t0 = time.time()
    while True:
        apps = gpu_apps()
        if not apps:
            return
        if time.time() - t0 >= wait_s:
            raise RuntimeError(f"GPU is busy: {apps}. Measurements need the GPU to themselves.")
        time.sleep(5)


def die(msg):
    print("evo: " + msg, file=sys.stderr)
    sys.exit(1)
