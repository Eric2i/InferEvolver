"""Engine ABI v0 client, and a llama.cpp server adapter with the same interface.

Both expose start() / generate(tokens, n) / score(tokens) / stop(), and both are timed the same way: the client
stamps every chunk of tokens as it arrives, and decode tok/s = tokens after the first chunk / (last - first chunk).
"""
import http.client, json, queue, subprocess, threading, time
from dataclasses import dataclass, field

from .util import capped


class EngineError(RuntimeError):
    pass


@dataclass
class Gen:
    tokens: list
    chunks: list = field(default_factory=list)  # [(arrival time, n tokens)]
    t_request: float = 0.0

    @property
    def ttft(self):
        return self.chunks[0][0] - self.t_request if self.chunks else None

    def span(self, upto=None):
        """Decode statistics over the chunks whose tokens all lie within the first `upto` tokens (all if None).
        A chunk is one decode step: tok/s = tokens after the first chunk / (last - first chunk), tokens per step
        and ms per step over the same chunks."""
        kept, seen = [], 0
        for t, k in self.chunks:
            if upto is not None and seen + k > upto:
                break
            kept.append((t, k))
            seen += k
        if len(kept) < 2 or kept[-1][0] <= kept[0][0]:
            return None
        n_after, steps, dt = sum(k for _, k in kept[1:]), len(kept) - 1, kept[-1][0] - kept[0][0]
        return {"tok_s": n_after / dt, "tok_per_step": n_after / steps, "step_ms": 1000 * dt / steps}

    @property
    def decode_tok_s(self):
        s = self.span()
        return s["tok_s"] if s else None


class EngineProc:
    """An engine binary speaking JSON lines on stdin/stdout (see templates/AGENT.md, "Engine ABI v0")."""

    def __init__(self, cmd, cwd, log_path, mem_max, ready_timeout=600, env=None):
        self.cmd, self.cwd, self.log_path, self.mem_max = cmd, cwd, log_path, mem_max
        self.ready_timeout, self.env = ready_timeout, env
        self.p, self.q, self.rid, self.info, self.junk = None, queue.Queue(), 0, {}, 0

    def start(self):
        self.err = open(self.log_path, "ab")
        self.p = subprocess.Popen(capped(self.cmd, self.mem_max), cwd=self.cwd, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.err, env=self.env, bufsize=0)
        threading.Thread(target=self._reader, daemon=True).start()
        t0 = time.time()
        while True:
            _, obj = self._recv(self.ready_timeout - (time.time() - t0))
            if obj.get("ready"):
                self.info = obj
                self.load_s = time.time() - t0
                return self

    def _reader(self):
        for raw in iter(self.p.stdout.readline, b""):
            self.q.put((time.perf_counter(), raw))
        self.q.put((time.perf_counter(), None))

    def _recv(self, timeout):
        deadline = time.time() + max(0.1, timeout)
        while True:
            try:
                t, raw = self.q.get(timeout=max(0.05, deadline - time.time()))
            except queue.Empty:
                raise EngineError(f"engine timed out after {timeout:.0f} s")
            if raw is None:
                raise EngineError(f"engine exited (code {self.p.poll()}); see {self.log_path}")
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("{"):
                self.junk += 1  # stray stdout text: tolerated, but counted
                if time.time() > deadline:
                    raise EngineError("engine timed out")
                continue
            try:
                return t, json.loads(line)
            except json.JSONDecodeError:
                raise EngineError(f"engine wrote invalid JSON: {line[:200]}")

    def _send(self, obj):
        try:
            self.p.stdin.write((json.dumps(obj) + "\n").encode())
            self.p.stdin.flush()
        except (BrokenPipeError, OSError):
            raise EngineError(f"engine is not reading stdin (exited with {self.p.poll()})")

    def generate(self, tokens, n, timeout=None):
        self.rid += 1
        g = Gen(tokens=[], t_request=time.perf_counter())
        self._send({"op": "generate", "id": self.rid, "tokens": list(tokens), "n": n})
        deadline = time.time() + (timeout or 60 + n)
        while True:
            t, obj = self._recv(deadline - time.time())
            if obj.get("id") != self.rid:
                raise EngineError(f"response for request {obj.get('id')}, expected {self.rid}")
            if "error" in obj:
                raise EngineError(f"engine error: {obj['error']}")
            if "tok" in obj:
                toks = obj["tok"] if isinstance(obj["tok"], list) else [obj["tok"]]
                g.tokens += toks
                g.chunks.append((t, len(toks)))
            if obj.get("done"):
                return g

    def score(self, tokens, timeout=None):
        self.rid += 1
        self._send({"op": "score", "id": self.rid, "tokens": list(tokens)})
        _, obj = self._recv(timeout or 120 + len(tokens))
        if obj.get("id") != self.rid or "argmax" not in obj:
            raise EngineError(f"bad score response: {str(obj)[:200]}")
        return obj["argmax"]

    def stop(self):
        if self.p and self.p.poll() is None:
            try:
                self._send({"op": "exit"})
                self.p.wait(timeout=20)
            except Exception:
                self.p.kill()
                self.p.wait()
        if getattr(self, "err", None):
            self.err.close()


class LlamaServer:
    """llama.cpp's llama-server behind the same interface (baseline speed, reference outputs, tokenizer)."""

    def __init__(self, server, model, args, log_path, mem_max, port=8097):
        self.cmd = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), *args]
        self.port, self.log_path, self.mem_max, self.p = port, log_path, mem_max, None

    def start(self, timeout=600):
        self.err = open(self.log_path, "ab")
        self.p = subprocess.Popen(capped(self.cmd, self.mem_max), stdout=self.err, stderr=self.err)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.p.poll() is not None:
                raise EngineError(f"llama-server exited ({self.p.returncode}); see {self.log_path}")
            try:
                if self._req("GET", "/health")[0] == 200:
                    self.load_s = time.time() - t0
                    return self
            except OSError:
                pass
            time.sleep(1)
        raise EngineError("llama-server did not become healthy")

    def _req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, (json.loads(data) if data else None)

    def post(self, path, body):
        st, obj = self._req("POST", path, body)
        if st != 200:
            raise EngineError(f"{path}: HTTP {st}: {str(obj)[:300]}")
        return obj

    def tokenize(self, text):
        return self.post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    def generate(self, tokens, n, timeout=None):
        body = {"prompt": list(tokens), "n_predict": n, "ignore_eos": True, "temperature": 0, "top_k": 1,
                "cache_prompt": False, "stream": True, "return_tokens": True}
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout or 600)
        g = Gen(tokens=[], t_request=time.perf_counter())
        c.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise EngineError(f"/completion: HTTP {r.status}: {r.read()[:300]}")
        while True:
            line = r.readline()
            t = time.perf_counter()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            obj = json.loads(line[5:])
            toks = obj.get("tokens") or []
            if toks:
                g.tokens += toks
                g.chunks.append((t, len(toks)))
            if obj.get("stop"):
                break
        c.close()
        # llama-server's stream can omit the id of a token whose text it held back (incomplete UTF-8); with
        # ignore_eos exactly n tokens were generated, so count n for timing (the ids are not used here)
        if g.chunks and len(g.tokens) < n:
            t, k = g.chunks[-1]
            g.chunks[-1] = (t, k + n - len(g.tokens))
        return g

    def complete(self, tokens, n):
        """Non-streamed greedy continuation: the reliable way to get every generated token id."""
        return self.post("/completion", {"prompt": list(tokens), "n_predict": n, "ignore_eos": True, "temperature": 0,
                                         "top_k": 1, "cache_prompt": False, "return_tokens": True})["tokens"]

    def answer(self, tokens, n):
        """The natural greedy answer: stops at end of sequence (at most n tokens; the EOS token is dropped)."""
        o = self.post("/completion", {"prompt": list(tokens), "n_predict": n, "temperature": 0, "top_k": 1,
                                      "cache_prompt": False, "return_tokens": True})
        toks = o["tokens"]
        return toks[:-1] if o.get("stop_type") == "eos" and toks else toks

    def stop(self):
        if self.p and self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        if getattr(self, "err", None):
            self.err.close()
