#!/usr/bin/env python3
"""Self-test engine: speaks Engine ABI v0 by proxying a private llama-server. Used only to test the framework
(gates, measurement, rounds) before any agent runs. FAKE_LLAMA_SERVER names the server binary."""
import http.client, json, os, socket, subprocess, sys, time

model = sys.argv[1]
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
srv = subprocess.Popen([os.environ["FAKE_LLAMA_SERVER"], "-m", model, "--host", "127.0.0.1", "--port", str(port),
                        "-ngl", "99", "-fa", "on", "-c", "4096", "-np", "1"],
                       stdout=subprocess.DEVNULL, stderr=sys.stderr)


def req(body, stream=False):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
    return c, c.getresponse()


while True:
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5); c.request("GET", "/health")
        if c.getresponse().status == 200:
            break
    except OSError:
        pass
    time.sleep(0.5)
out = sys.stdout
out.write(json.dumps({"ready": True, "engine": "fake (llama-server proxy)"}) + "\n"); out.flush()
greedy = {"temperature": 0, "top_k": 1, "ignore_eos": True, "return_tokens": True}
for line in sys.stdin:
    r = json.loads(line)
    if r["op"] == "exit":
        break
    if r["op"] == "generate":
        c, resp = req({"prompt": r["tokens"], "n_predict": r["n"], "stream": True, "cache_prompt": False, **greedy})
        while True:
            l = resp.readline()
            if not l:
                break
            if l.startswith(b"data:"):
                o = json.loads(l[5:])
                if o.get("tokens"):
                    out.write(json.dumps({"id": r["id"], "tok": o["tokens"]}) + "\n"); out.flush()
                if o.get("stop"):
                    break
        c.close()
        out.write(json.dumps({"id": r["id"], "done": True}) + "\n"); out.flush()
    elif r["op"] == "score":
        am = []
        for i in range(len(r["tokens"])):
            c, resp = req({"prompt": r["tokens"][:i + 1], "n_predict": 1, "cache_prompt": True, **greedy})
            am.append(json.loads(resp.read())["tokens"][0]); c.close()
        out.write(json.dumps({"id": r["id"], "argmax": am}) + "\n"); out.flush()
srv.terminate(); srv.wait()
