"""Send many questions to the load balancer to push CPU up and trigger Auto Scaling.

Run in AWS CloudShell:
    python3 load_test.py http://<ApiUrl-from-stack-outputs> 10
(second number = minutes to run). Uses only the Python standard library.
threshold=0.0 makes every request a cache hit, so the load is pure embedding
work on the CPU (what Auto Scaling watches) and costs nothing in LLM calls.
"""
import json, random, sys, threading, time, urllib.request

URL = sys.argv[1].rstrip("/") + "/ask"
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 10
THREADS = 40
WORDS = ("python java cloud cost cache learn fast best cheap travel egypt food code "
         "weight money phone laptop book study exam visa job salary").split()

stop = time.time() + MINUTES * 60
counts = {"ok": 0, "err": 0, "hit": 0}
lock = threading.Lock()


def worker():
    while time.time() < stop:
        q = "how do I " + " ".join(random.sample(WORDS, 4)) + "?"
        req = urllib.request.Request(URL, data=json.dumps({"question": q, "threshold": 0.0}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=30).read())
            with lock:
                counts["ok"] += 1
                counts["hit"] += r["cache_hit"]
        except Exception:
            with lock:
                counts["err"] += 1


threads = [threading.Thread(target=worker, daemon=True) for _ in range(THREADS)]
for t in threads:
    t.start()
while time.time() < stop:
    time.sleep(15)
    print(time.strftime("%H:%M:%S"), counts, flush=True)
