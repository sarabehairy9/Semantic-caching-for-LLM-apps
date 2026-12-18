"""Semantic cache API: embed question -> nearest cached question -> hit or call LLM."""
import json, logging, os, threading, time, urllib.request
import boto3, numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

BUCKET = os.environ["BUCKET"]
REGION = os.environ["AWS_REGION_NAME"]
THRESHOLD = float(os.environ.get("THRESHOLD", "0.85"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.environ.get("LLM_MODEL", "amazon.nova-micro-v1:0")

logging.basicConfig(filename="/var/log/semcache/app.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
s3 = boto3.client("s3", region_name=REGION)
cw = boto3.client("cloudwatch", region_name=REGION)
bedrock = boto3.client("bedrock-runtime", region_name=REGION)

def instance_id():
    try:
        tok = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=2).read().decode()
        return urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/instance-id",
            headers={"X-aws-ec2-metadata-token": tok}), timeout=2).read().decode()
    except Exception:
        return "unknown"

INSTANCE = instance_id()
model = SentenceTransformer(EMBED_MODEL, device="cpu")
DIM = model.get_sentence_embedding_dimension()
lock = threading.Lock()
questions, answers = [], []
embs = np.zeros((0, DIM), dtype=np.float32)
stats = {"requests": 0, "hits": 0, "misses": 0, "llm_tokens": 0}

def load_seed():
    """Warm the cache from s3://BUCKET/processed/cache_seed.jsonl if it exists."""
    global embs
    try:
        body = s3.get_object(Bucket=BUCKET, Key="processed/cache_seed.jsonl")["Body"].read().decode()
    except Exception as e:
        logging.info("no seed cache loaded: %s", type(e).__name__)
        return
    rows = [json.loads(l) for l in body.splitlines() if l.strip()]
    if rows:
        questions.extend(r["question"] for r in rows)
        answers.extend(r["answer"] for r in rows)
        embs = model.encode(questions, normalize_embeddings=True, batch_size=64).astype(np.float32)
    logging.info("seed cache loaded: %d entries", len(rows))

def call_llm(q):
    try:
        r = bedrock.converse(modelId=LLM_MODEL,
                             messages=[{"role": "user", "content": [{"text": q}]}],
                             inferenceConfig={"maxTokens": 300})
        return r["output"]["message"]["content"][0]["text"], r["usage"]["totalTokens"]
    except Exception as e:
        logging.warning("LLM call failed: %s", e)
        return f"[LLM unavailable: {type(e).__name__}]", 0

def push_metrics(hit, latency_ms):
    try:
        cw.put_metric_data(Namespace="SemanticCache", MetricData=[
            {"MetricName": "CacheHit" if hit else "CacheMiss", "Value": 1, "Unit": "Count"},
            {"MetricName": "LatencyMs", "Value": latency_ms, "Unit": "Milliseconds",
             "Dimensions": [{"Name": "Result", "Value": "hit" if hit else "miss"}]}])
    except Exception as e:
        logging.warning("metric push failed: %s", e)

load_seed()
app = FastAPI(title="Semantic Cache")

class Ask(BaseModel):
    question: str
    threshold: float | None = None

@app.get("/health")
def health():
    return {"status": "ok", "instance": INSTANCE}

@app.post("/ask")
def ask(req: Ask):
    global embs
    t0 = time.perf_counter()
    thr = THRESHOLD if req.threshold is None else req.threshold
    e = model.encode([req.question], normalize_embeddings=True)[0].astype(np.float32)
    with lock:
        best, idx = (-1.0, -1)
        if len(questions):
            sims = embs @ e
            idx = int(np.argmax(sims)); best = float(sims[idx])
        hit = best >= thr
        if hit:
            answer, matched = answers[idx], questions[idx]
    stats["requests"] += 1
    if hit:
        stats["hits"] += 1
        tokens = 0
    else:
        stats["misses"] += 1
        answer, tokens = call_llm(req.question)
        matched = None
        stats["llm_tokens"] += tokens
        with lock:
            questions.append(req.question); answers.append(answer)
            embs = np.vstack([embs, e[None, :]])
    ms = (time.perf_counter() - t0) * 1000
    threading.Thread(target=push_metrics, args=(hit, ms), daemon=True).start()
    logging.info(json.dumps({"q": req.question, "hit": hit, "similarity": round(best, 4),
                             "threshold": thr, "latency_ms": round(ms, 1), "llm_tokens": tokens}))
    return {"answer": answer, "cache_hit": hit, "similarity": round(best, 4),
            "matched_question": matched, "threshold": thr,
            "latency_ms": round(ms, 1), "instance": INSTANCE}

@app.get("/stats")
def get_stats():
    return {**stats, "cache_size": len(questions), "instance": INSTANCE}

@app.post("/snapshot")
def snapshot():
    key = f"results/cache_snapshots/{INSTANCE}-{int(time.time())}.jsonl"
    with lock:
        body = "\n".join(json.dumps({"question": q, "answer": a}) for q, a in zip(questions, answers))
    s3.put_object(Bucket=BUCKET, Key=key, Body=body.encode())
    return {"saved_to": f"s3://{BUCKET}/{key}", "entries": len(questions)}
