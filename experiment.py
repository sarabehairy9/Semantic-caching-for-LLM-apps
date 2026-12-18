"""Step 2 of the experiments: baseline vs proposed semantic cache, on EC2, data from S3.

Run on the experiment EC2 instance after prepare_data.py:
    python3.11 experiment.py --bucket $BUCKET

How the cache is simulated (same for every approach):
  * every question1 of a split is already in the cache, with its LLM answer;
  * every question2 is a new incoming user question;
  * the cache returns the closest cached question1 (cosine similarity of embeddings);
  * ground truth: all 363k QQP pairs are used to build duplicate groups (union-find over
    pairs labelled duplicate; identical normalised text = same question). A HIT is CORRECT
    if the incoming question and the matched cached question are in the same group;
    every other hit is counted as WRONG (conservative: unlabelled pairs count as wrong).
    `confirmed_error_rate` counts only wrong hits whose pair is explicitly labelled
    "not duplicate" in QQP (a lower bound).

Approaches compared on the test split:
  1. No cache            - every question goes to the LLM (baseline)
  2. Exact-match cache   - hit only if the normalised text is identical (baseline)
  3. Semantic, 0.70      - fixed default threshold used by GPTCache-style caches
  4. Semantic, tuned     - PROPOSED: threshold chosen on the validation split as the highest
                           hit rate whose error rate <= --max-error

Everything (CSV tables, PNG graphs, wrong-hit examples, run config) is uploaded to
    s3://BUCKET/results/run_<timestamp>/
"""
import argparse, io, json, os, platform, re, time, urllib.request
import boto3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--bucket", default=os.environ.get("BUCKET"))
p.add_argument("--region", default=os.environ.get("AWS_REGION_NAME", "us-east-1"))
p.add_argument("--models", default="sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-small-en-v1.5")
p.add_argument("--max-error", type=float, default=0.02, help="allowed wrong-answer rate (2%%)")
p.add_argument("--llm-model", default="amazon.nova-micro-v1:0")
p.add_argument("--llm-samples", type=int, default=20, help="real Bedrock calls used to measure LLM latency/tokens")
p.add_argument("--price-in", type=float, default=0.035, help="LLM $ per 1M input tokens")
p.add_argument("--price-out", type=float, default=0.14, help="LLM $ per 1M output tokens")
p.add_argument("--ec2-price-hour", type=float, default=0.0958, help="$ per hour of this instance (m7i-flex.large on-demand, us-east-1)")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
assert a.bucket, "pass --bucket or set BUCKET"
np.random.seed(a.seed)
s3 = boto3.client("s3", region_name=a.region)
RUN = time.strftime("run_%Y%m%d-%H%M%S")
OUT = os.path.join("results", RUN); os.makedirs(OUT, exist_ok=True)
THRESHOLDS = np.round(np.arange(0.70, 1.0001, 0.01), 2)


def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)


def read_csv(key):
    return pd.read_csv(io.BytesIO(s3.get_object(Bucket=a.bucket, Key=key)["Body"].read()))


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", str(s).lower()).strip()


def imds(path):
    try:
        tok = urllib.request.urlopen(urllib.request.Request("http://169.254.169.254/latest/api/token",
              method="PUT", headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=2).read().decode()
        return urllib.request.urlopen(urllib.request.Request(f"http://169.254.169.254/latest/meta-data/{path}",
              headers={"X-aws-ec2-metadata-token": tok}), timeout=2).read().decode()
    except Exception:
        return "unknown"


# ------------------------------------------------------------------ 1. data from S3
log(f"reading data from s3://{a.bucket}/processed/")
splits = {"val": read_csv("processed/qqp_val.csv"), "test": read_csv("processed/qqp_test.csv")}
for k, d in splits.items():
    log(f"  {k}: {len(d):,} pairs, {d.is_duplicate.mean():.1%} duplicates")

log("building duplicate groups from all QQP pairs (raw/qqp_train_raw.csv) ...")
raw = read_csv("raw/qqp_train_raw.csv").dropna()
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


r1 = [norm(q) for q in raw.question1]; r2 = [norm(q) for q in raw.question2]
for a_, b_, l_ in zip(r1, r2, raw.is_duplicate.values):
    if l_ == 1:
        ra, rb = find(a_), find(b_)
        if ra != rb:
            parent[ra] = rb
NOT_DUP = {(min(a_, b_), max(a_, b_)) for a_, b_, l_ in zip(r1, r2, raw.is_duplicate.values) if l_ == 0}
del raw, r1, r2
log(f"  {len(parent):,} distinct questions, {len(NOT_DUP):,} labelled non-duplicate pairs")


def judge(queries, cached, match):
    """Return (correct, confirmed_wrong) boolean arrays for each query and its matched cached question."""
    ok, bad = np.zeros(len(queries), bool), np.zeros(len(queries), bool)
    for i, (q, j) in enumerate(zip(queries, match)):
        if j < 0:
            continue
        a_, b_ = norm(q), norm(cached[j])
        ok[i] = (a_ == b_) or find(a_) == find(b_)
        bad[i] = (not ok[i]) and (min(a_, b_), max(a_, b_)) in NOT_DUP
    return ok, bad

# ------------------------------------------------------------------ 2. measure the real LLM
log(f"measuring the LLM with {a.llm_samples} real Bedrock calls ({a.llm_model}) ...")
lat, tin, tout, llm_measured = [], [], [], False
if a.llm_samples > 0:
    br = boto3.client("bedrock-runtime", region_name=a.region)
    for q in splits["test"].question2.head(a.llm_samples):
        try:
            t0 = time.perf_counter()
            r = br.converse(modelId=a.llm_model, messages=[{"role": "user", "content": [{"text": q}]}],
                            inferenceConfig={"maxTokens": 300})
            lat.append(time.perf_counter() - t0)
            tin.append(r["usage"]["inputTokens"]); tout.append(r["usage"]["outputTokens"])
        except Exception as e:
            log("  Bedrock call failed:", type(e).__name__, str(e)[:120]); break
    llm_measured = len(lat) == a.llm_samples
if llm_measured:
    LLM_S, IN_T, OUT_T = float(np.mean(lat)), float(np.mean(tin)), float(np.mean(tout))
else:
    LLM_S, IN_T, OUT_T = 1.5, 20.0, 250.0   # documented assumption used only if Bedrock is unavailable
    log("  !! Bedrock not available - using ASSUMED values (say this in the report)")
COST_CALL = (IN_T * a.price_in + OUT_T * a.price_out) / 1e6
log(f"  LLM latency {LLM_S:.2f}s, tokens in/out {IN_T:.0f}/{OUT_T:.0f}, cost/call ${COST_CALL:.8f}, measured={llm_measured}")
EC2_S = a.ec2_price_hour / 3600


def summarise(name, model, thr, hit, correct, label, overhead_s, confirmed=None):
    n, hits = len(hit), int(hit.sum())
    ok = int((hit & correct).sum()); wrong = hits - ok; dup = int(label.sum())
    conf = int((hit & confirmed).sum()) if confirmed is not None else 0
    calls = n - hits
    latency = overhead_s + np.where(hit, 0.0, LLM_S)
    cost = calls * COST_CALL + n * overhead_s * EC2_S
    return {"approach": name, "model": model, "threshold": thr, "queries": n,
            "hit_rate": hits / n, "error_rate": wrong / n, "confirmed_error_rate": conf / n,
            "correct_hits": ok, "wrong_hits": wrong,
            "hit_precision": ok / hits if hits else 0.0, "duplicate_recall": min(1.0, ok / dup) if dup else 0.0,
            "llm_calls": calls, "tokens_used": calls * (IN_T + OUT_T),
            "avg_latency_ms": float(latency.mean() * 1000), "p95_latency_ms": float(np.percentile(latency, 95) * 1000),
            "total_cost_usd": cost}


rows_sweep, rows_main, wrong_examples, timings = [], [], [], {}
test = splits["test"]; y_test = test.is_duplicate.values.astype(bool)

# ------------------------------------------------------------------ 3. baselines
rows_main.append(summarise("No cache (baseline)", "-", None, np.zeros(len(test), bool),
                           np.zeros(len(test), bool), y_test, 0.0))
t0 = time.perf_counter()
index = {}
for i, q in enumerate(test.question1):
    index.setdefault(norm(q), i)
match = np.array([index.get(norm(q), -1) for q in test.question2])
exact_s = (time.perf_counter() - t0) / len(test)
hit = match >= 0
correct, confirmed = judge(test.question2.tolist(), test.question1.tolist(), match)
rows_main.append(summarise("Exact-match cache (baseline)", "-", None, hit, correct, y_test, exact_s, confirmed))
log(f"exact-match: hit rate {hit.mean():.2%}")

# ------------------------------------------------------------------ 4. semantic cache per model
from sentence_transformers import SentenceTransformer
import sentence_transformers, torch

for model_name in [m.strip() for m in a.models.split(",") if m.strip()]:
    short = model_name.split("/")[-1]
    log(f"model {short}: loading")
    model = SentenceTransformer(model_name, device="cpu")
    best = {}
    for split, d in splits.items():
        t0 = time.perf_counter()
        C = model.encode(d.question1.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        Q = model.encode(d.question2.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        emb_s = (time.perf_counter() - t0) / (2 * len(d))
        t0 = time.perf_counter()
        idx = np.empty(len(d), int); sim = np.empty(len(d), np.float32)
        for s in range(0, len(d), 1000):
            S = Q[s:s + 1000] @ C.T
            idx[s:s + 1000] = S.argmax(1); sim[s:s + 1000] = S.max(1)
        search_s = (time.perf_counter() - t0) / len(d)
        timings[f"{short}/{split}"] = {"embed_ms_per_question": emb_s * 1000, "search_ms_per_query": search_s * 1000,
                                       "cache_size": len(d)}
        log(f"  {split}: embed {emb_s*1000:.1f} ms/question, search {search_s*1000:.3f} ms/query")
        y = d.is_duplicate.values.astype(bool)
        correct, confirmed = judge(d.question2.tolist(), d.question1.tolist(), idx)
        best[split] = (sim, idx, correct, y, emb_s + search_s, confirmed)
        for t in THRESHOLDS:
            r = summarise("Semantic cache", short, float(t), sim >= t, correct, y, emb_s + search_s, confirmed)
            r["split"] = split; rows_sweep.append(r)

    # choose threshold on validation, report on test
    sw = pd.DataFrame([r for r in rows_sweep if r["model"] == short and r["split"] == "val"])
    ok = sw[sw.error_rate <= a.max_error]
    chosen = float(ok.sort_values(["hit_rate", "threshold"], ascending=[False, False]).iloc[0].threshold) if len(ok) else 0.99
    log(f"  chosen threshold on validation (error <= {a.max_error:.0%}): {chosen}")
    sim, idx, correct, y, ov, confirmed = best["test"]
    rows_main.append(summarise("Semantic cache, default 0.70", short, 0.70, sim >= 0.70, correct, y, ov, confirmed))
    rows_main.append(summarise("Semantic cache, tuned (proposed)", short, chosen, sim >= chosen, correct, y, ov, confirmed))
    wrong = np.where((sim >= chosen) & ~correct)[0]
    for i in wrong[np.argsort(-sim[wrong])][:40]:
        wrong_examples.append({"model": short, "threshold": chosen, "similarity": round(float(sim[i]), 4),
                               "incoming_question": test.question2[i], "matched_cached_question": test.question1[idx[i]],
                               "labelled_duplicate_of_own_pair": bool(y[i]), "matched_own_pair": bool(idx[i] == i),
                               "confirmed_not_duplicate": bool(confirmed[i])})

# ------------------------------------------------------------------ 5. tables
main = pd.DataFrame(rows_main)
base = main.iloc[0]
main["cost_saved_pct"] = (1 - main.total_cost_usd / base.total_cost_usd) * 100
main["latency_reduction_pct"] = (1 - main.avg_latency_ms / base.avg_latency_ms) * 100
sweep = pd.DataFrame(rows_sweep)
main.to_csv(f"{OUT}/comparison_table.csv", index=False)
sweep.to_csv(f"{OUT}/threshold_sweep.csv", index=False)
pd.DataFrame(wrong_examples).to_csv(f"{OUT}/wrong_hit_examples.csv", index=False)
pretty = main[["approach", "model", "threshold", "hit_rate", "error_rate", "confirmed_error_rate", "hit_precision", "llm_calls",
               "avg_latency_ms", "total_cost_usd", "cost_saved_pct"]].copy()
for c in ("hit_rate", "error_rate", "confirmed_error_rate", "hit_precision"):
    pretty[c] = (pretty[c] * 100).round(2).astype(str) + "%"
pretty["avg_latency_ms"] = pretty.avg_latency_ms.round(1)
pretty["total_cost_usd"] = pretty.total_cost_usd.round(6)
pretty["cost_saved_pct"] = pretty.cost_saved_pct.round(2)
pretty.to_csv(f"{OUT}/comparison_table_pretty.csv", index=False)

# ------------------------------------------------------------------ 6. graphs
COL = ["#2a6fdb", "#e07b39", "#3a9d5d", "#b04fc7"]
test_sw = sweep[sweep.split == "test"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for c, (m, g) in zip(COL, test_sw.groupby("model")):
    ax[0].plot(g.threshold, g.hit_rate * 100, color=c, lw=2, label=f"{m} hit rate")
    ax[0].plot(g.threshold, g.error_rate * 100, color=c, lw=2, ls="--", label=f"{m} error rate")
    ax[1].plot(g.error_rate * 100, g.hit_rate * 100, color=c, lw=2, marker="o", ms=3, label=m)
ax[0].axhline(a.max_error * 100, color="grey", lw=1, ls=":"); ax[0].set_xlabel("similarity threshold")
ax[0].set_ylabel("% of queries"); ax[0].set_title("Hit rate and error rate vs threshold (test)"); ax[0].legend(fontsize=8)
ax[1].axvline(a.max_error * 100, color="grey", lw=1, ls=":"); ax[1].set_xlabel("error rate (% wrong answers)")
ax[1].set_ylabel("hit rate (%)"); ax[1].set_title("Trade-off: hits vs wrong answers"); ax[1].legend(fontsize=8)
for x in ax: x.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_threshold_tradeoff.png", dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for c, (m, g) in zip(COL, test_sw.groupby("model")):
    ax.plot(g.threshold, (1 - g.total_cost_usd / base.total_cost_usd) * 100, color=c, lw=2, label=m)
ax.set_xlabel("similarity threshold"); ax.set_ylabel("cost saved vs no cache (%)")
ax.set_title("LLM cost saved vs threshold (test)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_cost_saved.png", dpi=160); plt.close()

labels = [f"{r.approach}\n{r.model}" if r.model != "-" else r.approach for r in main.itertuples()]
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for x, col, title in zip(ax, ["avg_latency_ms", "cost_saved_pct", "error_rate"],
                         ["Average latency (ms)", "Cost saved vs no cache (%)", "Wrong answers (% of queries)"]):
    v = main[col] * (100 if col == "error_rate" else 1)
    x.barh(range(len(main)), v, color=["#888", "#888"] + COL * 4)
    x.set_yticks(range(len(main))); x.set_yticklabels(labels if x is ax[0] else [""] * len(main), fontsize=7.5)
    x.set_title(title); x.invert_yaxis(); x.grid(axis="x", alpha=.3)
    for i, val in enumerate(v): x.text(val, i, f" {val:.1f}", va="center", fontsize=7.5)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_baseline_vs_proposed.png", dpi=160); plt.close()

# ------------------------------------------------------------------ 7. config + upload
cfg = {"run": RUN, "bucket": a.bucket, "region": a.region, "instance_type": imds("instance-type"),
       "instance_id": imds("instance-id"), "seed": a.seed, "models": a.models, "max_error": a.max_error,
       "llm_model": a.llm_model, "llm_measured": llm_measured, "llm_latency_s": LLM_S,
       "llm_tokens_in": IN_T, "llm_tokens_out": OUT_T, "cost_per_llm_call_usd": COST_CALL,
       "price_in_per_1M": a.price_in, "price_out_per_1M": a.price_out, "ec2_price_hour": a.ec2_price_hour,
       "timings": timings, "python": platform.python_version(), "numpy": np.__version__,
       "pandas": pd.__version__, "torch": torch.__version__,
       "sentence_transformers": sentence_transformers.__version__}
json.dump(cfg, open(f"{OUT}/run_config.json", "w"), indent=2)
for f in sorted(os.listdir(OUT)):
    s3.upload_file(os.path.join(OUT, f), a.bucket, f"results/{RUN}/{f}")
log(f"uploaded {len(os.listdir(OUT))} files to s3://{a.bucket}/results/{RUN}/")
print("\n" + pretty.to_string(index=False))
