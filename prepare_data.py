"""Step 1 of the experiments: get Quora Question Pairs, clean it, upload to S3.

Run on the experiment EC2 instance (it has internet through the NAT gateway):
    python3.11 prepare_data.py --bucket $BUCKET

Writes:
    s3://BUCKET/raw/qqp_train_raw.csv          original data, untouched
    s3://BUCKET/processed/qqp_val.csv          validation part (used to CHOOSE the threshold)
    s3://BUCKET/processed/qqp_test.csv         test part (used to REPORT results)
    s3://BUCKET/processed/dataset_stats.json   numbers for Table I of the report
"""
import argparse, io, json, os, re
import boto3
import pandas as pd
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--bucket", default=os.environ.get("BUCKET"))
p.add_argument("--region", default=os.environ.get("AWS_REGION_NAME", "us-east-1"))
p.add_argument("--sample", type=int, default=20000, help="number of question pairs to keep")
p.add_argument("--val-fraction", type=float, default=0.25)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
assert a.bucket, "pass --bucket or set BUCKET"
s3 = boto3.client("s3", region_name=a.region)


def put_csv(df, key):
    buf = io.StringIO(); df.to_csv(buf, index=False)
    s3.put_object(Bucket=a.bucket, Key=key, Body=buf.getvalue().encode())
    print(f"  uploaded s3://{a.bucket}/{key}  ({len(df):,} rows)")


print("1) downloading Quora Question Pairs (GLUE QQP, train split) from Hugging Face ...")
raw = load_dataset("nyu-mll/glue", "qqp", split="train").to_pandas()
raw = raw.rename(columns={"label": "is_duplicate"})[["question1", "question2", "is_duplicate"]]
print(f"   {len(raw):,} pairs downloaded")
put_csv(raw, "raw/qqp_train_raw.csv")

print("2) cleaning ...")
stats = {"raw_pairs": int(len(raw))}
df = raw.dropna().copy()
stats["after_drop_missing"] = int(len(df))
for c in ("question1", "question2"):
    df[c] = df[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
df = df[(df.question1.str.len() >= 5) & (df.question2.str.len() >= 5)]
stats["after_drop_too_short"] = int(len(df))
df = df.drop_duplicates(subset=["question1", "question2"])
stats["after_drop_duplicate_rows"] = int(len(df))

print(f"3) random sample of {a.sample:,} pairs (seed {a.seed}) and val/test split ...")
df = df.sample(n=min(a.sample, len(df)), random_state=a.seed).reset_index(drop=True)
n_val = int(len(df) * a.val_fraction)
val, test = df.iloc[:n_val].reset_index(drop=True), df.iloc[n_val:].reset_index(drop=True)
put_csv(val, "processed/qqp_val.csv")
put_csv(test, "processed/qqp_test.csv")

stats.update({
    "sample_pairs": int(len(df)), "val_pairs": int(len(val)), "test_pairs": int(len(test)),
    "duplicate_share": round(float(df.is_duplicate.mean()), 4),
    "avg_question_words": round(float(pd.concat([df.question1, df.question2]).str.split().str.len().mean()), 2),
    "seed": a.seed, "source": "https://huggingface.co/datasets/nyu-mll/glue (qqp)",
})
s3.put_object(Bucket=a.bucket, Key="processed/dataset_stats.json", Body=json.dumps(stats, indent=2).encode())
print("4) done:", json.dumps(stats, indent=2))
