# Cost-Aware Semantic Caching for LLM Question Answering on AWS

CS489 Cloud Computing, Phase 2, MSA University (Supervisor: Dr. Rabab Nabawy)
Team: Sara Khaled (248105), Dina Ahmed (244445), Maryam Samy (244785)

A web API that answers a question **from memory** when a similar question was already answered, and calls an LLM (Amazon Bedrock) only on a **miss**. We compare **no cache**, an **exact-match cache** and a **semantic cache whose similarity threshold is tuned on validation data**, on the Quora Question Pairs dataset.

![Architecture](docs/architecture.png)

Everything runs in AWS `us-east-1` and is created by one CloudFormation template (`semantic-cache-stack.yaml`): VPC with 2 public and 2 private subnets in 2 Availability Zones, Internet and NAT gateways, Application Load Balancer, Auto Scaling group (2 to 4 EC2 instances), an S3 bucket, an IAM role (no keys in code), and a CloudWatch dashboard, log group and 2 alarms.

## Results (test split, 15,000 questions, seed 42)

| Approach | Hit rate | Wrong answers | Avg latency | Cost (15k queries) |
|---|---|---|---|---|
| No cache | 0% | 0% | 1331.7 ms | $0.613 |
| Exact-match cache | 3.5% | 0% | 1284.6 ms | $0.592 |
| Semantic, default threshold 0.70 (MiniLM) | 65.8% | 30.7% | 459.7 ms | $0.211 |
| **Proposed**: tuned threshold 0.94 (MiniLM) | 16.6% | 2.3% | 1115.4 ms | $0.513 |
| Semantic, default threshold 0.70 (BGE) | 90.2% | 54.6% | 138.5 ms | $0.063 |
| **Proposed**: tuned threshold 0.95 (BGE) | 18.5% | 2.5% | 1094.0 ms | $0.503 |

A default threshold saves a lot but returns many wrong answers. Choosing the threshold on validation data under a 2% error budget keeps wrong answers near 2.3% to 2.5% while still saving about 16% to 18% of cost and latency. Full tables and graphs are in `results/`.

## Repository contents

| File | What it is |
|---|---|
| `semantic-cache-stack.yaml` | CloudFormation template that builds the whole architecture (also contains the app source) |
| `app.py` | The FastAPI semantic-cache service (a copy of the code embedded in the template) |
| `prepare_data.py` | Downloads QQP, cleans it, splits it and uploads it to S3 |
| `experiment.py` | Runs the baselines and the semantic cache, threshold sweep, writes tables and graphs to S3 |
| `load_test.py` | Sends many concurrent requests to trigger Auto Scaling |
| `results/` | Result tables, graphs and run configuration from the run `run_20261218-180351` |
| `docs/architecture.png` | Architecture diagram |
| `screenshots/` | AWS console evidence |

## How to run everything

**Prerequisites:** an AWS account with Amazon Bedrock model access enabled for `Amazon Nova Micro` in `us-east-1`, and an IAM user with rights to create the stack.

1. **Deploy.** AWS Console, CloudFormation, Create stack, upload `semantic-cache-stack.yaml`, name it `semcache`, keep the defaults. Wait for `CREATE_COMPLETE`, then about 10 more minutes while the instances install the app. The Outputs tab shows `ApiUrl`, `BucketName` and `DashboardUrl`. No SSH key is needed.
2. **Connect to the experiment instance.** EC2, select the instance named `semcache-experiment`, Connect, **Session Manager**.
3. **Prepare the data (reads QQP, writes to S3).**
   ```bash
   # upload prepare_data.py and experiment.py to the instance (or git clone this repo there)
   python3.11 prepare_data.py --bucket $BUCKET
   ```
   This writes `raw/`, `processed/qqp_val.csv`, `processed/qqp_test.csv` and `processed/dataset_stats.json` to the S3 bucket.
4. **Run the experiments (reads data from S3).**
   ```bash
   python3.11 experiment.py --bucket $BUCKET
   ```
   Results (CSV tables, PNG graphs, `run_config.json`) are uploaded to `s3://$BUCKET/results/run_<timestamp>/`. Defaults: seed 42, models `all-MiniLM-L6-v2` and `bge-small-en-v1.5`, error budget 2%, LLM `amazon.nova-micro-v1:0`.
5. **Try the app (demo).** Open `<ApiUrl>/docs`, use `POST /ask`:
   - "How do I learn Python?" gives a **miss** (the LLM answers, slower).
   - "What's the best way to learn Python?" gives a **hit** (from memory, much faster).
   - The threshold can be changed per request with the `threshold` field.
6. **Show Auto Scaling.** In AWS CloudShell:
   ```bash
   python3 load_test.py http://<ApiUrl-host> 10
   ```
   (10 = minutes). CPU rises, and the Auto Scaling group grows from 2 to up to 4 instances (EC2, Auto Scaling groups, Activity tab).
7. **Monitor.** CloudWatch, Dashboards, `semcache-dashboard` (hits and misses, latency, CPU, instance count), Log groups `/semcache/app`, and the 2 alarms (`semcache-high-cpu`, `semcache-unhealthy-hosts`).
8. **Clean up (important, the stack costs about $3 to $4 per day).** Empty the S3 bucket first (versioned bucket: delete all versions), then CloudFormation, select `semcache`, Delete.

## Security notes

- No credentials or key files are in this repository (`*.pem` is git-ignored). Instances use an IAM role.
- Instances are in private subnets, no SSH port is open, port 8000 accepts traffic only from the load balancer security group, and the S3 bucket blocks public access.

## Reproducibility

Python 3.11, sentence-transformers 6.3.0, torch 2.16.0 (CPU), numpy 2.4.6, pandas 3.1.2, instance `m7i-flex.large` for experiments, random seed 42. The exact configuration of the reported run is in `results/run_config.json`.
