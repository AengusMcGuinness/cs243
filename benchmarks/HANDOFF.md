# kvcached vs Mooncake: collaborator handoff (2026-11-03)

## What is complete

- Reanalyzed the pinned submodules and both local weight snapshots. See
  [`../HYBRID_KV_CACHE_DESIGN.md`](../HYBRID_KV_CACHE_DESIGN.md) for the feature
  comparison, multi-model correction, proposed architecture, and measured
  results; [`README.md`](README.md) defines the benchmark protocol.
- Benchmarked baseline vLLM, kvcached, and Mooncake on one AWS `g6.2xlarge`
  NVIDIA L4 Spot host using both snapshots. Raw L4 output is in
  [`results/l4/`](results/l4/); older exploratory A10G output remains in
  [`results/default/`](results/default/) and should not be pooled with L4.
- The Mooncake Store smoke test succeeded. The apparent startup hang in the
  previous handoff was cold vLLM/CUDA compilation; a 600-second readiness
  window handles it. Llama default and 1 GiB pressure runs completed in all
  three modes. Qwen default runs completed in all three modes. Qwen pressure
  runs require `--max-num-seqs 64` in every mode because kvcached exposes 85
  Mamba blocks at that GPU KV limit; the original default of 256 aborts.
- All 12 L4 single-model runs (3 modes x 2 models x default/pressure) have
  `status.txt=OK`. Every pressure-run output matches baseline by SHA-256 in both
  passes, for both models. `results/l4/SUMMARY.md` is regenerated.
- The L4 host was terminated after a final rsync. No benchmark instance is
  running.
- A literature check narrowed the research claim in the design doc. Aegaeon
  already swaps active request KV through a shared CPU cache, HiCache with
  Mooncake already tiers completed prefixes, and PEEK already couples queue
  scheduling with eviction. The open hypothesis is a joint *cross-model*
  reclaim decision for completed reusable prefixes, tested against a simple
  combination of the existing mechanisms.

## Remaining experiments

1. Confirm that Mooncake's Qwen round-2 gain comes from Store hits: the saved
   log shows no non-zero external hit rate, so check the Master GET counters.
2. Run Qwen's 1,024-token `shared_long` phase for baseline and kvcached. The
   512-token shared phase cannot span Qwen3.5's 544-token hybrid cache block.
3. Run `run_multi_remote.sh` for baseline, kvcached, and Mooncake to measure
   two models on one GPU. Mooncake can serve multiple models through separate
   vLLM instances sharing its Store; kvcached's advantage is elastic physical
   GPU KV sharing. The script now includes a `warm-qwen → skewed-llama →
   return-qwen` probe with identical Qwen prompts before and after a Llama
   burst. Compare hashes, TTFT, and Store GET activity. The feature claim does
   not imply shared KV across models.
4. Test `run_one_remote.sh hybrid` and optionally `run_multi_remote.sh hybrid`.
   kvcached's docs mark Mooncake connectors as untested; this is a compatibility
   experiment, not the proposed hybrid implementation.
5. Repeat key cases with randomized order before claiming stable rankings.

## Reproduction and constraints

- Host stack: vLLM `0.30.0`, PyTorch `2.13.0+cu130`, kvcached checkout
  `04ccd1da` (`0.1.6`), Mooncake CUDA 13 wheel `0.3.13.post1`. The checked-out
  Mooncake source `d750cdda` is newer than the available wheel. The scripts
  invoke `/home/ubuntu/cs243-venv` and model snapshots in `/home/ubuntu/weights`.
- `run_one_remote.sh MODE MODEL SCENARIO` supports `baseline`, `kvcached`,
  `mooncake`, `hybrid`; models `llama`, `qwen`; scenarios `default`, `pressure`.
  `run_multi_remote.sh MODE` serves both snapshots on ports 8000/8001.
- The host used for this round, `i-0a2028f27079a5495` (g6.2xlarge, us-east-1b,
  ~$0.81/h Spot), is **terminated**. `i-0d859b411f4481065` (t3.micro) is
  unrelated; leave it alone.
- The account's on-demand G quota is zero, so a new GPU host needs Spot
  capacity, which moves around: g6.xlarge and g5.xlarge were each unavailable
  at some point. Reusable resources are security group `sg-0857bfe27c7ea6798`
  (SSH only from the IP in its rule; update it for your IP), key pair
  `cs243-codex-bench-20261102`, and AMI `ami-00dc060a4dfb01df5`. Keep new
  results under a separate `results/<gpu>/` directory.

## Fresh host setup

```bash
aws ec2 run-instances --region us-east-1 --image-id ami-00dc060a4dfb01df5 --instance-type g6.2xlarge \
  --key-name cs243-codex-bench-20261102 --security-group-ids sg-0857bfe27c7ea6798 \
  --subnet-id <default subnet for the zone> --associate-public-ip-address \
  --instance-market-options 'MarketType=spot,SpotOptions={MaxPrice=0.95,SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=100,VolumeType=gp3,DeleteOnTermination=true}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=cs243-kv-bench}]'
```

Then, with `IP` set to the host's public IP, run from the repo root:

```bash
rsync -a --exclude 'original/' weights/Qwen3.5-0.8B weights/Llama-3.2-1B-Instruct ubuntu@$IP:/home/ubuntu/weights/
rsync -a --exclude '.git/' --exclude 'assets/' --exclude 'benchmarks/' kvcache/ ubuntu@$IP:/home/ubuntu/kvcache/
scp benchmarks/{serve_compare.py,run_one_remote.sh,run_multi_remote.sh,run_all_single.sh,mooncake-local.json,mooncake-multi.json,mooncake_smoke.py} ubuntu@$IP:/home/ubuntu/
ssh ubuntu@$IP '
  python3 -m venv ~/cs243-venv && ~/cs243-venv/bin/pip install -q uv &&
  ~/cs243-venv/bin/uv pip install --python ~/cs243-venv/bin/python "vllm==0.30.0" &&
  cd ~/kvcache && ~/cs243-venv/bin/uv pip install --python ~/cs243-venv/bin/python -e . --no-build-isolation &&
  ~/cs243-venv/bin/python tools/dev_copy_pth.py &&
  ~/cs243-venv/bin/uv pip install --python ~/cs243-venv/bin/python mooncake-transfer-engine-cuda13'
```

The first vLLM start on a host spends minutes compiling kernels; this is
not a hang. **Terminate the instance when done.**
