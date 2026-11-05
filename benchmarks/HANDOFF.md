# Current status, November 5 2026 UTC

The requested hybrid implementation and follow-up experiments are complete.
The CPU suite has 57 passing tests; native L4 correctness/fault probes pass.
All 51 controlled prefix trials restore every full block and preserve outputs.
Restore profiling improved 167 to 661 MB/s; Qwen 3B at ~32K restores in1.43s
versus 6.62s recompute (medians). Two pinned BF16 3B models fit the L4.

The 18-case calibrated policy campaign is fully valid with 1,512 completed,
exact-baseline-output requests and real 4GiB shared-KV limits. Joint removes
independent's expensive Llama offloads (43.65->21.52s burst), but static baseline
is still best on this trace: 22.38s burst and 91.6ms Qwen return p95 vs 2911.9ms
joint. All idle returns hit GPU prefixes without Store restores.

Evidence: results/l4_profile/campaign01/{evaluation,actual-validation,
MEASURED_SUMMARY}.json and README.md; full raw archives in private S3.
Report TeX/PDF and executable figures are in report/hybrid_report.*.
Do not treat the valid-comparison flag as a joint-policy win. Retention
prediction, admission headroom, and synchronous packing remain limitations.

The GPU host i-0a9ed1dcaec755bf9 is confirmed terminated and its root volume
vol-01b7eecece527f9c3 is deleted. The final resource audit is recorded with the
results. Do not touch unrelated t3.micro i-0d859b411f4481065.
The 16-vCPU G/VT Spot request f26d7aa4ce214015b5971c424dff4085gytwpx8F,
case 179384688600444, remains CASE_OPENED. No new capacity was needed.

---

## Historical notes (superseded by the current status above)

# kvcached vs Mooncake: collaborator handoff (2026-11-03)

## Latest verified update — November 4, after GPU shutdown

The newer checkpoint at
[`../HYBRID_IMPLEMENTATION_HANDOFF.md`](../HYBRID_IMPLEMENTATION_HANDOFF.md)
supersedes the older continuation notes below. Both models are downloaded and
fingerprinted. A new L4 `g6.xlarge` baseline and compact-layout native composition
passed all 128 requests each, with exact output parity; composition recovered
6,144 DRAM hits with zero Store allocation failures. Raw output and summary are
in [`results/hybrid_l4_g6x/`](results/hybrid_l4_g6x/). Native physical map/unmap
instrumentation also passed a real CUDA smoke test. The GPU host shut down;
the adapter command produced no result. Adapter GPU correctness and the joint
policy evaluation remain outstanding. The latest report source includes the
new checks; implementation, results, and report are checkpointed on `hybrid-kv-cache`.

## Continuation update — 2026-11-04

The latest implementation/access checkpoint is
[`../HYBRID_IMPLEMENTATION_HANDOFF.md`](../HYBRID_IMPLEMENTATION_HANDOFF.md).
GitHub private-repo access works through authenticated HTTPS; AWS identity and
the prior hosts' termination requests have been verified. Both pinned
submodules are initialized. The experimental adapter now has 19 passing CPU
tests, fixes worker/scheduler key identity and engine binding, and captures
native pool/operation samples with mapped reserved bytes. It has **not** run
on a GPU. The local model directories are empty; existing snapshot paths or
authorized Hugging Face access are needed before the Llama smoke test.

The historical two-model composition used **6 GiB aggregate Store capacity**
(two 3 GiB contributions), not 3 GiB. The pinned connector's stride-sized
transfers amplify the interleaved Llama dense payload by 16 in the recorded
layout; source review and CPU reproduction support this diagnosis, but a live
GET correction remains unmeasured. Preserve all raw historical results.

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
- A second L4 Spot host completed the missing Qwen default phases in all three
  modes, a Qwen Mooncake pressure rerun with Master and vLLM counters, and
  two-model baseline, kvcached, and Mooncake runs repeated three times in
  balanced order. See [`results/l4_followup/SUMMARY.md`](results/l4_followup/SUMMARY.md)
  and [`results/l4_followup/REPEATS.md`](results/l4_followup/REPEATS.md).
- Mooncake Qwen pressure reuse is confirmed: 69,632 vLLM external prefix-hit
  tokens and 320 Master DRAM hits. In the three two-model trials, median joint
  concurrent output throughput was 648.4, 646.6, and 599.9 tokens/s for
  baseline, kvcached, and Mooncake; median Llama unique-burst throughput was
  276.7, 270.2, and 148.5. All 4,608 requests succeeded.
- The tested Mooncake setup served both models through separate vLLM instances
  and one Master. It did not share KV between models. kvcached retained much
  less GPU memory at idle (5,706 MiB median versus 17,902 for the other two).
- The kvcached plus Mooncake connector combination started for both models,
  but under pressure its Store filled and its two-model Llama burst slowed to
  81.7 output tokens/s. It is a compatibility baseline, not the designed
  hybrid. Single-model Qwen did record Store hits; Llama did not.
- A targeted kvcached probe raised the default 16,000-token prefix cap to
  200,000. Under a 0.65 GPU budget, a 44-second Llama burst reduced Qwen
  return prefix hits from 65,536 to 7,168 tokens and raised median TTFT from
  98.0 to 151.4 ms. A matched 44-second idle control retained all hits.
  See [`results/l4_followup/TARGETED.md`](results/l4_followup/TARGETED.md).

## Remaining research experiments

1. Implement the proposed page-lifecycle adapter. The combined flags alone
   can PUT blocks, but Llama under pressure recorded zero GETs and the
   two-model Store had 3,663 failed PUT items. Add occupancy-aware Store
   admission, stable block identity, transfer completion fences, and explicit
   GPU page reclaim/demotion/restore counters. Do not claim a working hybrid
   until these paths pass correctness and pressure tests.
2. Run a direct policy comparison with an actual reclaim event: kvcached with
   its documented prefix cap, static Mooncake, an independently composed
   adapter, and the joint cross-model policy. Match GPU and DRAM budgets,
   include a matched idle-gap control, and compare p95 TTFT and SLO misses per
   dollar. The targeted 0.65-budget probe identifies a useful treatment and
   control but does not implement or measure demotion.
3. Repeat the targeted treatment/control and Qwen shared-long phases before
   making broad performance claims. The three balanced multi-model trials are
   stable for this workload, but the targeted probes and combined connector
   were each run only once or twice. Qwen shared-long also changes cache block
   size under kvcached, so it is a configuration comparison, not a matched
   block-granularity experiment.

## Reproduction and constraints

- Host stack: vLLM `0.30.0`, PyTorch `2.13.0+cu130`, kvcached checkout
  `04ccd1da` (`0.1.6`), Mooncake CUDA 13 wheel `0.3.13.post1`. The checked-out
  Mooncake source `d750cdda` is newer than the available wheel. The scripts
  invoke `/home/ubuntu/cs243-venv` and model snapshots in `/home/ubuntu/weights`.
- `run_one_remote.sh MODE MODEL SCENARIO` supports `baseline`, `kvcached`,
  `mooncake`, `hybrid`; models `llama`, `qwen`; scenarios `default`, `pressure`.
  `run_multi_remote.sh MODE` serves both snapshots on ports 8000/8001.
- The initial host, `i-0a2028f27079a5495` (g6.2xlarge, us-east-1b), was
  terminated. The follow-up host, `i-06a593e3dd90d5ecf` (g6.2xlarge,
  us-east-1d, approximately $0.81/h Spot), was also terminated after the
  final rsync. `i-0d859b411f4481065` (t3.micro) is unrelated; leave it alone.
- `BENCH_OUT_ROOT` prevents overwriting repeated runs. The multi-model runner
  also accepts `BENCH_MAX_CACHED_TOKENS`, `BENCH_GPU_UTILIZATION`,
  `BENCH_STATIC_GPU_FRACTION`, `BENCH_SKIP_SKEWED`, and `BENCH_IDLE_WAIT_S` for
  controlled pressure experiments. Instrumented runs save Qwen vLLM prefix
  counters before/after warm, burst, and return, plus Master counters for
  Mooncake modes.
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
