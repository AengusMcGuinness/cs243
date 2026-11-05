# Restore profiling and follow-up campaign (2026-11-05 UTC)

Authorized work: profile restore, repair warm/idle capacity, optimize measured stages,
measure length/model break-even, calibrate and repeat policy comparisons, update report,
commit/push. User authorized requesting additional Spot vCPUs.

Active AWS host: i-0a9ed1dcaec755bf9, g6.2xlarge L4, us-east-1b, launched
02:48:12 UTC. Automatic six-hour termination timer at 08:49:14 UTC. Terminate after
archiving results. Unrelated t3.micro i-0d859b411f4481065 must remain untouched.
Bucket: cs243-hybrid-060795944533-us-east-1. SSM instance profile already configured.
Spot quota 8; request 16: f26d7aa4ce214015b5971c424dff4085gytwpx8F,
support case 179384688600444, CASE_OPENED. Use AWS MCP APIs, not local CLI.

Finished original restore profile: SSM 64ea09c1-63bc-4196-b2dc-c044a42b3b21.
Full evidence: s3://cs243-hybrid-060795944533-us-east-1/runs/profile02-results.tar.gz.
Native GET 0.882s; catalog pin/unpin 7.101s; restore requests 12.177s, 2.030GB,
166.7 MB/s. Inclusive timings overlap. Direct transport is not 170MB/s.

Running packed/leased restore profile: SSM 6ee18912-1604-4423-a534-710f14cdb8f7.
Archive on EXIT: runs/profile03-results.tar.gz. Remote results/profile03.
Remote source from artifacts/profile-runtime-packed.tar.gz. Do not overwrite
source while its workload is running.

Local tests: 49 passed after adding atomic batch pins, timeout pin ownership,
zero-copy validated unpack, both restore modes, packed pinned host slab.
Default generated config packed; missing restore_mode retains legacy behavior.
Packed slab and CUDA source retained through existing explicit completion fence.
Need native CUDA smoke for packed mode plus full-set serving parity.

Larger model downloads in progress (local hf processes):
Llama-3.2-3B-Instruct 0cb88a4f764b7a12671c53f0838cd831a0843b95,
Qwen2.5-3B-Instruct aa8e72537993ba99e69dfaafa59ed015b17504d1.
Configs fetched separately. Validate complete shards before transfer. Store large
archives under weights/.transfer (workspace disk); /tmp is a small tmpfs.
S3 single PUT limit 5GB; transfer individual shards or split archives. Do not
print or transmit plaintext HF credentials.

Next: retrieve profile03; packed CUDA/fault tests; restore sweep with controlled
GPU reset (native mixin reset calls hooked eviction); matched small warm working
set and idle; model-specific measured costs; >=3 trials independent/joint;
actual budget checks, exact parity; report updates; terminate host; commit/push.
Current controller's GPU target is soft. Do not claim matching actual GPU KV
budgets without enforcing or measuring it. Do not set validation flags from
requested settings alone. Full timings non-additive, no cherry-picked parity.
