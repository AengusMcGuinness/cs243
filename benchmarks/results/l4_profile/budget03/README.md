# Pressured budget and clean idle gates

Two BF16 3B models on the same L4/32GiB host, 4GiB shared GPU KV limit,
6GiB Store, 2GiB staging per engine. Six distinct 8K-token Qwen prefixes warm
before a 16-request Llama burst (8K tokens, concurrency4). A fresh idle run
uses the measured burst duration. These are exploratory gates, one pair,
not the repeated performance campaign.

Both runs completed with exact warm/return output parity. The burst reached
exactly 4,294,967,296 mapped KV bytes; the idle run peaked at4,261,412,864.
The idle return restored zero Store blocks and hit all49,056 expected GPU
prefix tokens. KV budget audits are checked at every native growth boundary;
page preallocation/reserve are disabled and each granted lease sets the native
mapping limit. This corrects the earlier soft-target limitation.

Full evidence: private S3 runs/budget03-results.tar.gz. JSON snapshots,
requests, geometry, GPU/RAM traces, command/configuration and native counters
are retained here. budget01 was stopped for an admission stall; budget02
passed the memory cap but prematurely reused cached slots while shared bytes
were still free. Neither is performance campaign evidence.
