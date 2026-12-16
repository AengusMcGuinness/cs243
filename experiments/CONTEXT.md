# Constraints (read at the start of every session)
- Project: CS 243. Hybrid of Prism (multi-model GPU sharing) and Mooncake
  (KV store, disaggregation). Code in prism_repro/; results write-up in
  prism_repro/kvstore/README.md.
- Goals: (1) fix TPOT/decode in Prism + Mooncake store (cheap restored
  prefills over-admit long decodes); (2) comprehensive paired comparison
  of ours vs prismfix; (3) professor's experiment: Mooncake disaggregation
  in every arm, comparing memory sharing inside each pool:
  S-Partition vs kvcached-only vs Prism + our store.
- Branch dylan/prism-pd. Teammates run their own experiments in parallel
  on their own accounts; don't touch their branches.
- Budget: $800 of AWS spend total. Stop launching at $800; ask before
  passing $700.
- Deadline: experiments done and summarized by the morning of Dec 11
  (Eastern). Report due Dec 15.
- Hardware: one g6.12xlarge (4x L4) in us-east-1. At most two server stacks
  per box at once, and at most one of them may use the Mooncake store
  (two store-backed stacks exhausted RAM before). prismfix + ours(+cap)
  pairs on GPU pairs 0,1 / 2,3 are allowed; ours and ours+cap never
  run concurrently. PD runs use all 4 GPUs alone. Every instance has
  a shutdown timer and terminates on shutdown. Results are synced off the box after every run.
- Reporting style: claims graded by evidence, paired seeds with 95% CIs,
  failed or hung runs counted as misses or bounded, never dropped.
- Every session ends by appending to experiments/HANDOFF.md: what was done,
  results, open problems, instance state (should be: nothing running).
- Session 8 must incorporate experiments/REPORT_NOTES.md into the report.
