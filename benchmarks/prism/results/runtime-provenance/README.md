# Runtime source recovery

`prism-runtime.patch` is the applied diff against the pinned public PRISM commit.
It passes `git apply --check` against that commit. Its JSON sidecar records the
base and content hash; apply it only to a disposable deployment checkout.

`harness-git-map.json` resolves every harness-file hash recorded by its indexed
snapshot. Recover a reachable version with `git cat-file blob BLOB_ID`; six
historical helper versions are preserved in `ancillary-source.tar.gz`, with
individual and archive hashes in the map. The eight early original/controlled
cases predate per-case harness manifests and are explicitly listed as such.
Their raw measurements are preserved, but this map does not certify their full
executed harness versions.

Run `python3 -m benchmarks.prism.source_recovery` after exporting new evidence
to refresh the map. It fails if a recorded source version cannot be recovered.

The ancillary archive is provenance, not an execution entry point. It includes
historical acquisition and launch helpers; no new EC2 launch is authorized.
The current manual campaign uses `benchmarks/prism/run_remaining.sh` on the
already allocated host. No additional source archive was uploaded to S3.
