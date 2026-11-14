# Runtime source recovery

`prism-runtime.patch` is the applied diff against the pinned public PRISM commit.
It passes `git apply --check` against that commit. Its JSON sidecar records the
base and content hash; apply it only to a disposable deployment checkout.

`harness-git-map.json` resolves all 49 distinct harness-file hashes recorded by
the completed snapshot. Forty-three versions are reachable Git blobs; recover
one with `git cat-file blob BLOB_ID`. The other six helper versions are preserved
in `ancillary-source.tar.gz`, with individual and archive hashes in the map.

The ancillary archive is provenance, not an execution entry point. It includes
historical acquisition and launch helpers; no new EC2 launch is authorized.
The current manual campaign uses `benchmarks/prism/run_remaining.sh` on the
already allocated host. No additional source archive was uploaded to S3.
