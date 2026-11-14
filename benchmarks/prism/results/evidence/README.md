# Audited GPU evidence

Each archive contains one completed, independently audited live experiment:
full token IDs and clocks, offered/tokenized plans, actual SLO thresholds,
telemetry, server logs, runtime settings, and harness hashes. `index.json`
records archive and individual-file SHA-256 hashes. Invalid attempts remain
in the separately recorded AWS checkpoints and are excluded here.

Extract all cases into a new directory to rebuild the diagnostics:

```bash
mkdir -p /tmp/prism-evidence
for archive in benchmarks/prism/results/evidence/*.tar.gz; do
  tar -xzf "$archive" -C /tmp/prism-evidence
done
python3 -m benchmarks.prism.adapted_report /tmp/prism-evidence --out /tmp/prism-plots
```

Original-SLO comparisons, shorter sweeps, and model profiles remain separate
case identities. Successful request accounting does not establish identical
outputs, statistical significance, or equivalence to the paper. Consult the
per-pair parity audits and the figure protocol before making comparisons.

`python3 -m benchmarks.prism.evidence ROOT... --out OUTPUT` rebuilds these
deterministic archives and verifies every archived file by reading it back.
Use exactly one checkpoint per case; the exporter rejects duplicate case names.

To verify the preserved records without contacting AWS or loading models:

```bash
python3 -m benchmarks.prism.verify_evidence benchmarks/prism/results/evidence \
  --out /tmp/prism-evidence-verification.json
```

This checks every archive and member digest, extracts to a fresh temporary
directory, validates request identities and token clocks, and recomputes every
saved summary field. Floating-point summaries use a `1e-12` comparison tolerance.

The adjacent [validation archive](../validation-evidence.tar.gz) preserves raw
architecture parity probes, hardware profiles, MPS client checks, cancellation
and CPU-KV recovery probes, serial comparisons, and activation timings. Its
[manifest](../validation-evidence.json) records every file hash and the source
checkpoint. Extract into a separate directory; these probes are not additional
Figure 5 sweep trials.
