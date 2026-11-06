#!/usr/bin/env python3
"""Replay actual-budget and full-parity checks on a locally recovered campaign.

This refreshes each local case's validation.json. It never changes the sealed
plan or the archived on-host evaluation reports. Host-boundary controls and
comparison eligibility are checked separately by summarize_retention_followup.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.evaluate_hybrid import Case, assess
from benchmarks.validate_campaign import assess_run


def replay(root):
    variants = [('default', root)] if (root / 'plan.json').is_file() else [
        (name, root / name) for name in ['legacy', 'headroom', 'horizon', 'combined']]
    rows, missing, planned = [], [], 0
    for variant, directory in variants:
        path = directory / 'plan.json'
        if not path.is_file():
            missing.append(str(path))
            continue
        plan = json.loads(path.read_text())
        configuration = plan['configuration']
        planned += len(plan['cases'])
        for raw in plan['cases']:
            case = Case(**raw)
            manifest_path = directory / case.name / 'manifest.json'
            if not manifest_path.is_file():
                missing.append(str(manifest_path))
                continue
            actual = assess_run(directory, raw, configuration)
            measurement = assess(case, directory, json.loads(manifest_path.read_text()),
                                 configuration['ttft_slo_ms'], configuration['gpu_total_limit_mib'])
            rows.append(dict(variant=variant, case=raw, actual=actual,
                             measurement={key: value for key, value in measurement.items()
                                          if key != 'adapter'}))
    valid = sum(row['actual']['valid'] and row['measurement']['valid'] for row in rows)
    source_root = Path(__file__).resolve().parents[1]
    hashes = {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
              for name in ['benchmarks/validate_campaign.py', 'benchmarks/evaluate_hybrid.py']}
    return dict(planned=planned, observed=len(rows), valid=valid, missing=missing,
                complete=not missing and bool(rows) and len(rows) == planned,
                all_valid=not missing and bool(rows) and valid == planned,
                validator_sha256=hashes, runs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.root)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ['planned', 'observed', 'valid', 'complete', 'all_valid']}))
    if not result['all_valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
