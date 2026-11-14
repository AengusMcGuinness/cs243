"""Preserve campaign metadata; stop the existing host only after full completion."""
import argparse
import datetime
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path


def completion(root):
    root = Path(root)
    declared = json.loads((root / 'protocol.json').read_text())
    expected = {c['name'] for c in declared['cases']}
    checkpoint_path = root / 'checkpoints.jsonl'
    records = [json.loads(line) for line in checkpoint_path.read_text().splitlines()] if checkpoint_path.exists() else []
    durable = {r['case'] for r in records if r.get('verified_remote')}
    finished = {name for name in expected if (root / 'cases' / name / 'audit.json').is_file()
                and not (root / 'cases' / name / 'invalidation.json').exists()}
    marker = root / 'activation/complete.json'
    activation = json.loads(marker.read_text()) if marker.exists() else {}
    preflight_path = root / 'preflight/prefill-profile.json'
    parity = json.loads(preflight_path.read_text())['parity'] if preflight_path.exists() else []
    cancellation_path = root / 'cancellation-probe/validation.json'
    cancellation = json.loads(cancellation_path.read_text())['passed'] if cancellation_path.exists() else False
    complete = (bool(expected) and expected <= finished and expected <= durable
                and activation == {'measurements': 45, 'repeats': 5, 'models': 3}
                and 'activation' in durable and cancellation
                and len(parity) == 3 and all(p['passed'] and p['common_success_coverage'] == 1 for p in parity))
    exit_path = root / 'campaign-exit-status'
    exit_status = int(exit_path.read_text().strip()) if exit_path.exists() else None
    return {'complete': bool(complete), 'expected_trials': len(expected), 'completed_trials': len(finished),
            'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'runner_exit_status': exit_status,
            'state': 'complete' if complete else 'failed' if exit_status else 'incomplete',
            'missing_trials': sorted(expected - finished), 'missing_checkpoints': sorted(expected - durable),
            'activation': activation, 'stop_authorized_by_completion': bool(complete),
            'budget_deadline_unchanged': '2026-11-15T01:53:51Z'}


def preserve(root, bucket, client):
    root = Path(root)
    result = completion(root)
    (root / 'finalization.json').write_text(json.dumps(result, indent=2) + '\n')
    path = root / 'campaign-metadata.tar.gz'
    with tarfile.open(path, 'w:gz') as tar:
        for source in sorted(root.iterdir()):
            if source.is_file() and source.suffix in ('.json', '.jsonl', '.log'):
                tar.add(source, arcname=source.name)
        for relative in ('cases/shared-conditions.json', 'activation/complete.json'):
            if (root / relative).exists():
                tar.add(root / relative, arcname=relative)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    key = f'runs/prism-qwen-20261114-reserve86/final/campaign-metadata-{digest}.tar.gz'
    client.upload_file(str(path), bucket, key, ExtraArgs={'Metadata': {'sha256': digest}})
    remote = client.head_object(Bucket=bucket, Key=key)
    if remote['ContentLength'] != path.stat().st_size or remote['Metadata'].get('sha256') != digest:
        raise ValueError('Final metadata checkpoint verification failed; do not stop the host')
    result.update(metadata_key=key, metadata_sha256=digest, metadata_verified=True)
    return result


def main():
    import boto3
    from botocore.config import Config
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--bucket', required=True)
    p.add_argument('--stop-when-complete', action='store_true')
    a = p.parse_args()
    client = boto3.client('s3', region_name='us-east-1', config=Config(
        connect_timeout=10, read_timeout=60, retries={'mode': 'standard', 'total_max_attempts': 3}))
    result = preserve(a.root, a.bucket, client)
    print(json.dumps(result), flush=True)
    if a.stop_when_complete and result['complete']:
        subprocess.run(['/usr/sbin/shutdown', '-h', 'now'], check=True)


if __name__ == '__main__':
    main()
