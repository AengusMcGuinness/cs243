"""Download Qwen checkpoints, rebuild reports, and commit only generated evidence.

This local monitor cannot start instances or change the budget cutoff. It does
not repair GPU failures automatically and does not send periodic emails.
"""
import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

BRANCH = 'prism-qwen-benchmarks'
PREFIX = 'runs/prism-qwen-20261114-reserve86/'
PUBLIC = Path('benchmarks/prism/results/qwen-rerun-20261114')
FIGURES = Path('report/prism_qwen_figures')


def extract(path, root, key):
    digest = path.name.removesuffix('.tar.gz').rsplit('-', 1)[1]
    with path.open('rb') as source:
        actual = hashlib.file_digest(source, 'sha256').hexdigest()
    if actual != digest:
        raise ValueError(f'Checkpoint digest mismatch: {key}')
    name = path.name.removesuffix('.tar.gz').rsplit('-', 1)[0]
    destination = root / 'cases' if name.startswith(('l4-fig', 'qwen-original')) else root
    destination.mkdir(parents=True, exist_ok=True)
    if key.startswith(PREFIX + 'final/'):
        with tarfile.open(path) as tar:
            tar.extractall(root, filter='data')
    elif not (destination / name).exists():
        with tarfile.open(path) as tar:
            if any(Path(m.name).parts[0] != name for m in tar.getmembers()):
                raise ValueError('Checkpoint member belongs to another trial')
            tar.extractall(destination, filter='data')
    else:
        # Gzip timestamps can change the archive digest without changing any
        # evidence. Never replace a trial with different content automatically.
        with tarfile.open(path) as tar:
            for member in tar.getmembers():
                if member.isfile():
                    local = destination / member.name
                    source = tar.extractfile(member)
                    if not local.is_file() or hashlib.sha256(source.read()).digest() != hashlib.sha256(local.read_bytes()).digest():
                        raise ValueError(f'Changed existing evidence requires explicit reconciliation: {name}')
    return {'case': name, 'key': key, 'sha256': actual, 'bytes': path.stat().st_size, 'local_verified': True}


def sync(client, bucket, root):
    from boto3.s3.transfer import TransferConfig
    root.mkdir(parents=True, exist_ok=True)
    archives = root / 'archives'
    archives.mkdir(exist_ok=True)
    manifest = root / 'download-manifest.json'
    old = json.loads(manifest.read_text()) if manifest.exists() else []
    if not manifest.exists():
        manifest.write_text('[]\n')
    known = {r['key']: r for r in old}
    added = []
    for page in client.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=PREFIX):
        for item in page.get('Contents', []):
            key = item['Key']
            if key in known or not key.endswith('.tar.gz'):
                continue
            path = archives / Path(key).name
            if not path.exists():
                temporary = path.with_suffix('.download')
                client.download_file(bucket, key, str(temporary), Config=TransferConfig(max_concurrency=2))
                if temporary.stat().st_size != item['Size']:
                    raise ValueError('Downloaded checkpoint size mismatch')
                temporary.rename(path)
            record = extract(path, root, key)
            known[key] = record
            added.append(record)
            manifest.write_text(json.dumps(list(known.values()), indent=2) + '\n')
    return added


def publish(repo, root, python, commit):
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=repo, text=True).strip()
    if branch != BRANCH:
        raise RuntimeError(f'Active branch changed to {branch}; refusing to modify or commit reports')
    for source, target in (
        ('initialization-check/validation.json', 'initialization-validation.json'),
        ('preflight/prefill-profile.json', 'architecture-preflight.json'),
        ('baseline-batched/profile.json', 'baseline-batched-profile.json'),
        ('cancellation-probe/validation.json', 'cancellation-validation.json')):
        if (root / source).exists():
            shutil.copy2(root / source, repo / PUBLIC / target)
    readiness_path = repo / PUBLIC / 'readiness.json'
    readiness = json.loads(readiness_path.read_text())
    preflight_path = root / 'preflight/prefill-profile.json'
    if preflight_path.exists():
        profile = json.loads(preflight_path.read_text())
        requests = [json.loads(line) for path in (root / 'preflight').glob('*/requests.jsonl')
                    for line in path.read_text().splitlines()]
        readiness.update(serial_output_parity=profile['parity'], architecture_gpu_runs=6,
                         gpu_preflight_requests=len(requests),
                         gpu_preflight_successes=sum(r['ok'] for r in requests),
                         runtime_commit='153c05f', status='Fresh reserve86 checks complete; see progress for measured trials')
        readiness_path.write_text(json.dumps(readiness, indent=2) + '\n')
    subprocess.run([python, '-m', 'benchmarks.prism.qwen_report', str(root), '--out', str(repo / FIGURES), '--pdf'],
                   cwd=repo, check=True)
    report = json.loads((repo / FIGURES / 'campaign.json').read_text())
    (repo / PUBLIC / 'checkpoint-manifest.json').write_text((root / 'download-manifest.json').read_text())
    progress = {k:report[k] for k in ('completed_inference_trials', 'planned_inference_trials', 'unfinished', 'invalid')}
    progress['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    progress['deadline_utc'] = '2026-11-15T01:53:51Z'
    progress['automatic_code_repair'] = False
    if (root / 'finalization.json').exists():
        progress['finalization'] = json.loads((root / 'finalization.json').read_text())
    (repo / PUBLIC / 'progress.json').write_text(json.dumps(progress, indent=2) + '\n')
    if commit:
        owned = [str(PUBLIC) + '/', str(FIGURES) + '/']
        staged = subprocess.check_output(['git', 'diff', '--cached', '--name-only'], cwd=repo, text=True).splitlines()
        if any(not any(path.startswith(prefix) for prefix in owned) for path in staged):
            raise RuntimeError('Unrelated staged changes; refusing to include them in an evidence commit')
        subprocess.run(['git', 'add', '--', str(PUBLIC), str(FIGURES)], cwd=repo, check=True)
        if subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=repo).returncode:
            subprocess.run(['git', 'commit', '-m', f"Checkpoint Qwen benchmarks: {progress['completed_inference_trials']}/102 trials"],
                           cwd=repo, check=True)
            subprocess.run(['git', 'push', 'origin', BRANCH], cwd=repo, check=True)
    return progress


def main():
    import boto3
    from botocore.config import Config
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--profile', default='legion')
    p.add_argument('--bucket', default='cs243-hybrid-060795944533-us-east-1')
    p.add_argument('--python', default='/usr/bin/python3')
    p.add_argument('--commit', action='store_true')
    p.add_argument('--once', action='store_true')
    a = p.parse_args()
    root = a.repo / 'benchmarks/prism/results/aws-qwen-20261114-reserve86'
    client = boto3.Session(profile_name=a.profile).client('s3', region_name='us-east-1', config=Config(
        connect_timeout=10, read_timeout=60, retries={'mode': 'standard', 'total_max_attempts': 3}))
    deadline = datetime.datetime(2026, 11, 15, 2, 8, 51, tzinfo=datetime.timezone.utc).timestamp()
    existing = a.repo / FIGURES / 'campaign.json'
    previous_count = json.loads(existing.read_text())['completed_inference_trials'] if existing.exists() else -1
    last_publish = time.time()
    while True:
        added = sync(client, a.bucket, root)
        count = sum(not p.with_name('invalidation.json').exists() for p in (root / 'cases').glob('*/audit.json'))
        final_path = root / 'finalization.json'
        complete = final_path.exists() and json.loads(final_path.read_text())['complete']
        expired = time.time() >= deadline
        terminal_update = any(r['key'].startswith(PREFIX + 'final/') for r in added)
        if (count > previous_count and (previous_count <= 0 or count - previous_count >= 3 or time.time() - last_publish >= 600)) or terminal_update or complete or expired:
            progress = publish(a.repo, root, a.python, a.commit)
            print(json.dumps({k:progress[k] for k in ('completed_inference_trials', 'planned_inference_trials', 'updated_utc')}), flush=True)
            previous_count, last_publish = count, time.time()
        elif added:
            print(json.dumps({'downloaded': [r['case'] for r in added]}), flush=True)
        if complete or expired or a.once:
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
