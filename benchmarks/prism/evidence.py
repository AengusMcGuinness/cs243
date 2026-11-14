"""Preserve independently audited GPU cases as reproducible per-case archives."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

from benchmarks.prism.adapted_report import read_case


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack_case(path, output):
    path, output = Path(path), Path(output)
    case = read_case(path)
    if case is None:
        return None
    # Only top-level experiment records. Never include shared-memory KV files,
    # models, credentials, or unrelated host files.
    files = sorted(p for p in path.iterdir()
                   if p.is_file() and p.suffix in ('.json', '.jsonl', '.log'))
    content = {p.name: p.read_bytes() for p in files}
    if digest(content['requests.jsonl']) != case['audit']['request_sha256']:
        raise ValueError('Request evidence changed during preservation')
    manifest = {name: {'bytes': len(data), 'sha256': digest(data)}
                for name, data in content.items()}
    output.mkdir(parents=True, exist_ok=True)
    archive = output / (path.name + '.tar.gz')
    temporary = archive.with_suffix('.tmp')
    with temporary.open('wb') as sink:
        with gzip.GzipFile(fileobj=sink, mode='wb', filename='', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as tar:
                for name, data in content.items():
                    info = tarfile.TarInfo(path.name + '/' + name)
                    info.size = len(data)
                    info.mode = 0o644
                    tar.addfile(info, io.BytesIO(data))
    if temporary.stat().st_size >= 45 * 2**20:
        temporary.unlink()
        raise ValueError('Split this case before committing an archive over 45 MiB')
    # Read back every archived record, including token streams and telemetry.
    with tarfile.open(temporary, 'r:gz') as tar:
        actual = {Path(member.name).name: digest(tar.extractfile(member).read())
                  for member in tar.getmembers()}
    if actual != {name: record['sha256'] for name, record in manifest.items()}:
        temporary.unlink()
        raise ValueError('Archive verification failed')
    temporary.replace(archive)
    return {'case': path.name, 'archive': archive.name,
            'archive_sha256': digest(archive.read_bytes()),
            'archive_bytes': archive.stat().st_size,
            'source_checkpoint_directory': str(path.resolve()),
            'request_sha256': case['audit']['request_sha256'],
            'materialized_plan_sha256': case['audit']['materialized_plan_sha256'],
            'offered': case['summary']['offered'],
            'successful': case['summary']['successful'],
            'files': manifest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    records, rejected, names = [], [], set()
    for root in args.roots:
        for case_file in sorted(root.rglob('case.json')):
            path = case_file.parent
            if not (path/'summary.json').exists():
                continue
            if path.name in names:
                raise ValueError('Select one checkpoint per case: ' + path.name)
            names.add(path.name)
            try:
                records.append(pack_case(path, args.out))
            except (ValueError, KeyError, OSError) as error:
                rejected.append({'case': path.name, 'reason': str(error)})
    index = {'cases': records, 'rejected': rejected,
             'scope': 'Audited live GPU case records; archives include full token IDs, timestamps, plans, SLOs, telemetry and runtime metadata. Successful accounting does not establish output parity or paper fidelity.'}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'index.json').write_text(json.dumps(index, indent=2)+'\n')
    print(json.dumps({'archived': len(records), 'rejected': rejected,
                      'compressed_bytes': sum(r['archive_bytes'] for r in records)}))


if __name__ == '__main__':
    main()
