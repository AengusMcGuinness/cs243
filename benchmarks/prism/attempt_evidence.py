"""Preserve failed, interrupted, and superseded attempts without scoring them."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile


def preserve(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for case in sorted(root.rglob('case.json')):
        directory = case.parent
        relative = directory.relative_to(root)
        identifier = '--'.join(relative.parts)
        files = {p.name: p.read_bytes() for p in sorted(directory.iterdir())
                 if p.is_file() and p.suffix in ('.json', '.jsonl', '.log')}
        context = {}
        for parent in (directory, directory.parent, root):
            for name in ('repair.json', 'invalidation.json'):
                p = parent / name
                if p.exists():
                    context[str(p.relative_to(root))] = json.loads(p.read_text())
        files['attempt-preservation.json'] = (json.dumps({
            'source_relative_directory': str(relative), 'context': context,
            'scope': 'Historical attempt only; not a selected final performance measurement'
        }, indent=2) + '\n').encode()
        manifest = {name: {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
                    for name, data in files.items()}
        target = output / (identifier + '.tar.gz')
        temporary = target.with_suffix('.tmp')
        with temporary.open('wb') as sink:
            with gzip.GzipFile(fileobj=sink, mode='wb', filename='', mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode='w') as tar:
                    for name, data in files.items():
                        info = tarfile.TarInfo(identifier + '/' + name)
                        info.size, info.mode = len(data), 0o644
                        tar.addfile(info, io.BytesIO(data))
        if temporary.stat().st_size >= 45 * 2**20:
            temporary.unlink()
            raise ValueError('Split oversized historical attempt: ' + identifier)
        with tarfile.open(temporary) as tar:
            actual = {Path(m.name).name: hashlib.sha256(tar.extractfile(m).read()).hexdigest()
                      for m in tar.getmembers()}
        if actual != {name: value['sha256'] for name, value in manifest.items()}:
            raise ValueError('Historical archive readback failed: ' + identifier)
        temporary.replace(target)
        records.append({'attempt': str(relative), 'archive': target.name,
                        'archive_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                        'bytes': target.stat().st_size, 'files': manifest,
                        'has_summary': 'summary.json' in files})
    result = {'scope': 'Preserved historical attempts; never counted as final sweep coverage',
              'attempts': records}
    (output / 'index.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = preserve(args.root, args.out)
    print(json.dumps({'preserved_attempts': len(result['attempts']),
                      'bytes': sum(r['bytes'] for r in result['attempts'])}))


if __name__ == '__main__':
    main()
