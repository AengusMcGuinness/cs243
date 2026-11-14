"""Download model names and timestamps from a pinned public Arena dataset.

Requires pyarrow, fsspec and aiohttp. Reads only metadata Parquet columns.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

REPO = 'lmarena-ai/arena-human-preference-140k'
REVISION = '6322995ab34d7c2693e3f47dd13fa5caa0789a74'


def download(output):
    import fsspec
    import pyarrow.parquet as pq
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    all_rows, sources = [], []
    for i in range(7):
        name = f'data/train-{i:05d}-of-00007.parquet'
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}'
        with fsspec.open(url, 'rb', block_size=1024*1024) as stream:
            rows = pq.read_table(stream, columns=['model_a', 'model_b', 'timestamp']).to_pylist()
        for row in rows:
            row['timestamp'] = row['timestamp'].isoformat()
        all_rows.extend(rows)
        sources.append({'file': name, 'rows': len(rows)})
        print(name, len(rows), flush=True)
    path = out/'votes.jsonl.gz'
    path.write_bytes(gzip.compress(''.join(json.dumps(r)+'\n' for r in all_rows).encode(), mtime=0))
    metadata = {'repo': REPO, 'revision': REVISION,
        'source_url': f'https://huggingface.co/datasets/{REPO}', 'license': 'cc-by-4.0',
        'columns': ['model_a', 'model_b', 'timestamp'], 'sources': sources,
        'rows': len(all_rows), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'scope': 'Public vote timestamps; not request-arrival times or an unfiltered service trace',
        'original_prism_trace': False}
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    download(parser.parse_args().out)
