"""Archive durable result files while accounting writers replace temporary files."""
import os
from pathlib import Path


def add_results(archive, results):
    results = Path(results)
    def fail(error):
        raise error
    for directory, dirs, files in os.walk(results, onerror=fail, followlinks=False):
        dirs.sort()
        parent = Path(directory)
        # Consumed resume records are transient request handoff state. The
        # durable offload/restore events remain in each case's events.jsonl.
        if parent.name == 'baseline-state' and 'resume' in dirs:
            dirs.remove('resume')
        archive.add(parent, arcname=Path('results') / parent.relative_to(results), recursive=False)
        for name in sorted(files):
            # These are atomic-replace staging files, never measurement records.
            # Filter before stat/open: they can vanish as the ledger is updated.
            if parent.name in ('memory-ledger', 'baseline-state') and name.endswith('.tmp'):
                continue
            source = parent / name
            archive.add(source, arcname=Path('results') / source.relative_to(results), recursive=False)
