"""Retry a failed reference-SLO case, preserving the failed attempt and its plan."""

import argparse
import datetime
import json
import shutil
from pathlib import Path

from benchmarks.prism.campaign import Case, run_case, source_provenance
from benchmarks.prism.slos import reference_slos
from benchmarks.prism.workload import ROOT


def retry(path):
    path = Path(path)
    if path.joinpath('summary.json').exists():
        raise ValueError('Refusing to replace a completed measurement')
    case = Case(**json.loads(path.joinpath('case.json').read_text()))
    if case.model_profile != 'llama-provisional' or case.slo_scale != 1:
        raise ValueError('This recovery path only handles unchanged original-SLO cases')
    expected = json.loads(path.parent.joinpath('provenance.json').read_text())
    if source_provenance(ROOT) != expected:
        raise ValueError('Pinned source commits changed')
    rows = [json.loads(line) for line in path.joinpath('plan.jsonl').read_text().splitlines()]
    metadata = json.loads(path.joinpath('plan.meta.json').read_text())
    slos = reference_slos(case.models)
    if slos != json.loads(path.parent.joinpath('slos.json').read_text()):
        raise ValueError('Reference targets changed')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup = path.parent.parent / 'failed-attempts' / (path.name + '-' + stamp)
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(path, backup)
    run_case(case, rows, metadata, slos, path, metadata['duration_s'])
    path.joinpath('retry.json').write_text(json.dumps({'failed_attempt': str(backup),
        'reason': 'Startup compatibility fix; same frozen plan and absolute SLOs'}, indent=2)+'\n')
    status = path.parent / 'status.json'
    records = json.loads(status.read_text())
    records = [{'case': case.name, 'status': 'completed', 'retried': True}
               if item['case'] == case.name else item for item in records]
    status.write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    retry(parser.parse_args().case)
