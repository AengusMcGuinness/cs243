"""Rebuild measured diagnostics from committed archives, without AWS or GPUs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from benchmarks.prism.verify_evidence import verify


def rebuild(evidence, destination):
    evidence, destination = Path(evidence).resolve(), Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Use an empty destination; existing reports are never overwritten')
    validation = verify(evidence)
    index = json.loads((evidence/'index.json').read_text())
    primary, followup = destination/'primary', destination/'dispatch-followup'
    for path in (primary, followup):
        path.mkdir(parents=True, exist_ok=True)
    for record in index['cases']:
        archive = evidence/record['archive']
        # Detect a changed archive between verification and extraction.
        if hashlib.sha256(archive.read_bytes()).hexdigest() != record['archive_sha256']:
            raise ValueError('Archive changed after verification: '+record['case'])
        target = followup if record['case'].startswith('accepted-set-') else primary
        with tarfile.open(archive) as stream:
            stream.extractall(target, filter='data')
    protocol = evidence.parent/'shared-figure5-protocol.json'
    shutil.copyfile(protocol, primary/'shared-conditions.json')
    plots = destination/'plots'
    subprocess.run([sys.executable, '-m', 'benchmarks.prism.adapted_report',
                    str(primary), '--out', str(plots)], check=True)
    if (followup/'accepted-set-rate8-s5').exists():
        subprocess.run([sys.executable, '-m', 'benchmarks.prism.dispatch_report',
                        str(primary), str(followup), '--out', str(plots)], check=True)
    if (primary/'native-limit-prism-original-slo').exists():
        subprocess.run([sys.executable, '-m', 'benchmarks.prism.native_limit_report',
                        str(primary), '--out', str(plots)], check=True)
    audit = json.loads((plots/'l4-diagnostic-audit.json').read_text())
    if audit['invalid']:
        raise ValueError('Rebuilt report contains invalid cases')
    result = {'verification': validation, 'primary_cases': len(audit['cases']),
              'sweep_coverage': audit['sweep_coverage'],
              'shared_conditions_sha256': hashlib.sha256(protocol.read_bytes()).hexdigest(),
              'scope': 'Rebuilds completed GPU case metrics and plots, including shared panel points. '
                       'Trace proxies, schematics, activation probes and incomplete attempt history '
                       'have separate evidence and are not recreated by this command.'}
    (destination/'rebuild-validation.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=Path('benchmarks/prism/results/evidence'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = rebuild(args.evidence, args.out)
    print(json.dumps({'verified_archives': result['verification']['cases_rebuilt'],
                      'primary_cases': result['primary_cases'], 'output': str(args.out)}))


if __name__ == '__main__':
    main()
