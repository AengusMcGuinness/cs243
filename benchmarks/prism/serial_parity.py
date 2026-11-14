"""Isolate allocator correctness from continuous-batch BF16 output variation.

Diagnostic only: serial replay changes the arrival process, so these measurements
must never be substituted for the original-SLO campaign's throughput/latency.
"""

import argparse
import asyncio
import json
from pathlib import Path

from benchmarks.prism.configure import command
from benchmarks.prism.metrics import parity
from benchmarks.prism.replay import materialize, replay
from benchmarks.prism.runtime import server
from benchmarks.prism.slos import reference_slos
from benchmarks.prism.workload import ARTIFACTS


def run(source, output, ids):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in Path(source).read_text().splitlines()]
    rows = [r for r in rows if r['id'] in ids]
    if {r['id'] for r in rows} != set(ids):
        raise ValueError('Missing diagnostic request IDs')
    slos = reference_slos(8)
    checks = []
    for architecture in ('medium', 'small'):
        results = {}
        for mode in ('static', 'elastic'):
            out = output / f'{architecture}-{mode}'
            out.mkdir()
            config = [{'model_name': 'model_1', 'model_path': ARTIFACTS['models'][architecture]['path'],
                       'tp_size': 1, 'init_placements': [{'gpu_ids': [0], 'on': True,
                                                        'max_memory_pool_size': 4}]}]
            path = out / 'models.json'
            path.write_text(json.dumps(config, indent=2) + '\n')
            tokens = materialize([{**r, 'model': 'model_1', 'offset_s': 0} for r in rows], config)
            measured = []
            with server(command(path.resolve(), 1, mode), out):
                for index, row in enumerate(tokens):
                    target = out / f'request-{index}.jsonl'
                    asyncio.run(replay([row], 'http://127.0.0.1:30000', slos, target))
                    measured += [json.loads(line) for line in target.read_text().splitlines()]
            results[mode] = measured
        check = {'architecture': architecture, **parity(results['static'], results['elastic'])}
        checks.append(check)
        (output / 'parity.json').write_text(json.dumps({
            'purpose': 'Serial allocator diagnostic; not original-arrival performance data',
            'checks': checks, 'passed': all(c['passed'] and c['common_success_coverage'] == 1 for c in checks)
        }, indent=2) + '\n')
        if not check['passed'] or check['common_success_coverage'] != 1:
            raise RuntimeError(f'Serial output parity failed: {check}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--id', action='append', required=True)
    args = parser.parse_args()
    run(args.source, args.out, args.id)
