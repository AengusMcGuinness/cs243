"""Order the unchanged Figure 5 grid in matched sets under a fixed deadline."""
import json
import random
from collections import defaultdict

from benchmarks.prism.equivalent_conditions import condition


def matched_sets(cases, seed=243):
    groups = defaultdict(list)
    for case in cases:
        common = condition(case)
        # Scheduling mode and its method-specific migration setting differ
        # intentionally; workload, capacity, model profile, and SLOs match.
        common.pop('mode')
        common.pop('migration_threshold')
        groups[json.dumps(common, sort_keys=True)].append(case)
    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)
    def priority(key):
        value = json.loads(key)
        default = (value['replication'] == 1 and
                   value['ttft_scale'] == value['tpot_scale'] == 5)
        if default and value['gpus'] == 2:
            return 0
        if default and value['gpus'] == 4:
            return 1
        return 3 if value['gpus'] == 1 else 2
    keys.sort(key=priority)
    result = []
    for key in keys:
        group = sorted(groups[key], key=lambda c: c['name'])
        rng.shuffle(group)
        result.extend(group)
    return result
