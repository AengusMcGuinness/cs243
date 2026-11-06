#!/usr/bin/env python3
"""Independently validate recovered trace-run system evidence, without CUDA.

Run against the directory containing CONFIG.json, RUN_ORDER.json, and cases/.
--runtime-source selects the frozen runtime-source/ directory from the final
archive (default: this checkout). No sealed run artifacts are rewritten.
HTTP failures are reported separately; they do not by themselves falsify
geometry/budget invariants. Pending writes, pins, commands, and leases are
allowed at the timed boundary and remain charged to their respective budgets.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import random
import shlex
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from benchmarks.trace_workload import validate_plan
from benchmarks.validate_campaign import signature, prom

GPU_BYTES = 4 * 1024**3
STORE_BYTES = 6 * 1024**3
STAGING_BYTES = 2 * 1024**3
MODELS = ('llama', 'qwen')
LABELS = ('static', 'independent', 'joint-fresh', 'joint-pooled')
HASH = re.compile(r'[0-9a-f]{64}\Z')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def numeric(value, *, minimum=0):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum


class Audit:
    def __init__(self):
        self.errors, self.unknowns, self.checks, self.artifacts = [], [], {}, {}

    def check(self, name, condition, detail=''):
        self.checks[name] = self.checks.get(name, True) and bool(condition)
        if not condition:
            self.errors.append(f'{name}: {detail or "failed"}')
        return bool(condition)

    def unknown(self, name, detail):
        self.unknowns.append(f'{name}: {detail}')

    def read(self, path):
        try:
            data = json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f'nonfinite JSON constant {value}')))
            if not isinstance(data, dict):
                raise ValueError('JSON object required')
            self.artifacts[str(path)] = sha(path)
            return data
        except (OSError, ValueError, TypeError) as error:
            self.check(f'file {path}', False, str(error))
            return None

    def report(self):
        return {'valid': not self.errors, 'fully_observed': not self.unknowns,
                'checks': self.checks, 'errors': self.errors, 'unknowns': self.unknowns,
                'artifact_sha256': self.artifacts}


def source_file(runtime, recorded_path, config):
    path = Path(recorded_path)
    if path.is_absolute():
        path = path.relative_to(Path(config['environment']['BENCH_REPO_ROOT']))
    if '..' in path.parts:
        raise ValueError('source path escapes runtime directory')
    return runtime / path


def inspect_geometry(run, model, audit, expected_sources, *, suffix=''):
    path = run / f'geometry-{model}{suffix}.json'
    raw = audit.read(path)
    if raw is None:
        return None
    try:
        audit.check(f'{path.name} single worker', len(raw['results']) == 1)
        value = raw['results'][0]
        signature(value)  # Require every actual geometry field.
        audit.check(f'{path.name} source matches freeze', value['source_sha256'] == expected_sources)
        tensors = value['tensors']
        audit.check(f'{path.name} nonempty groups/tensors', bool(value['groups']) and bool(tensors))
        audit.check(f'{path.name} BF16 tensors', all(t['dtype'] == 'torch.bfloat16' for t in tensors))
        audit.check(f'{path.name} tensor byte geometry', all(
            numeric(t['bytes_per_block'], minimum=1) and all(type(n) is int and n > 0 for n in t['block_shape'])
            and math.prod(t['block_shape']) * 2 == t['bytes_per_block'] for t in tensors))
        dense = sum(t['bytes_per_block'] for t in tensors)
        audit.check(f'{path.name} dense geometry', dense == value['dense_bytes_per_bundle'])
        audit.check(f'{path.name} actual logical capacity',
                    type(value['num_blocks']) is int and value['num_blocks'] > 0
                    and value['logical_tensor_bytes'] == value['num_blocks'] * dense)
        audit.check(f'{path.name} 16-token groups', all(g['spec']['block_size'] == 16 for g in value['groups']))
        scheduler = value.get('scheduler')
        if not scheduler or any(scheduler.get(name) is None for name in
                                ['enable_chunked_prefill', 'max_num_batched_tokens', 'max_num_seqs', 'async_scheduling']):
            audit.unknown(f'{path.name} scheduler', 'one or more actual scheduler fields were not captured')
        else:
            audit.check(f'{path.name} synchronous scheduler', scheduler['async_scheduling'] is False)
            audit.check(f'{path.name} max sequences', scheduler['max_num_seqs'] == 32)
        cpu = value.get('worker_cpu')
        if not cpu or cpu.get('visible_vcpus') is None or not cpu.get('allowed_cpus'):
            audit.unknown(f'{path.name} CPU', 'actual CPU visibility/affinity was not captured')
        else:
            audit.check(f'{path.name} CPU metadata', type(cpu['visible_vcpus']) is int
                        and cpu['visible_vcpus'] > 0 and len(set(cpu['allowed_cpus'])) == len(cpu['allowed_cpus'])
                        and all(type(n) is int and n >= 0 for n in cpu['allowed_cpus']))
        return value
    except (KeyError, TypeError, ValueError, IndexError) as error:
        audit.check(f'{path.name} schema', False, str(error))
        return None


def compare_geometry(actual, reference, audit, name):
    audit.check(f'{name} geometry equal', signature(actual) == signature(reference))
    for field in ['scheduler', 'worker_cpu']:
        if actual.get(field) and reference.get(field):
            audit.check(f'{name} {field} equal', actual[field] == reference[field])
        else:
            audit.unknown(f'{name} {field}', 'equality cannot be established from missing fields')


def sampling(run, audit):
    result = {'scope': '1-Hz whole-GPU and benchmark process-tree samples; startup/transient peaks may be missed'}
    gpu, malformed = [], 0
    path = run / 'gpu_memory_mib.csv'
    try:
        for line in path.read_text().splitlines():
            try:
                clock, value = map(float, line.split(','))
                if not numeric(clock, minimum=1) or not numeric(value):
                    raise ValueError('invalid sample')
                gpu.append(value)
            except ValueError:
                malformed += 1
        audit.check('GPU samples present', bool(gpu))
        result.update(gpu_sample_count=len(gpu), malformed_gpu_sample_rows=malformed,
                      whole_gpu_peak_mib=max(gpu) if gpu else None)
        audit.artifacts[str(path)] = sha(path)
    except OSError as error:
        audit.check('GPU sample file', False, str(error))
    rows, bad = [], 0
    path = run / 'resources.jsonl'
    try:
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('object required')
                rows.append(row)
            except (ValueError, TypeError):
                bad += 1
        audit.check('resource samples present', bool(rows))
        rss = [r['rss_kib'] for r in rows if numeric(r.get('rss_kib'))]
        pss = [r['pss_kib'] for r in rows if numeric(r.get('pss_kib'))]
        audit.check('process-tree RSS samples present', bool(rss))
        if not pss:
            audit.unknown('process-tree PSS', 'no complete readable process-tree PSS sample')
        result.update(resource_sample_count=len(rows), malformed_resource_rows=bad,
                      process_tree_rss_peak_mib=max(rss) / 1024 if rss else None,
                      process_tree_pss_peak_mib=max(pss) / 1024 if pss else None,
                      complete_pss_samples=len(pss), unreadable_process_samples=sum(bool(r.get('unreadable_pids')) for r in rows))
        names = sorted({g.get('name') for r in rows for g in r.get('gpus', []) if g.get('name')})
        result['gpu_names'] = names
        for r in rows:
            for g in r.get('gpus', []):
                audit.check('sampled GPU use fits reported device', numeric(g.get('used_mib'))
                            and numeric(g.get('total_mib'), minimum=1) and g['used_mib'] <= g['total_mib'])
        audit.artifacts[str(path)] = sha(path)
    except OSError as error:
        audit.check('resource sample file', False, str(error))
    return result


def adapter_snapshot(run, tag, config, fingerprints, audit):
    path = run / f'hybrid_metrics_{tag}.json'
    value = audit.read(path)
    if value is None:
        return None
    try:
        settings = value['settings']
        audit.check(f'{tag} catalog settings', settings == [config['store_admission_bytes'], config['namespace']])
        audit.check(f'{tag} catalog occupancy', numeric(value['occupied_and_reserved_bytes'])
                    and value['occupied_and_reserved_bytes'] <= settings[0])
        audit.check(f'{tag} model Store floor', value['model_store_floor_bytes'] == config['model_store_floor_bytes'])
        budget = value['budget_audit']
        audit.check(f'{tag} one budget audit', len(budget) == 1)
        for field in ['peak_committed_bytes', 'peak_resident_bytes']:
            audit.check(f'{tag} {field} fits KV cap', numeric(budget[0][field]) and budget[0][field] <= GPU_BYTES)
        models, leases = value['models'], value['growth_leases']
        audit.check(f'{tag} expected resident models', {r[0] for r in models} == set(fingerprints.values())
                    and len(models) == len(fingerprints))
        audit.check(f'{tag} nonnegative residency/leases', all(numeric(row[1]) for row in models + leases))
        audit.check(f'{tag} growth lease owners', len({row[0] for row in leases}) == len(leases)
                    and all(row[0] in fingerprints.values() for row in leases))
        committed = sum(row[1] for row in models + leases)
        audit.check(f'{tag} current committed fits KV cap', committed <= GPU_BYTES)
        native = value['native_samples']
        audit.check(f'{tag} both native samples', set(native) == set(fingerprints.values()))
        by_model = {row[0]: row[1] for row in models}
        for identity in fingerprints.values():
            sample = native[identity]
            pool = sample['pool']
            counters = sample['physical_mapping_counters']
            audit.check(f'{tag} {identity[:10]} native counters available',
                        sample['physical_map_unmap_counters_available'] is True)
            audit.check(f'{tag} {identity[:10]} mapped residency', numeric(pool['total_mapped_bytes'])
                        and pool['total_mapped_bytes'] == by_model[identity])
            bundle = pool['page_size_bytes'] * pool['num_layers'] * pool['num_kv_buffers']
            audit.check(f'{tag} {identity[:10]} calibrated native page size',
                        bundle == config['model_costs'][identity]['page_bundle_bytes'] == counters['page_bundle_bytes'])
            audit.check(f'{tag} {identity[:10]} native counter arithmetic',
                        all(type(counters[k]) is int and counters[k] >= 0 for k in
                            ['mapped_page_bundles_total', 'unmapped_page_bundles_total', 'mapped_bytes_total', 'unmapped_bytes_total'])
                        and counters['mapped_bytes_total'] == counters['mapped_page_bundles_total'] * bundle
                        and counters['unmapped_bytes_total'] == counters['unmapped_page_bundles_total'] * bundle)
        states = value['objects_by_state']
        audit.check(f'{tag} object state counts', set(states) <= {'pending', 'ready', 'deleting'}
                    and all(type(n) is int and n >= 0 for n in states.values()))
        audit.check(f'{tag} nonnegative read pins', type(value['active_read_pins']) is int and value['active_read_pins'] >= 0)
        staged = {name: number for name, number in value['counters'].items() if name.endswith('.staging_bytes')}
        audit.check(f'{tag} pending PUT staging bounded', all(numeric(n) and n <= STAGING_BYTES for n in staged.values()))
        master = run / f'master_metrics_{tag}.prom'
        total, allocated = prom(master, 'master_total_capacity_bytes'), prom(master, 'master_allocated_bytes')
        audit.check(f'{tag} actual Store capacity', total == STORE_BYTES)
        audit.check(f'{tag} actual Store allocation', numeric(allocated) and allocated <= STORE_BYTES)
        audit.artifacts[str(master)] = sha(master)
        return {'peak_committed_bytes': budget[0]['peak_committed_bytes'],
                'peak_resident_bytes': budget[0]['peak_resident_bytes'], 'current_committed_bytes': committed,
                'occupied_and_reserved_bytes': value['occupied_and_reserved_bytes'],
                'master_total_capacity_bytes': total, 'master_allocated_bytes': allocated,
                'in_flight_work': {'active_read_pins': value['active_read_pins'],
                    'pending_objects': states.get('pending', 0), 'deleting_objects': states.get('deleting', 0),
                    'pending_commands': value['commands_by_state'].get('pending', 0),
                    'growth_leases': leases, 'staged_put_bytes_by_model': staged},
                'native_samples': native, 'counters': value['counters']}
    except (KeyError, TypeError, ValueError, IndexError, OSError) as error:
        audit.check(f'{tag} snapshot evidence', False, str(error))
        return None


def assess_case(root, case, campaign, runtime, expected_sources):
    audit = Audit()
    case_id = case['id']
    directory = root / 'cases' / case_id
    run = directory / 'multi' / case['mode']
    reference = root / 'cases' / f'w{case["window"]}-static' / 'multi' / 'baseline'
    result = {'case': case, 'run': str(run), 'baseline': str(reference), 'terminal_case': False}
    manifest = audit.read(directory / 'CASE.json')
    if manifest:
        audit.check('CASE matches frozen RUN_ORDER', manifest.get('case') == case)
        result['terminal_case'] = manifest.get('status') in {'completed', 'failed'}
        audit.check('case has terminal manifest', result['terminal_case'], str(manifest.get('status')))
        if result['terminal_case']:
            try:
                start, end = manifest['started'], manifest['ended']
                audit.check('case clocks ordered', start['wall_ns'] > 0 and end['wall_ns'] >= start['wall_ns']
                            and end['monotonic_ns'] >= start['monotonic_ns'])
                elapsed = (end['monotonic_ns'] - start['monotonic_ns']) / 1e9
                audit.check('case elapsed consistent', abs(elapsed - manifest['runner_elapsed_s']) <= 1e-6)
                code = manifest['runner_exit_code']
                audit.check('terminal status agrees with exit', type(code) is int and
                            (manifest['status'] == 'completed') == (code == 0))
                result['runner'] = {'status': manifest['status'], 'exit_code': code, 'elapsed_s': elapsed}
            except (KeyError, TypeError, ValueError) as error:
                audit.check('terminal case proof', False, str(error))
    launch = audit.read(directory / 'launch.json')
    if launch:
        audit.check('launch matches frozen case', launch == case)
    configuration = audit.read(run / 'hybrid-config.json')
    fingerprints = audit.read(run / 'model-fingerprints.json')
    actual, expected = {}, {}
    for model in MODELS:
        actual[model] = inspect_geometry(run, model, audit, expected_sources)
        expected[model] = inspect_geometry(reference, model, audit, expected_sources)
        after = inspect_geometry(run, model, audit, expected_sources, suffix='-after_trace')
        if actual[model] is not None and expected[model] is not None:
            compare_geometry(actual[model], expected[model], audit, f'{model} vs static')
        if actual[model] is not None and after is not None:
            compare_geometry(after, actual[model], audit, f'{model} after trace')
        if actual[model] is not None:
            layout = case['environment'][f'BENCH_{model.upper()}_LAYOUT']
            audit.check(f'{model} requested actual layout', actual[model]['cache_layout'] in
                        {layout, 'KVCacheLayout.' + layout})
    if all(actual.values()):
        audit.check('workers have identical source', actual['llama']['source_sha256'] == actual['qwen']['source_sha256'])
        for field in ['scheduler', 'worker_cpu']:
            if actual['llama'].get(field) and actual['qwen'].get(field):
                audit.check(f'workers have matching {field}', actual['llama'][field] == actual['qwen'][field])
        result['actual_geometry'] = actual
        if case['mode'] == 'baseline':
            capacities = {m: actual[m]['logical_tensor_bytes'] for m in MODELS}
            audit.check('static actual KV fits common cap', sum(capacities.values()) <= GPU_BYTES
                        and all(0 < n <= GPU_BYTES // 2 for n in capacities.values()))
            result['static_logical_tensor_bytes'] = capacities
    if configuration is not None and fingerprints is not None:
        try:
            env = case['environment']
            audit.check('two valid model fingerprints', len(fingerprints) == 2
                        and set(fingerprints) == {env['BENCH_LLAMA_MODEL'], env['BENCH_QWEN_MODEL']}
                        and len(set(fingerprints.values())) == 2
                        and all(isinstance(v, str) and HASH.fullmatch(v) for v in fingerprints.values()))
            baseline_fingerprints = audit.read(reference / 'model-fingerprints.json')
            audit.check('model fingerprints match static', fingerprints == baseline_fingerprints)
            checks = {'gpu_kv_bytes': GPU_BYTES, 'store_segment_bytes_total': STORE_BYTES,
                      'staging_bytes_per_engine': STAGING_BYTES, 'hard_gpu_budget': True,
                      'costs_are_calibrated': True, 'restore_mode': 'packed',
                      'restore_staging_mode': case['staging'], 'restore_assembly_mode': case['assembly'],
                      'reclaim_order': case['reclaim_order'], 'restore_staging_prewarm_bytes': 0,
                      'store_admission_mode': env['BENCH_STORE_ADMISSION_MODE'],
                      'model_floor_bytes': int(env['BENCH_MODEL_FLOOR_BYTES']),
                      'model_store_floor_bytes': int(env['BENCH_MODEL_STORE_FLOOR_BYTES']),
                      'return_horizon_s': float(env['BENCH_RETURN_HORIZON_S']),
                      'get_timeout_s': float(env['BENCH_GET_TIMEOUT_S']),
                      'policy': 'joint' if case['mode'] == 'joint' else 'independent'}
            for name, value in checks.items():
                audit.check(f'config {name}', configuration.get(name) is value if type(value) is bool
                            else configuration.get(name) == value)
            audit.check('Store admission headroom', configuration['store_admission_bytes'] == STORE_BYTES * 4 // 5)
            audit.check('Store floors fit admission cap', configuration['model_store_floor_bytes'] * 2
                        <= configuration['store_admission_bytes'])
            mooncake = configuration['mooncake']
            audit.check('same-host Store protocol/contribution', mooncake['protocol'] == 'tcp'
                        and mooncake['global_segment_size'] * 2 == STORE_BYTES
                        and mooncake['local_buffer_size'] == STAGING_BYTES)
            costs = audit.read(source_file(runtime, env['BENCH_COSTS'], campaign))
            audit.check('calibration matches frozen model map', costs is not None and
                        configuration['model_costs'] == {identity: costs[identity] for identity in fingerprints.values()})
            for identity in fingerprints.values():
                entry = configuration['model_costs'][identity]
                audit.check(f'{identity[:10]} calibrated costs', all(numeric(entry.get(name)) for name in
                    ['prefill_ms_per_page', 'restore_ms_per_page', 'demote_ms_per_page'])
                    and type(entry.get('page_bundle_bytes')) is int and entry['page_bundle_bytes'] > 0
                    and entry.get('calibration_trials', 0) >= 3 and bool(entry.get('calibration_source')))
            overlay = ast.dump(ast.parse('c.update(c.get("model_costs", {}).get(self.model, {}))').body[0].value)
            connector = ast.parse((runtime / 'hybrid_cache/connector.py').read_text())
            audit.check('frozen source applies per-model cost overlay', any(
                ast.dump(node) == overlay for node in ast.walk(connector) if isinstance(node, ast.Call)))
            result['calibration'] = {'configured_by_fingerprint': configuration['model_costs'],
                'applied_costs_directly_observed': False,
                'evidence': 'Model-specific overlay is verified from frozen connector source/config; worker RPC does not expose applied costs.'}
            commands = (run / 'command.txt').read_text().splitlines()
            audit.check('two server commands', len(commands) == 2)
            for model, command in zip(MODELS, commands):
                tokens = shlex.split(command)
                audit.check(f'{model} command uses frozen model', env[f'BENCH_{model.upper()}_MODEL'] in tokens)
                audit.check(f'{model} command synchronous', '--no-async-scheduling' in tokens)
                for flag, wanted in [('--max-num-seqs', env['BENCH_MAX_NUM_SEQS']),
                                     ('--max-model-len', env['BENCH_MAX_MODEL_LEN']),
                                     ('--kv-cache-memory-bytes', str(GPU_BYTES // 2 if case['mode'] == 'baseline' else GPU_BYTES))]:
                    audit.check(f'{model} command {flag}', flag in tokens and tokens[tokens.index(flag) + 1] == wanted)
                if case['mode'] != 'baseline':
                    identity = fingerprints[env[f'BENCH_{model.upper()}_MODEL']]
                    audit.check(f'{model} worker fingerprint environment', f'HYBRID_MODEL_FINGERPRINT={identity}' in tokens)
            audit.artifacts[str(run / 'command.txt')] = sha(run / 'command.txt')
            if case['mode'] != 'baseline':
                result['adapter_snapshots'] = {tag: adapter_snapshot(run, tag, configuration, fingerprints, audit)
                                               for tag in ['before_trace', 'after_trace']}
        except (KeyError, TypeError, ValueError, IndexError, OSError) as error:
            audit.check('configuration evidence', False, str(error))
    trace_plan = audit.read(run / 'trace-plan.json')
    replay = audit.read(run / 'trace-replay' / 'result.json')
    if trace_plan is not None:
        try:
            validate_plan(trace_plan)
            audit.check('case plan hash matches freeze', trace_plan['sha256'] == case['plan_sha256'])
        except (ValueError, TypeError, KeyError) as error:
            audit.check('case plan validity', False, str(error))
    if replay:
        audit.check('client result identifies frozen case', replay.get('plan_sha256') == case['plan_sha256']
                    and replay.get('label') == case['label'])
        if manifest:
            audit.check('manifest result hash agrees', manifest.get('plan_sha256') == replay.get('plan_sha256'))
            audit.check('manifest summary agrees', manifest.get('trace_summary') == replay.get('summary'))
        requests = replay.get('requests', [])
        result['http_outcomes'] = {'offered_records': len(requests),
            'successful_records': sum(r.get('ok') is True for r in requests),
            'failed_or_rejected_records': sum(r.get('ok') is not True for r in requests),
            'statuses': dict(Counter(str(r.get('status', 'missing')) for r in requests)),
            'reported_summary': replay.get('summary'),
            'note': 'HTTP failures are performance outcomes; client population/parity is checked separately.'}
    result['sampling'] = sampling(run, audit)
    result.update(audit.report())
    return result


def validate(root, *, runtime_source=REPO, host_record=None):
    root, runtime = Path(root), Path(runtime_source)
    audit = Audit()
    config = audit.read(root / 'CONFIG.json')
    order = audit.read(root / 'RUN_ORDER.json')
    result = {'schema': 'optimization-trace-system-validation-v1', 'root': str(root),
              'runtime_source': str(runtime), 'validator_sha256': sha(__file__), 'cases': [],
              'helper_sha256': {name: sha(REPO / name) for name in
                               ['benchmarks/trace_workload.py', 'benchmarks/validate_campaign.py']},
              'limits': {'gpu_kv_bytes': GPU_BYTES, 'store_bytes': STORE_BYTES,
                         'staging_bytes_per_engine': STAGING_BYTES},
              'limitations': ['No GPU work is run by this validator.',
                  'Pending background work is reported without adding an untimed drain.',
                  'Successful geometry/budget checks do not establish SLO attainment or full output parity.',
                  'Worker RPC does not directly expose applied cost coefficients; frozen source/config checks are distinguished.',
                  'Three prespecified trace windows are not repeated trials of one workload.']}
    if config is not None and order is not None:
        try:
            audit.check('campaign schema', config['schema'] == 'optimization-trace-campaign-v1')
            audit.check('seed and creation proof agree', config['seed'] == order['seed'] == 243
                        and config['created'] == order['created'])
            audit.check('four frozen labels', set(config['labels']) == set(LABELS) and len(config['labels']) == 4)
            plans = {entry['window']: entry for entry in config['plans']}
            audit.check('three frozen windows', set(plans) == {1, 2, 3})
            cases = order['cases']
            wanted = {f'w{window}-{label}' for window in [1, 2, 3] for label in LABELS}
            audit.check('exact twelve frozen case IDs', len(cases) == 12 and {c['id'] for c in cases} == wanted)
            audit.check('recorded order positions', [c['position'] for c in cases] == list(range(1, 13)))
            frozen_order = [f'w{window}-{label}' for window in [1, 2, 3] for label in LABELS]
            random.Random(243).shuffle(frozen_order)
            audit.check('case order matches prespecified seed', [c['id'] for c in cases] == frozen_order)
            source = config['source_sha256']
            audit.check('nonempty frozen source map', bool(source) and all(HASH.fullmatch(v) for v in source.values()))
            for name, digest in source.items():
                path = source_file(runtime, name, config)
                audit.check(f'frozen source {name}', path.is_file() and sha(path) == digest,
                            'missing or changed frozen source; pass --runtime-source for the recovered archive')
            expected_sources = {Path(name).name: digest for name, digest in source.items()
                                if len(Path(name).parts) == 2 and Path(name).parts[0] == 'hybrid_cache'
                                and Path(name).suffix == '.py'}
            audit.check('worker source map covered', bool(expected_sources))
            for window, plan in plans.items():
                path = source_file(runtime, plan['path'], config)
                data = audit.read(path)
                if data is not None:
                    validate_plan(data)
                    audit.check(f'frozen window {window} hashes', data['sha256'] == plan['sha256']
                                and sha(path) == plan['file_sha256'])
            for case in cases:
                audit.check(f'{case["id"]} plan references window', case['plan_sha256'] == plans[case['window']]['sha256'])
                expected_mode = 'baseline' if case['label'] == 'static' else 'independent' if case['label'] == 'independent' else 'joint'
                audit.check(f'{case["id"]} mode agrees', case['mode'] == expected_mode)
                pooled = case['label'] == 'joint-pooled'
                audit.check(f'{case["id"]} treatment agrees with label', case['staging'] == ('pooled' if pooled else 'fresh')
                            and case['assembly'] == ('buffer' if pooled else 'numpy')
                            and case['reclaim_order'] == ('global_first' if pooled else 'local_first'))
                try:
                    row = assess_case(root, case, config, runtime, expected_sources)
                except (KeyError, TypeError, ValueError, IndexError, OSError) as error:
                    row = {'case': case, 'terminal_case': False, 'valid': False, 'fully_observed': False,
                           'errors': [f'unparseable case evidence: {error}'], 'unknowns': [], 'checks': {}, 'artifact_sha256': {}}
                result['cases'].append(row)
        except (KeyError, TypeError, ValueError, IndexError, OSError) as error:
            audit.check('campaign proof schema', False, str(error))
    host_path = root / 'HOST.json'
    if not host_path.is_file() and host_record:
        host_path = Path(host_record)
    if host_path.is_file():
        host = audit.read(host_path)
        result['host'] = host
        if host:
            identity = host.get('instance_id', host.get('InstanceId', host.get('instanceId')))
            audit.check('recorded physical instance', isinstance(identity, str) and identity.startswith('i-'))
            if host_record and Path(host_record) != host_path:
                declared_host = audit.read(Path(host_record))
                if declared_host:
                    audit.check('on-host identity agrees with launch record',
                                identity == declared_host.get('instance_id'))
                    audit.check('on-host instance type agrees with launch record',
                                host.get('instanceType', host.get('instance_type')) == declared_host.get('instance_type'))
                    audit.check('on-host CPU agrees with launch record',
                                host.get('visible_vcpus') == declared_host.get('visible_vcpus'))
            for row in result['cases']:
                for model, value in row.get('actual_geometry', {}).items():
                    observed = value.get('worker_cpu', {}).get('visible_vcpus')
                    declared = host.get('visible_vcpus')
                    if declared is not None and observed is not None:
                        audit.check(f'{row["case"]["id"]} {model} host CPU agrees', observed == declared)
    else:
        audit.unknown('physical host', 'HOST.json absent; pass --host-record for a separately captured instance record')
    result['operational_warnings'] = []
    if (root / 'CAMPAIGN_STATE.json').is_file():
        state = audit.read(root / 'CAMPAIGN_STATE.json')
        result['operational_campaign_state'] = state
        if state and state.get('campaign_exit_code') not in (None, 0):
            result['operational_warnings'].append(
                'Campaign exit was nonzero; checkpoint/operational failure is separate from independently checked system evidence.')
    if (root / 'FINAL_STATUS.txt').is_file():
        result['operational_final_status'] = (root / 'FINAL_STATUS.txt').read_text()
        audit.artifacts[str(root / 'FINAL_STATUS.txt')] = sha(root / 'FINAL_STATUS.txt')
    result['campaign'] = audit.report()
    result['planned_cases'] = len(order.get('cases', [])) if order else None
    result['terminal_cases'] = sum(row['terminal_case'] for row in result['cases'])
    result['complete'] = (result['planned_cases'] == len(result['cases']) == result['terminal_cases'] == 12)
    result['geometry_and_budget_verified_cases'] = sum(row['valid'] for row in result['cases'])
    result['all_system_checks_valid'] = (result['complete'] and not audit.errors
                                         and all(row['valid'] for row in result['cases']))
    result['fully_observed'] = not audit.unknowns and all(row['fully_observed'] for row in result['cases'])
    result['system_comparison_valid'] = result['all_system_checks_valid'] and result['fully_observed']
    result['http_failed_or_rejected_records'] = sum(row.get('http_outcomes', {}).get('failed_or_rejected_records', 0)
                                                     for row in result['cases'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--runtime-source', type=Path, default=REPO)
    parser.add_argument('--host-record', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.root, runtime_source=args.runtime_source, host_record=args.host_record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({name: result[name] for name in ['planned_cases', 'terminal_cases', 'complete',
                     'geometry_and_budget_verified_cases', 'all_system_checks_valid', 'fully_observed',
                     'system_comparison_valid', 'http_failed_or_rejected_records']}, indent=2))
    if not result['system_comparison_valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
