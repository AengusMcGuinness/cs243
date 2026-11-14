"""Share one trial across identical Figure 5 panel settings, never as replication."""
import collections
import hashlib
import json
from pathlib import Path


def condition(case):
    allowed={'name','figure','panel','mode','gpus','replication','slo_scale','ttft_scale',
             'tpot_scale','duration','trace_start_s','migration_threshold'}
    if case['figure']!=5 or set(case)-allowed:
        raise ValueError('Only the audited Figure 5 condition schema can share trials')
    scale=case.get('slo_scale',5)
    return {'figure':5,'mode':case['mode'],'gpus':case.get('gpus',2),
            'replication':case.get('replication',1),'duration':case['duration'],
            'trace_start_s':case.get('trace_start_s',0),
            'ttft_scale':scale if case.get('ttft_scale') is None else case['ttft_scale'],
            'tpot_scale':scale if case.get('tpot_scale') is None else case['tpot_scale'],
            'migration_threshold':case.get('migration_threshold',0),
            'models':8,'model_profile':'controlled-pressure'}


def plan(cases):
    groups=collections.defaultdict(list)
    for case in cases:groups[json.dumps(condition(case),sort_keys=True)].append(case)
    execution=[];aliases=[]
    for key,group in groups.items():
        source=min(group,key=lambda c:c['name'])
        execution.append(source)
        for case in group:
            if case['name']!=source['name']:
                aliases.append({'plot_case':case,'source_case':source,
                                'condition_sha256':hashlib.sha256(key.encode()).hexdigest()})
    return execution,{'plot_points':len(cases),'unique_experiments':len(execution),'aliases':aliases,
        'selection':'Lexicographically first case name within exactly equal settings, independent of results',
        'scope':'One trial supplies repeated panel settings; aliases are not independent measurements or replications',
        'reason':'Preserve the full declared grid within the unchanged nightly budget after correctness repairs'}


def expand(cases,roots):
    by_path={c['path'].resolve():c for c in cases};expanded=list(cases);records=[]
    for root in roots:
        root=Path(root);manifest=root/'shared-conditions.json'
        if not manifest.exists():continue
        saved=json.loads(manifest.read_text())
        for alias in saved['aliases']:
            target=alias['plot_case'];source_description=alias['source_case']
            expected=condition(source_description)
            if condition(target)!=expected:
                raise ValueError('A shared plot point changes the experimental condition')
            digest=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
            if digest!=alias['condition_sha256']:raise ValueError('Shared condition digest mismatch')
            source=by_path.get((root/source_description['name']).resolve())
            record={'plot_case':target['name'],'source_case':source_description['name'],
                    'condition_sha256':digest,'independent_trial':False,
                    'status':'supported' if source else 'source_not_completed'}
            if source:
                if (root/target['name']).resolve() in by_path:
                    raise ValueError('Both an independent trial and an alias exist for one plot point')
                actual=source['case']
                if actual['models']!=8 or actual['model_profile']!='controlled-pressure':
                    raise ValueError('Shared source has a different model mapping')
                actual_settings={'name':source_description['name'],'figure':actual['figure'],
                    'panel':actual['panel'],'mode':actual['mode'],'gpus':actual['gpus'],
                    'replication':actual['replication'],'slo_scale':actual['slo_scale'],
                    'ttft_scale':actual.get('ttft_scale'),'tpot_scale':actual.get('tpot_scale'),
                    'duration':source['meta']['duration_s'],'trace_start_s':source['meta'].get('start_s',0),
                    'migration_threshold':actual.get('migration_threshold',0)}
                if condition(actual_settings)!=expected:
                    raise ValueError('Measured source differs from declared shared condition')
                description={**actual,**{k:v for k,v in target.items() if k not in ('duration',)}}
                description.update(ttft_scale=target.get('ttft_scale'),tpot_scale=target.get('tpot_scale'))
                record.update(request_sha256=source['audit']['request_sha256'],
                              materialized_plan_sha256=source['audit']['materialized_plan_sha256'])
                expanded.append({**source,'case':description,'plot_case_id':target['name'],
                                 'measurement_reuse':record})
            records.append(record)
    return expanded,records
