"""Find equivalent conditions already repeated across the predeclared panels."""
import collections
import hashlib
import itertools
import json
import statistics

from benchmarks.prism.metrics import parity


def audit(cases):
    groups=collections.defaultdict(list)
    for c in cases:
        if c['case'].get('figure') not in (5,15):continue
        config=json.loads((c['path']/'models.json').read_text())
        spec=json.loads((c['path']/'controlled-spec.json').read_text())
        description={k:v for k,v in c['case'].items()
                     if k not in ('name','panel','slo_scale','ttft_scale','tpot_scale','per_model_scales','repeat')}
        # Compare actual thresholds, not whether a factor was explicit/defaulted.
        slos={k:v for k,v in c['slos'].items() if not k.startswith('_')}
        core=('runtime.py','native_policy.py','paper_policy.py','native_memory.py','native_cancel.py',
              'controlled.py','replay.py','metrics.py','instrumentation.py','native_baselines.py',
              'baseline_policy.py','native_preemption.py')
        source=c['audit'].get('harness_sha256',{})
        if any(name not in source for name in core):continue
        condition={'description':description,'effective_slos':slos,'models':config,'memory_policy':spec,
                   'plan_sha256':c['audit']['materialized_plan_sha256'],
                   'controller_interval_s':c['audit']['controller_interval_s'],
                   'runtime_source':{name:source[name] for name in core}}
        key=json.dumps(condition,sort_keys=True)
        groups[key].append(c)
    rows=[]
    for key,group in groups.items():
        if len(group)<2:continue
        metrics={}
        for name in ('ttft_attainment','tpot_attainment','successful','mean_ttft_s','mean_tpot_s','wall_tokens_per_s'):
            values=[c['summary'][name] for c in group]
            finite=[v for v in values if v is not None]
            metrics[name]={'values':values,'mean':statistics.mean(finite) if finite else None,
                           'min':min(finite,default=None),'max':max(finite,default=None)}
        rows.append({'condition_sha256':hashlib.sha256(key.encode()).hexdigest(),
                     'figure':group[0]['case']['figure'],'mode':group[0]['case']['mode'],
                     'cases':[c['path'].name for c in group],'metrics':metrics,
                     'output_parity':[{'left':a['path'].name,'right':b['path'].name,**parity(a['requests'],b['requests'])}
                                      for a,b in itertools.combinations(group,2)]})
    return {'equivalent_condition_groups':rows,
            'basis':'Same materialized plan, effective SLOs, initial configuration, memory policy, case settings and shared runtime hashes; panel/name/factor spelling ignored',
            'limitations':['These are repeated conditions already present in the grid, not a new independently randomized replication campaign',
                           'Observed ranges are descriptive; no population confidence intervals or significance claim',
                           'Latency means condition on success; completion and parity are reported separately']}
