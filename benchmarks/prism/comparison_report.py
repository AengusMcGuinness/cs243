"""Report every matched Figure 5 comparison, including losses and parity limits."""
import collections
import json

from benchmarks.prism.metrics import parity


def comparisons(cases):
    groups=collections.defaultdict(dict)
    for c in cases:
        if c['case'].get('figure')!=5:
            continue
        key=(c['audit']['materialized_plan_sha256'],json.dumps(c['slos'],sort_keys=True),
             c['case']['gpus'],c['case']['panel'])
        mode=c['case']['mode']
        if mode in groups[key]:
            raise ValueError('Select one explicit trial per method/condition')
        groups[key][mode]=c
    records=[];counts=collections.defaultdict(collections.Counter);counted_pairs=set()
    for group in groups.values():
        prism=group.get('prism')
        if prism is None:
            continue
        spec=json.loads((prism['path']/'controlled-spec.json').read_text())
        for mode,baseline in sorted(group.items()):
            if mode=='prism':
                continue
            other=json.loads((baseline['path']/'controlled-spec.json').read_text())
            if any(spec[k]!=other[k] for k in ('capacity_bytes','slots','logical_slab_pages')):
                raise ValueError('Compared methods have different controlled memory/model geometry')
            core=('native_memory.py','native_cancel.py','replay.py','runtime.py','instrumentation.py',
                  'controlled.py','configure.py','metrics.py','native_preemption.py')
            source=[c['audit'].get('harness_sha256',{}) for c in (prism,baseline)]
            sources_known=all(all(name in hashes for name in core) for hashes in source)
            changed_core={name:{'prism':source[0][name],'baseline':source[1][name]}
                          for name in core if sources_known and source[0][name]!=source[1][name]}
            a,b=baseline['summary'],prism['summary']
            output=parity(baseline['requests'],prism['requests'])
            pair=(str(prism['path'].resolve()),str(baseline['path'].resolve()))
            count_pair=pair not in counted_pairs
            counted_pairs.add(pair)
            metrics={}
            for name in ('ttft_attainment','tpot_attainment'):
                delta=b[name]-a[name]
                outcome='higher' if delta>1e-12 else 'lower' if delta<-1e-12 else 'equal'
                metrics[name]={'baseline':a[name],'prism':b[name],
                               'difference_percentage_points':100*delta,'outcome':outcome}
                if count_pair and not changed_core:counts[mode][name+'_'+outcome]+=1
            complete=a['failed']==0 and b['failed']==0
            both_nonworse=all(v['outcome']!='lower' for v in metrics.values())
            any_higher=any(v['outcome']=='higher' for v in metrics.values())
            if count_pair and not changed_core:counts[mode]['matched_conditions']+=1
            if count_pair and not changed_core and complete and output['passed'] and sources_known:
                counts[mode]['complete_exact_output_pairs']+=1
                if both_nonworse and any_higher:
                    counts[mode]['complete_exact_output_pairs_with_nonworse_slos_and_one_higher']+=1
            records.append({'prism_case':prism.get('plot_case_id',prism['path'].name),
                'baseline_case':baseline.get('plot_case_id',baseline['path'].name),
                'source_cases':{'prism':prism['path'].name,'baseline':baseline['path'].name},
                'reused_trial_pair':not count_pair,
                'baseline':mode,'panel':prism['case']['panel'],
                'materialized_plan_sha256':prism['audit']['materialized_plan_sha256'],
                'gpus':prism['case']['gpus'],'capacity_bytes_per_gpu':spec['capacity_bytes'],
                'shared_core_hashes_match':not changed_core if sources_known else None,
                'changed_core_modules':changed_core,'included_in_matched_counts':not bool(changed_core),
                'request_sha256':{'prism':prism['audit']['request_sha256'],
                                  'baseline':baseline['audit']['request_sha256']},
                'complete_both':complete,'output_parity':output,'metrics':metrics,
                'wall_tokens_per_s':{'baseline':a['wall_tokens_per_s'],'prism':b['wall_tokens_per_s']},
                'interpretation':('Source versions differ: descriptive values only; excluded from matched comparison counts.'
                                  if changed_core else 'Single-trial observation; no significance claim. All offered requests remain in SLO denominators.')})
    return {'scope':'All available matched Figure 5 conditions; no best-result selection',
            'counting':'Counts deduplicate the same measured pair reused across panels; panel records retain all plotted points',
            'comparisons':records,'counts_by_baseline':dict(counts),
            'limitations':['Reduced grid and adapted baselines, one public trace window',
                           'Output parity and completion are separate from observed SLO differences',
                           'No repeated-trial uncertainty estimates or confirmed H100-to-L4 equivalence']}
