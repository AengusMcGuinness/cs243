"""Force one real idle eviction under a declared five-GiB logical memory cap.

This is a targeted GPU correctness probe, not a replacement for the Figure 15
trace sweep. Each Qwen1.5B instance fits; both charged weight sets cannot fit.
"""
import asyncio
import dataclasses
import json
from pathlib import Path

from benchmarks.prism.campaign import Case
from benchmarks.prism.configure import command
from benchmarks.prism.controlled import configuration,write_runtime_spec
from benchmarks.prism.replay import materialize,replay
from benchmarks.prism.runtime import server
from benchmarks.prism.slos import reference_slos
from benchmarks.prism.workload import write_plan


def run(output,prefill_profile):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    slos=reference_slos(8);all_configs,plan=configuration(gpus=1,mode='prism',max_engines_per_gpu=8)
    configs=[]
    for name in ('model_1','model_4'):
        c=next(c for c in all_configs if c['model_name']==name)
        configs.append({**c,'init_placements':[{'gpu_ids':[0],'on':name=='model_1','max_memory_pool_size':5}]})
    config=out/'models.json';config.write_text(json.dumps(configs,indent=2)+'\n')
    spec_path=out/'controlled-spec.json'
    spec=write_runtime_spec(spec_path,plan,slos,'prism',str(Path(prefill_profile).resolve()))
    spec.update(capacity_bytes=5*2**30,migration_threshold=.01)
    weights=[spec['slots'][m]['weight_charge_bytes'] for m in ('model_1','model_4')]
    assert max(weights)<spec['capacity_bytes']<sum(weights)
    spec_path.write_text(json.dumps(spec,indent=2)+'\n')
    rows=[{'id':'first','model':'model_1','prompt':'Hello ','input_tokens':128,'output_tokens':512,'offset_s':0},
          {'id':'after-idle','model':'model_4','prompt':'Hello ','input_tokens':128,'output_tokens':32,'offset_s':12}]
    meta={'source_identity':'Declared synthetic idle-eviction correctness probe; not a paper workload',
          'duration_s':20,'requests':2,'idle_threshold_s':20,'global_poll_s':5,
          'memory_basis':'5 GiB enforced logical weights-plus-KV cap; each 3.016 GiB charged model fits individually, both cannot coexist'}
    write_plan(rows,meta,out/'plan.jsonl');tokens=materialize(rows,configs)
    (out/'materialized-plan.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in tokens))
    (out/'effective-slos.json').write_text(json.dumps(slos,indent=2)+'\n')
    (out/'case.json').write_text(json.dumps(dataclasses.asdict(Case(out.name,'prism',2,1,slo_scale=1,
        model_profile='controlled-idle-correctness-probe',workload='synthetic-idle-probe',
        duration_s=20,idle_threshold_s=20,migration_threshold=.01)),indent=2)+'\n')
    (out/'adaptation.json').write_text(json.dumps(meta,indent=2)+'\n')
    env={'PRISM_CONTROLLED_SPEC':str(spec_path.resolve()),'PRISM_POLICY_SPEC':str(spec_path.resolve()),
         'PRISM_MEMORY_LEDGER':str((out/'memory-ledger').resolve()),
         'PRISM_BENCH_EVENT_FILE':str((out/'events.jsonl').resolve()),
         'PRISM_IDLE_THRESHOLD_SECONDS':'20','PRISM_HISTORY_WINDOW_SECONDS':'60'}
    with server(command(config.resolve(),1,'prism',workers_per_gpu=2),out,env=env):
        summary=asyncio.run(replay(tokens,'http://127.0.0.1:30000',slos,out/'requests.jsonl',duration=20))
    requests=[json.loads(l) for l in (out/'requests.jsonl').read_text().splitlines()]
    events=[json.loads(l) for l in (out/'events.jsonl').read_text().splitlines()]
    evictions=[e for e in events if e['kind']=='paper_idle_eviction' and e['model']=='model_1']
    activations=[e for e in events if e['kind']=='controlled_residency' and e['model']=='model_4']
    releases=[e for e in events if e['kind']=='controlled_release' and e['owner'].endswith(':model_1')]
    errors=[e for e in events if e['kind']=='paper_policy_error']
    first=next(r for r in requests if r['id']=='first')
    finish=first.get('server_timing',{}).get('finish_timestamp')
    gap=evictions[0]['wall_s']-finish if finish is not None and evictions else None
    ordering=bool(evictions and releases and activations and
                  evictions[0]['wall_s']<=releases[0]['wall_s']<=activations[0]['wall_s'])
    passed=summary['successful']==2 and len(evictions)==1 and ordering and gap is not None and gap>=14.5 and not errors
    validation={'passed':passed,'successful':summary['successful'],'idle_evictions':evictions,
                'source_release_before_destination_residency':ordering,
                'observed_seconds_after_first_native_finish':gap,
                'minimum_gap_basis':'20-second idle threshold minus 5-second polling resolution and 0.5-second clock tolerance',
                'policy_errors':errors,'scope':meta['source_identity'],'no_slo_recalibration':True}
    (out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    if not passed:raise RuntimeError('Idle-eviction GPU validation failed; inspect saved records')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return validation


if __name__ == '__main__':
    import argparse
    from benchmarks.prism.runtime import prepare_runtime
    from benchmarks.prism.workload import ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    args = parser.parse_args()
    prepare_runtime(ROOT / 'prism', controlled=True)
    run(args.out, args.profile)
