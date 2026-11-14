"""Predeclared L4 figure adaptations. Private traces are never synthesized as real.

All timing results come from live inference. Missing paper experiments remain
explicitly unavailable. Short windows/synthetic mechanism probes are labelled.
"""
import argparse
import asyncio
import dataclasses
import json
import math
import random
import statistics
import time
import contextlib
from pathlib import Path
from benchmarks.prism.baseline_campaign import BASELINES,run_case as run_baseline
from benchmarks.prism.campaign import Case,run_case
from benchmarks.prism.configure import command, configuration as native_configuration
from benchmarks.prism.replay import materialize,replay,validate_context
from benchmarks.prism.runtime import prepare_runtime,server
from benchmarks.prism.slos import reference_slos,scaled_slos
from benchmarks.prism.workload import ARTIFACTS,ROOT,constant_workload,freeze,write_plan


def matrix():
    cases=[]
    # Same public artifact window for all systems. Historical factor 5, not a
    # new L4-calibrated SLO. Full original factor-1 results remain separate.
    for mode in ('static','prism')+BASELINES:
        for rate in (4,8,16,32):
            cases.append(dict(figure=5,panel='rate',mode=mode,replication=rate,slo_scale=5,duration=120))
        for metric in ('ttft','tpot'):
            for scale in (1,5,10):
                cases.append(dict(figure=5,panel='slo-'+metric,mode=mode,slo_scale=5,
                                  **{metric+'_scale':scale},duration=120))
        for gpus in (1,2,4):
            cases.append(dict(figure=5,panel='gpu',mode=mode,gpus=gpus,slo_scale=5,duration=120))
    for enabled in (False,True):
        for rate in (4,16):
            cases.append(dict(figure=7,panel='global-on' if enabled else 'global-off',mode='prism',
                              replication=rate,global_scheduler=enabled,all_resident=True,workers_per_gpu=5,
                              migration_threshold=.01,slo_scale=5,duration=180))
    for threshold in (0,.01,.05,.1):
        cases.append(dict(figure=15,panel='migration',mode='prism',migration_threshold=threshold,
                          slo_scale=5,duration=180))
    for name,values,panel in [('idle_threshold_s',(20,45,90),'idle'),
                              ('history_window_s',(20,60,120),'window')]:
        for value in values:
            cases.append(dict(figure=15,panel=panel,mode='prism',**{name:value},replication=16,
                              migration_threshold=.01,slo_scale=5,duration=180))
    for mode in ('static','elastic'):
        cases.append(dict(figure=6,panel='memory',mode=mode,duration=60,two_model=True,memory_budget_gib=18))
        for rate in range(4,33,4):
            cases.append(dict(figure=14,panel='constant',mode=mode,request_rate=rate,duration=60,two_model=True))
    for mode in ('elastic','local'):
        for scale in (1,2,3,4,5):
            cases.append(dict(figure=8,panel='arbitration',mode=mode,slo_scale=scale,duration=32,two_model=True))
    for i,case in enumerate(cases):
        # Selected from input arrivals before these phases ran: span the major
        # rank-10/model-4 demand increase, absent from the first 120 seconds.
        if case['figure']==5:case['trace_start_s']=150
        elif case['figure'] in (7,15):case['trace_start_s']=120
        if case['mode']=='prism':case.setdefault('migration_threshold',.01)
        case['name']=f"l4-fig{case['figure']:02d}-{case['panel']}-{case['mode']}-{i:03d}"
    return cases


def two_spec(out,slos,mode,prefill_profile=None,capacity_gib=19,model=None,local_dispatch_policy='one_per_model'):
    model=model or ARTIFACTS['models']['medium'];weight=math.ceil(model['weight_gib']*2**30)
    spec={'capacity_bytes':int(capacity_gib*2**30),'mode':mode,'logical_slab_pages':1,'migration_threshold':0,
          'prefill_profile':str(Path(prefill_profile).resolve()) if prefill_profile else None,
          'local_dispatch_policy':local_dispatch_policy,
          'slots':{f'model_{i}':{'weight_charge_bytes':weight,'ballast_bytes':model.get('ballast_bytes',0),
                   'scaled_kv_bytes_per_token':model['kv_bytes_per_token'],'tpot_s':slos[f'model_{i}']['tpot_s']}
                   for i in (1,2)}}
    path=out/'controlled-spec.json';path.write_text(json.dumps(spec,indent=2)+'\n')
    env={'PRISM_CONTROLLED_SPEC':str(path.resolve()),'PRISM_MEMORY_LEDGER':str((out/'memory-ledger').resolve()),
         'PRISM_BENCH_EVENT_FILE':str((out/'events.jsonl').resolve())}
    if mode=='local':env['PRISM_POLICY_SPEC']=str(path.resolve())
    return env,spec


def two_config(mode,capacity_gib=19,model=None):
    model=model or ARTIFACTS['models']['medium']
    weight=model['weight_gib'];pool=(capacity_gib-2*weight)/2 if mode=='static' else capacity_gib
    if pool<=0:raise ValueError('Two-model weights leave no KV capacity')
    return [{'model_name':f'model_{i}','model_path':model['path'],'tp_size':1,
             'init_placements':[{'gpu_ids':[0],'on':True,'max_memory_pool_size':pool}]} for i in (1,2)]


def two_prefill(output,model=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    configs=two_config('static',model=model)[:1]; configs[0]['init_placements'][0]['max_memory_pool_size']=4
    path=out/'models.json';path.write_text(json.dumps(configs,indent=2)+'\n')
    slos=reference_slos(8)
    rows=[{'id':f'prefill-{i}','model':'model_1','prompt':'Hello ','input_tokens':(128,512,1024)[i%3],
           'output_tokens':16,'offset_s':i*4} for i in range(12)]
    tokens=materialize(rows,configs);env,_=two_spec(out,slos,'static',model=model)
    with server(command(path.resolve(),1,'static'),out,env=env):
        asyncio.run(replay(tokens,'http://127.0.0.1:30000',slos,out/'requests.jsonl',duration=48))
    measured=[json.loads(l) for l in (out/'requests.jsonl').read_text().splitlines()]
    if len(measured)!=12 or not all(r['ok'] for r in measured):raise ValueError('Incomplete two-model prefill profile')
    speed=statistics.median(r['input_tokens']/r['ttft_s'] for r in measured)
    record={'status':'measured_dedicated_prefill','tokens_per_s':{'model_1':speed,'model_2':speed},
            'estimate':'Dedicated serial prompt/HTTP-TTFT; includes framework overhead; no SLO recalibration'}
    (out/'prefill-profile.json').write_text(json.dumps(record,indent=2)+'\n')


def two_workload(case):
    number=case['figure'];duration=case['duration']
    if number==14:
        return constant_workload(duration,case['request_rate'],2)
    rate=case.get('request_rate',2 if number==6 else 16)
    rows=[]
    for i in range(int(duration*rate)):
        offset=i/rate
        if number==6:
            # Explicit synthetic phase shift, chosen from the physical KV budget.
            model='model_1' if (i%4!=0 if offset<20 else i%20==0) else 'model_2'
            prompt,output=1024,512
        else:
            model=f'model_{i%2+1}';prompt=1024 if model=='model_1' else 128;output=128
        rows.append({'id':f'fig{number}-{i}','model':model,'prompt':'Hello ',
                     'input_tokens':prompt,'output_tokens':output,'offset_s':offset})
    return rows,{'source_identity':'Declared synthetic mechanism diagnostic, not private Arena-Chat data',
                 'duration_s':duration,'requests':len(rows),'aggregate_rate':rate,
                 'phase_change_s':20 if number==6 else None}


def run_two(case,out,prefill_profile,*,use_mps=False,model=None,max_running_requests=128,max_inflight=512,
            local_dispatch_policy='one_per_model'):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rows,meta=two_workload(case);validate_context(rows)
    capacity=case.get('memory_budget_gib',19)
    configs=(native_configuration(2,1,case['mode']) if case['figure']==14 and model is None
             else two_config(case['mode'],capacity,model))
    path=out/'models.json';path.write_text(json.dumps(configs,indent=2)+'\n')
    slos=reference_slos(8)
    if case['figure']==8:
        slos=scaled_slos(slos,case['slo_scale'],5,{'model_1':{'ttft':8}})
    else:slos=scaled_slos(slos,5,5)
    if case['figure']==14:
        # Overhead experiment measures the native allocator, without the
        # serialized controlled-budget adapter or disabled slab preallocation.
        env={'PRISM_BENCH_EVENT_FILE':str((out/'events.jsonl').resolve())}
    else:
        env,spec=two_spec(out,slos,case['mode'],prefill_profile,capacity,model,local_dispatch_policy)
    tokens=materialize(rows,configs);write_plan(rows,meta,out/'plan.jsonl')
    (out/'materialized-plan.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in tokens))
    (out/'effective-slos.json').write_text(json.dumps(slos,indent=2)+'\n')
    description=Case(case['name'],case['mode'],2,1,slo_scale=case.get('slo_scale',5),
                     figure=case['figure'],panel=case['panel'],request_rate=case.get('request_rate'),
                     model_profile=case.get('model_profile','llama-two-model-mechanism'),duration_s=case['duration'],
                     local_dispatch_policy=local_dispatch_policy,max_running_requests=max_running_requests,
                     max_inflight=max_inflight)
    (out/'case.json').write_text(json.dumps(dataclasses.asdict(description),indent=2)+'\n')
    (out/'adaptation.json').write_text(json.dumps(case,indent=2)+'\n')
    from benchmarks.prism.mps_runtime import mps,verify_clients
    with mps(out) if use_mps else contextlib.nullcontext({}) as mps_env:
        with server(command(path.resolve(),1,case['mode'],usable_gib=case.get('physical_usable_gib',19),
                            max_running_requests=max_running_requests),out,env={**env,**mps_env}):
            if use_mps:verify_clients(out,mps_env)
            summary=asyncio.run(replay(tokens,'http://127.0.0.1:30000',slos,out/'requests.jsonl',
                                      duration=case['duration'],max_inflight=max_inflight))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


def execute(case,out,prefill_profile,baseline_profile,two_profile,preempt_qlm=False,mps_mux=False):
    if case.get('two_model'):
        return run_two(case,out,two_profile)
    if case['mode'] in BASELINES:
        return run_baseline(case['mode'],out,baseline_profile,case['duration'],gpus=case.get('gpus',2),
                            replication=case.get('replication',1),slo_scale=case.get('slo_scale',5),
                            figure=case['figure'],panel=case['panel'],
                            preempt=preempt_qlm and case['mode']=='qlm-port',
                            ttft_scale=case.get('ttft_scale'),tpot_scale=case.get('tpot_scale'),
                            trace_start_s=case.get('trace_start_s',0),
                            use_mps=mps_mux and case['mode']=='muxserve-port')
    fields={f.name for f in dataclasses.fields(Case)}
    values={k:v for k,v in case.items() if k in fields}
    values.update(models=8,gpus=case.get('gpus',2),model_profile='controlled-pressure',duration_s=case['duration'])
    values.setdefault('workers_per_gpu',max(4,math.ceil(8/values['gpus'])))
    native=Case(**values)
    rows,meta=freeze(ROOT/'prism/benchmark/multi-model/real_trace.pkl',start=native.trace_start_s,
                     duration=case['duration'],replication=native.replication)
    return run_case(native,rows,meta,reference_slos(8),out,case['duration'],prefill_profile)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['matrix','two-prefill','run'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--figures',type=int,nargs='+')
    p.add_argument('--prefill-profile',default='results/controlled-preflight/prefill-profile.json')
    p.add_argument('--baseline-profile',default='results/baseline-profile/profile.json')
    p.add_argument('--two-profile',default='results/two-prefill/prefill-profile.json')
    p.add_argument('--preempt-qlm',action='store_true')
    p.add_argument('--mps-mux',action='store_true')
    p.add_argument('--continue-on-error',action='store_true')
    p.add_argument('--reuse-equivalent-conditions',action='store_true')
    p.add_argument('--group-matched-conditions',action='store_true')
    args=p.parse_args();cases=matrix()
    if args.figures:cases=[c for c in cases if c['figure'] in args.figures]
    if args.action=='matrix':
        args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(cases,indent=2)+'\n')
        print(f'{len(cases)} cases; offered duration {sum(c["duration"] for c in cases)/3600:.2f} h plus startup/drain')
        return
    prepare_runtime(ROOT/'prism',controlled=True)
    if args.action=='two-prefill':return two_prefill(args.out)
    # A saturated baseline first exposed stale global request state after HTTP
    # timeouts. Require an actual GPU disconnect/recovery test before sweeps.
    probe=args.out.parent/'cancellation-probe'
    if not (probe/'validation.json').exists():
        from benchmarks.prism.cancellation_probe import run as cancellation_probe
        cancellation_probe(probe,args.baseline_profile)
    if not json.loads((probe/'validation.json').read_text())['passed']:
        raise RuntimeError('Figure sweeps require successful cancellation GPU validation')
    if any(c['figure']==5 for c in cases):
        # Establish original-SLO outcomes with the corrected time-sharing driver
        # before any end-to-end point uses it. Earlier five-second runs remain.
        from benchmarks.prism.baseline_cadence import run_full
        run_full(args.out.parent/'baseline-cadence',args.baseline_profile)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.reuse_equivalent_conditions:
        from benchmarks.prism.equivalent_conditions import plan as shared_plan
        cases,sharing=shared_plan(cases)
        (args.out/'shared-conditions.json').write_text(json.dumps(sharing,indent=2)+'\n')
    manifests=args.out/'manifests';manifests.mkdir(exist_ok=True)
    phase='-'.join(str(n) for n in sorted({c['figure'] for c in cases}))
    (manifests/f'phase-{phase}.json').write_text(json.dumps(cases,indent=2)+'\n')
    (args.out/'matrix-all.json').write_text(json.dumps(matrix(),indent=2)+'\n')
    (args.out/'manifest.json').write_text(json.dumps(cases,indent=2)+'\n')
    if args.group_matched_conditions:
        from benchmarks.prism.campaign_order import matched_sets
        cases=matched_sets(cases)
        (args.out/'execution-order.json').write_text(json.dumps({
            'case_names':[c['name'] for c in cases],
            'seed':243,'condition_grid_changed':False,
            'reason':'Complete matched five-method sets before the fixed spending cutoff; default two/four-GPU sets first, one-GPU capacity stress last',
            'selection':'Only declared input settings determine order; completed trials are retained and skipped; no measured score enters ordering'
        },indent=2)+'\n')
    else:
        random.Random(243).shuffle(cases)
    for case in cases:
        out=args.out/case['name']
        if (out/'summary.json').exists():continue
        try:
            execute(case,out,args.prefill_profile,args.baseline_profile,args.two_profile,args.preempt_qlm,args.mps_mux)
            result={'case':case['name'],'status':'complete'}
        except Exception as exc:
            result={'case':case['name'],'status':'invalid','error':str(exc)}
        with (args.out/'status.jsonl').open('a') as sink:sink.write(json.dumps(result)+'\n')
        if result['status']!='complete' and not args.continue_on_error:raise RuntimeError(result)

if __name__=='__main__':main()
