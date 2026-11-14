"""Measured baseline profiling and matched original-SLO controlled runs."""
import argparse
import asyncio
import dataclasses
import json
import statistics
import contextlib
from pathlib import Path
from benchmarks.prism.activation import lifecycle
from benchmarks.prism.campaign import Case
from benchmarks.prism.configure import command
from benchmarks.prism.controlled import configuration, resample, write_runtime_spec
from benchmarks.prism.replay import materialize, replay
from benchmarks.prism.runtime import prepare_runtime, server
from benchmarks.prism.slos import reference_slos, scaled_slos
from benchmarks.prism.workload import ROOT, EIGHT_RANKS, freeze, read_trace, write_plan

BASELINES=('muxserve-port','qlm-port','serverless-port')


def control_error_audit(output):
    """Keep runtime errors fatal, distinguishing our own process teardown."""
    output = Path(output)
    cleanup = json.loads((output / 'process-cleanup.json').read_text())
    boundary = cleanup.get('cleanup_started_monotonic_s')
    errors = [json.loads(line) for line in (output / 'events.jsonl').read_text().splitlines()
              if json.loads(line).get('kind') == 'baseline_error']
    measured, teardown = [], []
    for error in errors:
        timestamp = error.get('monotonic_s')
        # Missing timing must never make an error disappear from validation.
        after = (isinstance(boundary, (int, float)) and isinstance(timestamp, (int, float))
                 and timestamp >= boundary and 'parent_returncode_before' in cleanup
                 and cleanup['parent_returncode_before'] is None)
        (teardown if after else measured).append(error)
    record = {'cleanup_started_monotonic_s': boundary,
              'measurement_errors': measured, 'teardown_errors': teardown,
              'scope': 'Exclude only errors emitted after harness-owned teardown began with a live server'}
    (output / 'control-error-audit.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def environment(out,plan,slos,mode,profile=None,controller_interval_s=None):
    path=out/'controlled-spec.json'
    value=write_runtime_spec(path,plan,slos,'prism' if mode!='muxserve-port' else 'elastic')
    value.update(baseline=mode,baseline_profile=str(Path(profile).resolve()) if profile else None)
    path.write_text(json.dumps(value,indent=2)+'\n')
    env={'PRISM_CONTROLLED_SPEC':str(path.resolve()),'PRISM_BASELINE_SPEC':str(path.resolve()),
            'PRISM_MEMORY_LEDGER':str((out/'memory-ledger').resolve()),
            'PRISM_BENCH_EVENT_FILE':str((out/'events.jsonl').resolve()),
            'PRISM_BASELINE_STATE':str((out/'baseline-state').resolve())}
    if mode in ('qlm-port','serverless-port') and controller_interval_s is not None:
        import math
        if not math.isfinite(controller_interval_s) or controller_interval_s<=0:
            raise ValueError('Controller interval must be positive and finite')
        env['PRISM_CONTROLLER_INTERVAL_SECONDS']=str(controller_interval_s)
    return env


def profile(output,preflight):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    configs,plan=configuration(); slos=reference_slos(8)
    selected=[next(c for c in configs if c['model_name']==m) for m in ('model_1','model_2','model_3')]
    for i,c in enumerate(selected):
        c['init_placements']=[{'gpu_ids':[0],'on':i==0,'max_memory_pool_size':16}]
    config=output/'models.json'; config.write_text(json.dumps(selected,indent=2)+'\n')
    env=environment(output,plan,slos,'serverless-port')
    loads={m:[] for m in ('model_1','model_2','model_3')}
    with server(command(config.resolve(),1,'prism',global_scheduler=False),output,env=env):
        current='model_1'
        for repeat in range(3):
            for target in ('model_2','model_3','model_1'):
                lifecycle('http://127.0.0.1:30000','deactivate',current)
                elapsed,result=lifecycle('http://127.0.0.1:30000','activate',target)
                loads[target].append(elapsed); current=target
                with (output/'activation.jsonl').open('a') as sink:
                    sink.write(json.dumps({'model':target,'elapsed_s':elapsed,'repeat':repeat,'native_result':result})+'\n')
    # The artifact contains only ten minutes. Use disjoint model ranks as an
    # offline output-length prior; do not use evaluation requests or outputs.
    history,digest=read_trace(ROOT/'prism/benchmark/multi-model/real_trace.pkl')
    lengths=[r.output_len for r in history if int(r.adapter_dir.rsplit('-',1)[1]) not in EIGHT_RANKS]
    if not lengths: raise ValueError('No disjoint workload profile')
    metadata={'source_sha256':digest,'excluded_ranks':EIGHT_RANKS,'requests':len(lengths),
              'method':'Pooled output lengths from non-evaluation model ranks in the bundled trace'}
    base=json.loads((Path(preflight)/'prefill-profile.json').read_text())
    models={}
    for representative in loads:
        measured=[json.loads(l) for l in (Path(preflight)/f'{representative}-static/requests.jsonl').read_text().splitlines()]
        if not measured or not all(r['ok'] for r in measured): raise ValueError('Invalid GPU profile')
        decode=statistics.median(r['tpot_s'] for r in measured)
        repo=next(s['proposed_repo'] for s in plan['slots'] if s['slot']==representative)
        for slot in (s for s in plan['slots'] if s['proposed_repo']==repo):
            models[slot['slot']]={'decode_s':decode,'decode_tokens_per_s':1/decode,
                'prefill_tokens_per_s':base['tokens_per_s'][slot['slot']],
                'output_mean':statistics.mean(lengths),'output_std':statistics.pstdev(lengths),
                'output_upper_bound':4096,'load_s':statistics.median(loads[representative])}
    record={'status':'measured_common_backend_profile','models':models,'workload_history':metadata,
            'limitations':['Serial 16-output-token decode profile; batch throughput/epsilon not fitted',
                           'Conservative 4096-token context upper bound, not future request outputs',
                           'Reusable CPU-preloaded engine activation, not cold process startup']}
    (output/'profile.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def run_case(mode,output,profile_path,duration=600, *, gpus=2, replication=1, slo_scale=1,
             preempt=False, figure=None, panel=None,ttft_scale=None,tpot_scale=None,use_mps=False,
             trace_start_s=0,controller_interval_s=1,max_running_requests=128,max_inflight=512):
    if mode not in BASELINES: raise ValueError('Unknown baseline')
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    base_mode='local' if mode=='muxserve-port' else 'prism'
    configs,plan=configuration(gpus=gpus,mode='elastic' if mode=='muxserve-port' else 'prism',
                               max_engines_per_gpu=max(4,8//gpus))
    rows,metadata=freeze(ROOT/'prism/benchmark/multi-model/real_trace.pkl',start=trace_start_s,
                         duration=duration,replication=replication)
    rows,resampling=resample(rows,plan['slots']); metadata.update(controlled_resampling=resampling,source_requests=metadata['requests'],requests=len(rows),
                                                                         model_profile='controlled-pressure')
    slos=scaled_slos(reference_slos(8),slo_scale if ttft_scale is None else ttft_scale,
                    slo_scale if tpot_scale is None else tpot_scale)
    write_plan(rows,metadata,output/'plan.jsonl')
    config=output/'models.json'; config.write_text(json.dumps(configs,indent=2)+'\n')
    tokens=materialize(rows,configs)
    (output/'materialized-plan.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in tokens))
    case=Case(f'baseline-{mode}-s{slo_scale}',mode,8,gpus,replication=replication,slo_scale=slo_scale,
              model_profile='controlled-pressure',figure=figure,panel=panel,duration_s=duration,
              ttft_scale=ttft_scale,tpot_scale=tpot_scale,trace_start_s=trace_start_s,
              max_running_requests=max_running_requests,max_inflight=max_inflight,
              workers_per_gpu=max(4,8//gpus))
    (output/'case.json').write_text(json.dumps(dataclasses.asdict(case),indent=2)+'\n')
    (output/'effective-slos.json').write_text(json.dumps(slos,indent=2)+'\n')
    env=environment(output,plan,slos,mode,profile_path,controller_interval_s)
    if preempt:
        if mode!='qlm-port': raise ValueError('Preemption is specific to QLM')
        env['PRISM_BASELINE_PREEMPT']='1'
        env['PRISM_BASELINE_KV_TRANSPORT']='cpu-kv'
    (output/'baseline-method.json').write_text(json.dumps({'mode':mode,'preemption':preempt,
        'kv_transport':'CPU KV via host tmpfs' if preempt else 'drain',
        'profile':str(profile_path),'mps':use_mps,
        'controller_interval_s':controller_interval_s if mode in ('qlm-port','serverless-port') else None,
        'controller_interval_basis':'ServerlessLLM source polls at 1 s; QLM 1 s is a declared solver-bounded adaptation, not a recovered paper parameter'},indent=2)+'\n')
    from benchmarks.prism.mps_runtime import mps
    if use_mps and mode!='muxserve-port':raise ValueError('MPS only for the MuxServe port')
    with mps(output) if use_mps else contextlib.nullcontext({}) as mps_env:
        with server(command(config.resolve(),gpus,base_mode,workers_per_gpu=max(4,8//gpus),
                            max_running_requests=max_running_requests),output,env={**env,**mps_env}):
            if use_mps:
                from benchmarks.prism.mps_runtime import verify_clients
                verify_clients(output,mps_env)
            summary=asyncio.run(replay(tokens,'http://127.0.0.1:30000',slos,output/'requests.jsonl',1,
                                      duration=duration,max_inflight=max_inflight))
    errors=control_error_audit(output)['measurement_errors']
    if errors: raise RuntimeError(f'Baseline control failure: {errors}')
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def hardware_profile(output,profile_path):
    """QLM section 6 calls for a batch hardware profile, not serial throughput.

    Profile the fixed maximum group size (10) before evaluation, using synthetic
    prompts and no evaluation outputs. Retain the serial smoke profile separately.
    """
    import copy
    from benchmarks.prism.metrics import summarize
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    base=json.loads(Path(profile_path).read_text());record=copy.deepcopy(base)
    configs,plan=configuration();slos=reference_slos(8)
    for model in ('model_1','model_2','model_3'):
        case=out/model;case.mkdir()
        config=[copy.deepcopy(next(c for c in configs if c['model_name']==model))]
        weight=next(s['scaled_reference_weights_gib'] for s in plan['slots'] if s['slot']==model)
        config[0]['init_placements']=[{'gpu_ids':[0],'on':True,'max_memory_pool_size':16-weight}]
        path=case/'models.json';path.write_text(json.dumps(config,indent=2)+'\n')
        rows=materialize([{'id':f'{model}-batch-{i}','model':model,'prompt':'Hello ',
                         'input_tokens':128,'output_tokens':256,'offset_s':0} for i in range(10)],config)
        env=environment(case,plan,slos,'muxserve-port')
        with server(command(path.resolve(),1,'static'),case,env=env):
            asyncio.run(replay(rows,'http://127.0.0.1:30000',slos,case/'requests.jsonl'))
        requests=[json.loads(l) for l in (case/'requests.jsonl').read_text().splitlines()]
        if len(requests)!=10 or not all(r['ok'] for r in requests):raise ValueError('Incomplete batched hardware profile')
        stats=summarize(requests,slos)
        intervals=[b-a for r in requests for a,b in zip(
            [r['server_timing']['prefill_finish_timestamp'],*r['server_decode_timestamps'][:-1]],
            r['server_decode_timestamps']) if b>a]
        if len(intervals)!=2550:raise ValueError('Incomplete per-token hardware profile')
        decode=statistics.median(intervals)
        inefficiency=max(1,statistics.mean(r['tpot_s'] for r in requests)/decode)
        repo=next(s['proposed_repo'] for s in plan['slots'] if s['slot']==model)
        for slot in (s for s in plan['slots'] if s['proposed_repo']==repo):
            record['models'][slot['slot']].update(decode_s=decode,inefficiency=inefficiency,
                decode_tokens_per_s=stats['active_tokens_per_s'],profile_batch_size=10)
        (case/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    record['hardware_profile']={'batch_size':10,'input_tokens':128,'output_tokens':256,
        'source':'dedicated live GPU inference before evaluation',
        'inefficiency':'mean native TPOT / median native inter-token interval, bounded below by 1',
        'throughput':'generated tokens / union of successful service intervals'}
    record['limitations']=[x for x in record['limitations'] if not x.startswith('Serial 16-')]
    record['limitations'].append('One fixed batch size; no workload-specific throughput curve fit')
    (out/'profile.json').write_text(json.dumps(record,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['profile','hardware-profile','run'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--preflight',type=Path,default=Path('results/controlled-preflight'))
    parser.add_argument('--profile',type=Path,default=Path('results/baseline-profile/profile.json'))
    parser.add_argument('--duration',type=float,default=600)
    parser.add_argument('--modes',nargs='+',choices=BASELINES,default=list(BASELINES))
    parser.add_argument('--preempt-qlm',action='store_true')
    parser.add_argument('--mps-mux',action='store_true')
    parser.add_argument('--controller-interval-s',type=float,default=1)
    args=parser.parse_args()
    prepare_runtime(ROOT/'prism',controlled=True)
    if args.action=='profile': profile(args.out,args.preflight)
    elif args.action=='hardware-profile':hardware_profile(args.out,args.profile)
    else:
        for mode in args.modes: run_case(mode,args.out/f'{mode}-s1-r0',args.profile,args.duration,
                                       preempt=args.preempt_qlm and mode=='qlm-port',
                                       use_mps=args.mps_mux and mode=='muxserve-port',
                                       controller_interval_s=args.controller_interval_s)

if __name__=='__main__': main()
