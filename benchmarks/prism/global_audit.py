"""Offline global-placement checks and arrival-weighted memory-share estimates.

The public controller divides weights-subtracted capacity by its outstanding
model requests. Here GPU arrival IDs and native completion clocks reconstruct
GPU-assigned outstanding work even when that controller is disabled. Requests
still waiting at the global router are outside this reconstruction.
"""
import collections
import heapq
import json
import math

from benchmarks.prism.metrics import parity


def memory_at_arrival(events, requests, epoch, duration, capacity_bytes, gpus, bin_s=5):
    finish={r['id']:(r['server_timing']['finish_timestamp'] if r['ok']
                    else epoch+r['end_s']) for r in requests}
    resident={};outstanding={};ending=[];bins=collections.defaultdict(list)
    counts=collections.Counter();points=[]
    for e in sorted(events,key=lambda e:e['wall_s']):
        now=e['wall_s'];kind=e['kind']
        while ending and ending[0][0]<=now:
            end,rid=heapq.heappop(ending)
            outstanding.pop(rid,None)
        if kind=='controlled_residency':
            resident[e['gpu'],f"{e['pid']}:{e['model']}"]=e['weight_charge_bytes']
        elif kind=='controlled_release':
            resident.pop((e['gpu'],e['owner']),None)
        elif kind=='gpu_arrival' and 0<=now-epoch<duration:
            valid=[]
            for rid in e['request_ids']:
                if rid not in finish:
                    counts['unknown_arrival_ids']+=1;continue
                if finish[rid]<=now:
                    counts['arrival_after_recorded_completion']+=1;continue
                if rid in outstanding:
                    counts['repeated_or_rerouted_arrival_ids']+=1
                else:
                    heapq.heappush(ending,(finish[rid],rid))
                outstanding[rid]=e['gpu'];valid.append(rid)
            if not valid:continue
            n=sum(g==e['gpu'] for g in outstanding.values())
            weights=sum(v for (g,_),v in resident.items() if g==e['gpu'])
            shared=capacity_bytes-weights
            if shared<0:raise ValueError('Resident weight charges exceed controlled capacity')
            per_request=shared/n
            b=int((now-epoch)//bin_s)
            bins[e['gpu'],b].extend([per_request]*len(valid))
            points.append({'offset_s':now-epoch,'gpu':e['gpu'],'incoming_requests':len(valid),
                           'outstanding_requests':n,'resident_weight_bytes':weights,
                           'kv_capacity_bytes':shared,'bytes_per_outstanding_request':per_request})
            counts['arrival_ids_included']+=len(valid)
    series={str(g):[{'offset_s':b*bin_s,'arrivals':len(bins[g,b]),
                    'mean_bytes_per_request':sum(bins[g,b])/len(bins[g,b]) if bins[g,b] else 0}
                   for b in range(math.ceil(duration/bin_s))] for g in range(gpus)}
    return {'definition':'(controlled capacity - resident weight charges) / GPU-assigned outstanding requests at arrival',
            'aggregation':f'Arrival-weighted means in {bin_s}-second bins; zero means no included arrivals, not exhausted capacity',
            'completion_clock':'Native finish for successes; client timeout/end for failed requests',
            'limitation':'Excludes requests still waiting at the global router; logical capacity excludes runtime overhead',
            'counts':dict(counts),'series':series,'samples':points}


def case_memory(case):
    root=case['path'];clock=json.loads((root/'requests.replay.json').read_text())
    spec=json.loads((root/'controlled-spec.json').read_text())
    return memory_at_arrival(case['events'],case['requests'],clock['wall_epoch_s'],
                             case['meta']['duration_s'],spec['capacity_bytes'],case['case']['gpus'])


def comparisons(cases):
    groups=collections.defaultdict(dict)
    for c in cases:
        if c['case'].get('figure')!=7:continue
        key=(c['case']['replication'],c['case']['gpus'])
        state=c['case']['global_scheduler']
        if state in groups[key]:raise ValueError('Repeated global-ablation trial requires explicit selection')
        groups[key][state]=c
    rows=[]
    for (rate,gpus),group in sorted(groups.items()):
        if set(group)!={False,True}:continue
        off,on=group[False],group[True]
        if off['audit']['materialized_plan_sha256']!=on['audit']['materialized_plan_sha256'] or off['slos']!=on['slos']:
            raise ValueError('Global ablation must use identical request plans and SLOs')
        fields=('models','gpus','all_resident','workers_per_gpu','model_profile','idle_threshold_s',
                'history_window_s','migration_threshold','duration_s','trace_start_s')
        if any(off['case'][f]!=on['case'][f] for f in fields):
            raise ValueError('Global ablation changes more than controller enablement')
        for name in ('models.json','controlled-spec.json'):
            if json.loads((off['path']/name).read_text())!=json.loads((on['path']/name).read_text()):
                raise ValueError('Global ablation has different initial placement or memory policy')
        core=('runtime.py','native_policy.py','paper_policy.py','native_memory.py','native_cancel.py',
              'controlled.py','replay.py','metrics.py','instrumentation.py')
        hashes=[c['audit'].get('harness_sha256',{}) for c in (off,on)]
        known=all(all(name in h for name in core) for h in hashes)
        if known and any(hashes[0][name]!=hashes[1][name] for name in core):
            raise ValueError('Global ablation has different shared runtime implementations')
        rows.append({'rate_multiplier':rate,'gpus':gpus,'off_case':off['path'].name,'on_case':on['path'].name,
                     'identical_initial_configuration':True,'shared_core_hashes_match':True if known else None,
                     'plan_sha256':off['audit']['materialized_plan_sha256'],
                     'request_sha256':{k:c['audit']['request_sha256'] for k,c in [('off',off),('on',on)]},
                     'output_parity':parity(off['requests'],on['requests']),
                     'metrics':{metric:{'off':off['summary'][metric],'on':on['summary'][metric],
                                'on_minus_off':on['summary'][metric]-off['summary'][metric]}
                                for metric in ('successful','failed','ttft_attainment','tpot_attainment',
                                               'mean_ttft_s','mean_tpot_s','wall_tokens_per_s')},
                     'interpretation':'All offered requests in SLO denominators; success-only latency means; one trial, no uncertainty estimate'})
    return rows
