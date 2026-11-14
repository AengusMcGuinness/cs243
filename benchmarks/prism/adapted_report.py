"""Audited raw diagnostics for the L4 adaptations, separate from parity-gated figures.

No paper measurements or expected gains are imported. Concurrent BF16 output
parity is reported explicitly; these plots do not override the strict exporter.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
from benchmarks.prism.metrics import summarize, parity, percentile
from benchmarks.prism.slos import reference_slos, scaled_slos

LABELS={'static':'S-Partition adaptation','elastic':'Elastic fixed placement',
        'local':'Prism local policy','prism':'Prism policy adaptation',
        'muxserve-port':'MuxServe port','qlm-port':'QLM port','serverless-port':'ServerlessLLM port'}
COLORS={'static':'#9467bd','elastic':'#e69f00','local':'#009e73','prism':'#1675be',
        'muxserve-port':'#d55e00','qlm-port':'#cc79a7','serverless-port':'#555555'}


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def normalized_arrival_rates(plan,duration,bin_s,reference_rate):
    counts=collections.Counter((r['model'],int(r['offset_s']//bin_s)) for r in plan
                               if 0<=r['offset_s']<duration)
    return {model:[(b*bin_s,counts[model,b]/min(bin_s,duration-b*bin_s)/reference_rate)
                   for b in range(math.ceil(duration/bin_s))]
            for model in sorted({r['model'] for r in plan})}


def verify_reference_slos(case, slos):
    """Check numeric thresholds against the pinned artifact and declared factors."""
    base = reference_slos(case.get('models', 8))
    scale = case.get('slo_scale', 5)
    ttft = case.get('ttft_scale') if case.get('ttft_scale') is not None else scale
    tpot = case.get('tpot_scale') if case.get('tpot_scale') is not None else scale
    overrides = case.get('per_model_scales', {})
    if case.get('figure') == 8:
        ttft, tpot, overrides = scale, 5, {'model_1': {'ttft': 8}}
    elif case.get('figure') in (6, 14):
        ttft, tpot, overrides = 5, 5, {}
    expected = scaled_slos(base, ttft, tpot, overrides)
    actual_values = {k: v for k, v in slos.items() if not k.startswith('_')}
    expected_values = {k: v for k, v in expected.items() if not k.startswith('_')}
    if actual_values.keys() != expected_values.keys():
        raise ValueError('SLO model slots differ from the pinned reference table')
    for model, values in expected_values.items():
        if actual_values[model].keys() != values.keys() or any(
                not isinstance(actual_values[model][metric], (int, float)) or
                not math.isclose(actual_values[model][metric], value, rel_tol=1e-12, abs_tol=0)
                for metric, value in values.items()):
            raise ValueError(f'Numeric SLO differs from pinned reference and declared factors: {model}')
    metadata = slos.get('_metadata', {})
    for key in ('kind', 'source_commit', 'source_sha256', 'l4_recalibrated'):
        if metadata.get(key) != base['_metadata'][key]:
            raise ValueError(f'SLO provenance differs from pinned reference: {key}')
    return {'numeric_thresholds_verified': True,
            'reference_source_sha256': base['_metadata']['source_sha256'],
            'applied_scales': expected['_metadata']['applied_scales'],
            'l4_recalibrated': False,
            'paper_v3_numeric_match': 'not verified; public artifact table used'}


def read_case(path):
    path=Path(path);case=json.loads((path/'case.json').read_text())
    if (path/'invalidation.json').exists():
        raise ValueError(f'Explicitly invalidated experiment: {(path/"invalidation.json").read_text()}')
    if not (path/'summary.json').exists():return None
    cleanup=path/'process-cleanup.json'
    if cleanup.exists() and json.loads(cleanup.read_text()).get('parent_returncode_before') is not None:
        raise ValueError('Serving process died before benchmark cleanup')
    plan=jsonl(path/'materialized-plan.jsonl');requests=jsonl(path/'requests.jsonl')
    meta=json.loads((path/'plan.meta.json').read_text())
    slos=json.loads((path/'effective-slos.json').read_text())
    wanted={r['id']:r for r in plan};seen={r['id']:r for r in requests}
    if len(wanted)!=len(plan) or len(seen)!=len(requests) or wanted.keys()!=seen.keys():
        raise ValueError(f'Incomplete/duplicate offered request accounting: {path}')
    for r in requests:
        p=wanted[r['id']]
        if r['model']!=p['model']:raise ValueError('Model identity mismatch')
        if r['ok'] and (r['input_tokens']!=len(p['input_ids']) or r['output_tokens']!=p['output_tokens']
                         or len(r['output_ids'])!=p['output_tokens']):raise ValueError('Token accounting mismatch')
        if r['ok']:
            timing=r['server_timing'];timestamps=r['server_decode_timestamps']
            first,last=timing['prefill_finish_timestamp'],timing['finish_timestamp']
            if (not all(isinstance(t,(int,float)) and math.isfinite(t) for t in [first,last,*timestamps]) or last<first or
                len(timestamps)!=r['output_tokens']-1 or
                any(a>b for a,b in zip([first,*timestamps],[*timestamps,last]))):
                raise ValueError('Incomplete or inconsistent native token timestamps')
            if r['output_tokens']>1 and not math.isclose(r['tpot_s'],(last-first)/(r['output_tokens']-1),abs_tol=1e-9):
                raise ValueError('TPOT differs from native first/last token clocks')
            if not math.isclose(r['ttft_s'],r['service_ttft_s']+r['client_lag_s'],abs_tol=1e-8):
                raise ValueError('TTFT excludes intended-arrival/client delay')
            if 'e2e_s' in r and (not math.isfinite(r['e2e_s']) or r['e2e_s']<0 or
                    not math.isclose(r['e2e_s'],r['end_s']-r['offset_s'],abs_tol=1e-8)):
                raise ValueError('E2E differs from intended arrival to HTTP stream completion')
    if slos.get('_metadata',{}).get('kind')!='authors_reference_absolute':
        raise ValueError('Unexpected SLO calibration in fixed-reference report')
    slo_audit=verify_reference_slos(case,slos)
    events=jsonl(path/'events.jsonl') if (path/'events.jsonl').exists() else []
    errors=[e for e in events if e['kind'] in ('paper_policy_error','baseline_error')]
    if errors:raise ValueError(f'Controller error in purported completed case: {path}')
    budgets=[e for e in events if e['kind']=='controlled_admission_budget']
    if any(not math.isclose(e['effective_available_bytes'],
                           max(0,min(e['native_available_bytes'],e['logical_unmapped_bytes'])),abs_tol=1)
           for e in budgets):
        raise ValueError('Admission headroom disagrees with the native/logical budget bounds')
    adaptation=json.loads((path/'adaptation.json').read_text()) if (path/'adaptation.json').exists() else {}
    summary=summarize(requests,slos,offered_duration=meta['duration_s'])
    completed=[r for r in requests if r['ok']]
    e2e=[r['e2e_s'] for r in completed if 'e2e_s' in r]
    summary.update(mean_e2e_s=sum(e2e)/len(e2e) if e2e else None,
                   p95_e2e_s=percentile(e2e,.95),
                   p99_tpot_s=percentile([r['tpot_s'] for r in completed if r.get('tpot_s') is not None],.99),
                   e2e_measured_successes=len(e2e),
                   active_requests_per_s=len(completed)/summary['active_duration_s'] if summary['active_duration_s'] else None)
    per_model={m:summarize([r for r in requests if r['model']==m],slos,
                         offered_duration=meta['duration_s']) for m in sorted({r['model'] for r in requests})}
    request_digest=hashlib.sha256((path/'requests.jsonl').read_bytes()).hexdigest()
    plan_digest=hashlib.sha256(json.dumps(sorted(plan,key=lambda r:r['id']),sort_keys=True).encode()).hexdigest()
    sent_lags=[r['client_lag_s'] for r in requests if 'client_lag_s' in r]
    audit={'case':path.name,'mode':case['mode'],'figure':case.get('figure'),'panel':case.get('panel'),
           'source':str(path.resolve()),'request_sha256':request_digest,'materialized_plan_sha256':plan_digest,
           'duration_s':meta['duration_s'],'summary':summary,'per_model':per_model,
           'slo_audit':slo_audit,
           'source_window_start_s':meta.get('start_s'),
           'configured_model_instances':case.get('models'),
           'models_with_offered_requests':sorted(per_model),
           'client_lag_max_s':max(sent_lags,default=None),
           'client_lag_p99_s':percentile(sent_lags,.99),
           'client_lag_scope':'Requests with a dispatch timestamp; cap rejections were never dispatched',
           'not_dispatched_client_overload':sum(r['status']=='client_overload' and 'sent_s' not in r for r in requests),
           'failures':dict(collections.Counter(r['status'] for r in requests if not r['ok'])),
           'event_counts':dict(collections.Counter(e['kind'] for e in events)),
           'metadata_request_count_matches':meta['requests']==len(requests),
           'admission_budget':{'corrected_samples':len(budgets),
                               'logical_bound_binds':sum(e['logical_unmapped_bytes']<e['native_available_bytes'] for e in budgets),
                               'scope':'Correction absent in earlier runs and in native Figure 14; inspect harness hashes'},
           'successful_token_timestamps_verified':sum(r['ok'] for r in requests),
           'scope':'Live single-run L4 diagnostic; strict concurrent output parity not assumed',
           'adaptation':adaptation}
    if (path/'harness-sha256.json').exists():audit['harness_sha256']=json.loads((path/'harness-sha256.json').read_text())
    runtime_env=json.loads((path/'runtime-env.json').read_text()) if (path/'runtime-env.json').exists() else {}
    audit['controller_interval_s']=float(runtime_env.get('PRISM_CONTROLLER_INTERVAL_SECONDS',5)) if case['mode'] in ('prism','qlm-port','serverless-port') else None
    from benchmarks.prism.resource_audit import audit as resource_audit
    audit['resources']=resource_audit(path,case,requests,events,meta['duration_s'])
    if (path/'controlled-spec.json').exists() and any(e['kind']=='paper_tokens' for e in events):
        from benchmarks.prism.pressure_audit import samples
        spec=json.loads((path/'controlled-spec.json').read_text())
        pressure=samples(events,spec,window=case.get('history_window_s') or 60)
        audit['observed_kvpr']={
            'sample_count':len(pressure),'window_s':case.get('history_window_s') or 60,
            'p50':percentile([s['kvpr'] for s in pressure if s['kvpr'] is not None],.5),
            'p95':percentile([s['kvpr'] for s in pressure if s['kvpr'] is not None],.95),
            'max':max((s['kvpr'] for s in pressure if s['kvpr'] is not None),default=None),
            'reference_equivalence_established':False,
            'basis':'Observed admitted-input/generated-output token rates and actual resident weight charges; logical KV budget excludes runtime overhead'}
    return {'path':path,'case':case,'plan':plan,'meta':meta,'requests':requests,'slos':slos,
            'events':events,'audit':audit,'summary':summary,'adaptation':adaptation}


def collect(roots):
    cases=[];invalid=[];seen=set()
    for root in roots:
        for path in sorted(Path(root).rglob('case.json')):
            if path.parent.resolve() in seen:continue
            seen.add(path.parent.resolve())
            try:
                case=read_case(path.parent)
                if case:cases.append(case)
            except (ValueError,KeyError,OSError) as exc:invalid.append({'path':str(path),'error':str(exc)})
    return cases,invalid


def matching(cases):
    groups=collections.defaultdict(list)
    for c in cases:
        panel=c['case'].get('panel')
        if c['case'].get('figure')==7:panel='global-ablation'
        key=(c['audit']['materialized_plan_sha256'],json.dumps(c['slos'],sort_keys=True),
             c['case']['gpus'],c['case'].get('figure'),panel)
        groups[key].append(c)
    checks=[]
    for group in groups.values():
        baseline=next((c for c in group if c['case']['mode']=='static'),group[0])
        for candidate in group:
            if candidate is baseline:continue
            checks.append({'baseline':baseline['path'].name,'candidate':candidate['path'].name,
                           **parity(baseline['requests'],candidate['requests'])})
    return checks


def native_allocator_pairs(cases):
    groups=collections.defaultdict(dict)
    for c in cases:
        if c['case'].get('figure')==14:
            if c['case']['mode'] in groups[c['case']['request_rate']]:
                raise ValueError('Select an explicit trial before comparing repeated allocator cases')
            groups[c['case']['request_rate']][c['case']['mode']]=c
    comparisons=[]
    for rate,group in sorted(groups.items()):
        if not {'static','elastic'}<=group.keys():continue
        static,elastic=group['static'],group['elastic']
        if static['audit']['materialized_plan_sha256']!=elastic['audit']['materialized_plan_sha256']:
            raise ValueError('Native allocator comparison uses different offered plans')
        deltas={}
        for metric in ('mean_ttft_s','mean_tpot_s'):
            a,b=static['summary'][metric],elastic['summary'][metric]
            deltas[metric]={'static':a,'elastic':b,'elastic_minus_static':b-a if a is not None and b is not None else None,
                            'relative_percent':100*(b/a-1) if a and b is not None else None}
        physical={}
        for name,c in [('static',static),('elastic',elastic)]:
            resources=c['audit'].get('resources')
            if resources:
                physical[name]=resources['windows']['offering']['gpus']['0']['memory_used_gib']['max']
        comparisons.append({'rate':rate,'static_case':static['path'].name,'elastic_case':elastic['path'].name,
                            'materialized_plan_sha256':static['audit']['materialized_plan_sha256'],
                            'request_sha256':{mode:c['audit']['request_sha256'] for mode,c in [('static',static),('elastic',elastic)]},
                            'sources':{mode:str(c['path'].resolve()) for mode,c in [('static',static),('elastic',elastic)]},
                            'complete_both':all(c['summary']['failed']==0 for c in (static,elastic)),
                            'output_parity':parity(static['requests'],elastic['requests']),
                            'latencies':deltas,'peak_physical_gpu_gib_during_offering':physical,
                            'interpretation':'Single runs; saturated cases mix queueing, capacity and allocator effects; native static/elastic budgets differ'})
    return comparisons


def render(cases,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.hashsalt':'prism-l4-diagnostics'})
    out=Path(out);out.mkdir(parents=True,exist_ok=True);files=[];points=[]
    from benchmarks.prism.figure_campaign import matrix
    expected=collections.Counter(c['figure'] for c in matrix())
    measured=collections.Counter(c['case'].get('figure') for c in cases)
    def save(fig,number,title,suffix=''):
        if number in expected and measured[number]<expected[number]:
            title+=f' [partial: {measured[number]}/{expected[number]} points]'
        fig.suptitle(title,fontsize=11)
        fig.text(.5,.005,'L4 adaptation • single runs • concurrent output parity audited separately • fixed reference SLOs with declared factors',
                 ha='center',fontsize=7,color='#555555')
        fig.tight_layout(rect=(0,.035,1,.95));stem=f'l4-figure{number:02d}{suffix}-diagnostic'
        for ext in ('png','pdf','svg'):
            metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else {}
            fig.savefig(out/f'{stem}.{ext}',dpi=170,bbox_inches='tight',metadata=metadata)
            if ext=='svg':
                path=out/f'{stem}.{ext}'
                path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
        plt.close(fig);files.append(stem+'.png')
    def draw(ax,series,xlabel,ylabel,attainment=False):
        for label,values in sorted(series.items()):
            values=sorted(values)
            mode=next((m for m,name in LABELS.items() if label.split(' / ')[0]==name),None)
            style={'color':COLORS[mode]} if mode else {}
            # A method keeps its color even while some partial panels lack it.
            # Two-model panels distinguish the model by line style as well.
            if label.endswith(' / model_2'):style['linestyle']='--'
            ax.plot([x for x,y in values],[y for x,y in values],marker='o',ms=3,label=label,**style)
        ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.2)
        if series:ax.legend(fontsize=7)
        else:ax.text(.5,.5,'Not measured',ha='center',transform=ax.transAxes)
        if attainment:ax.set_ylim(0,1.02);ax.axhline(.99,color='gray',ls=':',lw=.7)
    def get(number):return [c for c in cases if c['case'].get('figure')==number]
    if get(5):
        fig,axes=plt.subplots(3,2,figsize=(10,9))
        for i,panel in enumerate(('rate','slo','gpu')):
            for j,metric in enumerate(('ttft','tpot')):
                groups=collections.defaultdict(list)
                for c in get(5):
                    if c['case']['panel']!=('slo-'+metric if panel=='slo' else panel):continue
                    x=c['case'][{'rate':'replication','slo':metric+'_scale','gpu':'gpus'}[panel]]
                    y=c['summary'][metric+'_attainment'];groups[LABELS[c['case']['mode']]].append((x,y))
                    points.append({'figure':5,'panel':panel,'metric':metric,'case':c.get('plot_case_id',c['path'].name),
                                   'source_case':c['path'].name,'independent_trial':not bool(c.get('measurement_reuse')),'x':x,'y':y})
                grid={'rate':(4,8,16,32),'slo':(1,5,10),'gpu':(1,2,4)}[panel]
                # Keep unfinished settings visible, without drawing a line
                # through an unmeasured intermediate grid point.
                for values in groups.values():
                    measured_x={x for x,y in values}
                    values.extend((x,float('nan')) for x in grid if x not in measured_x)
                draw(axes[i,j],groups,{'rate':'Offered rate multiplier','slo':'Reference SLO factor','gpu':'L4 GPUs'}[panel],metric.upper()+' attainment',True)
                axes[i,j].set_xticks(grid)
        save(fig,5,'Figure 5 adaptation — source 150–270 s; eight instances; shared identical settings\nGaps mark unmeasured planned settings')
    for number in (8,14,15):
        if not get(number):continue
        panels=('attainment','queues') if number==8 else ('ttft','tpot') if number==14 else ('idle','window')
        fig,axes=plt.subplots(1,2,figsize=(11,3.7))
        for ax,panel in zip(axes,panels):
            groups=collections.defaultdict(list)
            for c in get(number):
                label=LABELS[c['case']['mode']];a=c['adaptation'] or c['case']
                if number==14:
                    x=c['case']['request_rate'];y=c['summary']['mean_'+panel+'_s']
                    if y is not None:groups[label].append((x,1000*y))
                elif number==15 and c['case']['panel']==panel:
                    x=c['case']['idle_threshold_s' if panel=='idle' else 'history_window_s'];y=c['summary']['mean_ttft_s']
                    if y is not None:groups[label].append((x,1000*y))
                elif number==8 and panel=='attainment':
                    for model,sub in c['audit']['per_model'].items():groups[label+' / '+model].append((a['slo_scale'],sub['ttft_attainment']))
                elif number==8 and a['slo_scale']==1:
                    epoch=json.loads((c['path']/'requests.replay.json').read_text())['monotonic_epoch_s']
                    for e in c['events']:
                        t=e['monotonic_s']-epoch
                        if e['kind']=='gpu_queue' and 0<=t<=32:
                            local=e.get('local_waiting',{});backend=e.get('backend_waiting',{})
                            for model in ('model_1','model_2'):
                                groups[label+' / '+model].append((t,local.get(model,0)+backend.get(model,0)))
            xlabel={'attainment':'Model 2 TTFT factor (Model 1 = 8)','queues':'Time (s)',
                    'ttft':'Aggregate requests/s','tpot':'Aggregate requests/s',
                    'idle':'Idle threshold (s)','window':'History window (s)'}[panel]
            ylabel='TTFT attainment' if panel=='attainment' else 'Waiting requests' if panel=='queues' else 'Mean '+('TPOT' if panel=='tpot' else 'TTFT')+' (ms; successes)'
            draw(ax,groups,xlabel,ylabel,panel=='attainment')
        if number==15:
            idle_cases=[c for c in get(15) if c['case']['panel']=='idle']
            if idle_cases and not any(c['audit']['event_counts'].get('paper_idle_eviction',0) for c in idle_cases):
                axes[0].set_title('No idle evictions observed; descriptive points',fontsize=9)
                for line in axes[0].lines:line.set_linestyle('None')
            for ax in axes:ax.set_ylim(bottom=0)
        save(fig,number,f'Figure {number} adaptation — '+('synthetic two-model workload' if number in (8,14) else 'bundled source window 120–300 s'))
    if get(14):
        fig,axes=plt.subplots(1,2,figsize=(11,3.7));completion=collections.defaultdict(list);throughput=collections.defaultdict(list);demand={}
        for c in get(14):
            rate=c['case']['request_rate'];label=LABELS[c['case']['mode']]
            completion[label].append((rate,c['summary']['successful']/c['summary']['offered']))
            throughput[label].append((rate,c['summary']['wall_tokens_per_s']))
            demand[rate]=sum(r['output_tokens'] for r in c['plan'])/c['meta']['duration_s']
        draw(axes[0],completion,'Aggregate requests/s','Successful / all offered requests',True)
        draw(axes[1],throughput,'Aggregate requests/s','Completed output tokens/s, including drain')
        axes[1].plot(sorted(demand),[demand[r] for r in sorted(demand)],'k--',label='Offered output demand')
        axes[1].legend(fontsize=7)
        save(fig,14,'Figure 14 companion — completion coverage for interpreting success-only latency means',suffix='-coverage')
    if get(15):
        fig,axes=plt.subplots(1,2,figsize=(11,3.7))
        for ax,panel in zip(axes,('idle','window')):
            groups=collections.defaultdict(list)
            field='idle_threshold_s' if panel=='idle' else 'history_window_s'
            for c in get(15):
                if c['case']['panel']!=panel:continue
                groups['Completed / offered'].append((c['case'][field],c['summary']['successful']/c['summary']['offered']))
                for metric in ('ttft','tpot'):
                    groups[metric.upper()+' attainment'].append((c['case'][field],c['summary'][metric+'_attainment']))
            draw(ax,groups,'Idle threshold (s)' if panel=='idle' else 'History window (s)','Fraction of all offered requests',True)
        save(fig,15,'Figure 15 companion — completion and SLO coverage for success-only latency means',suffix='-coverage')
    if get(7):
        from benchmarks.prism.global_audit import case_memory
        fig,axes=plt.subplots(1,3,figsize=(14,3.7));groups=collections.defaultdict(list)
        for c in get(7):
            state='global on' if c['case']['global_scheduler'] else 'global off'
            for metric in ('ttft','tpot'):groups[state+' / '+metric.upper()].append((c['case']['replication'],c['summary'][metric+'_attainment']))
        draw(axes[0],groups,'Rate multiplier','SLO attainment',True)
        for ax,enabled in zip(axes[1:],(True,False)):
            groups=collections.defaultdict(list)
            for c in get(7):
                if c['case']['global_scheduler']!=enabled or c['case']['replication']!=16:continue
                memory=case_memory(c)
                for gpu,rows in memory['series'].items():
                    groups[f'GPU {gpu}']=[(r['offset_s'],r['mean_bytes_per_request']/2**30) for r in rows]
            draw(ax,groups,'Time (s), rate ×16','KV capacity / outstanding request (GiB)');ax.set_title('global on' if enabled else 'global off')
        memory_top=max(ax.get_ylim()[1] for ax in axes[1:])
        for ax in axes[1:]:ax.set_ylim(0,memory_top)
        save(fig,7,'Figure 7 adaptation — identical pools/residency; bundled source window 120–300 s')
    if get(6):
        from benchmarks.prism.workload import ARTIFACTS
        specifications=[json.loads((c['path']/'controlled-spec.json').read_text()) for c in get(6)]
        budgets={s['capacity_bytes']-sum(m['weight_charge_bytes'] for m in s['slots'].values()) for s in specifications}
        if len(budgets)!=1:raise ValueError('Figure 6 modes require one common memory budget')
        budget=budgets.pop()
        fig,axes=plt.subplots(3,1,figsize=(10,8));series=[collections.defaultdict(list) for _ in axes]
        first=get(6)[0];series[0]=normalized_arrival_rates(first['plan'],60,2,2)
        for c in get(6):
            label=LABELS[c['case']['mode']];epoch=json.loads((c['path']/'requests.replay.json').read_text())
            state={};tokens=collections.Counter()
            for e in c['events']:
                t=e['wall_s']-epoch['wall_epoch_s']
                if not 0<=t<60:continue
                if e['kind']=='engine_queue' and e.get('live_token_counter_valid') is True:
                    state[e['model']]=e['used_kv_bytes']
                    if len(state)==2:series[1][label].append((t,sum(state.values())/budget))
                if e['kind']=='paper_tokens':tokens[int(t//2)]+=e['decode_tokens']
            series[2][label]=[(b*2,tokens[b]/2/1024) for b in range(30)]
        for ax,s,y in zip(axes,series,('Requests / shared 2 req/s reference','Live KV / common capacity','Output tokens/s / offered 1024 tokens/s')):
            draw(ax,s,'Time (s)',y);ax.axvline(20,color='gray',ls=':')
        save(fig,6,'Figure 6 adaptation — declared synthetic phase shift; common normalization')
    migration=[c for c in get(15) if c['case']['panel']=='migration']
    if migration:
        fig,axes=plt.subplots(1,2,figsize=(10,3.5));groups=collections.defaultdict(list);moves=collections.defaultdict(list)
        for c in migration:
            x=c['case']['migration_threshold'];groups['Mean TTFT'].append((x,c['summary']['mean_ttft_s']*1000))
            moves['Residency activations'].append((x,c['audit']['event_counts'].get('controlled_residency',0)))
        draw(axes[0],groups,'Migration threshold','Mean TTFT (ms)');draw(axes[1],moves,'Migration threshold','Activations (including startup)')
        save(fig,15,'Additional migration sensitivity — not an original paper panel',suffix='-migration')
    time_candidates=[c for c in cases if c['case']['mode']=='qlm-port' and c['meta']['duration_s']==600]
    # Prefer the declared corrected driver, never the best observed performance.
    time_case=next((c for c in time_candidates if c['audit']['controller_interval_s']==1),
                   time_candidates[0] if time_candidates else None)
    space_case=next((c for c in cases if c['case']['mode']=='static' and c['meta']['duration_s']==600
                     and time_case and c['audit']['materialized_plan_sha256']==time_case['audit']['materialized_plan_sha256']),None)
    if time_case and space_case:
        fig,axes=plt.subplots(3,2,figsize=(12,8))
        bins=math.ceil(max(c['summary']['wall_duration_s'] for c in (time_case,space_case))/5)
        for col,c in enumerate((time_case,space_case)):
            epoch=json.loads((c['path']/'requests.replay.json').read_text())['wall_epoch_s']
            events=sorted(c['events'],key=lambda e:e['wall_s']);tokens=collections.Counter()
            for e in events:
                t=e['wall_s']-epoch
                if e['kind']=='paper_tokens' and 0<=t<bins*5:tokens[e['model'],int(t//5)]+=e['decode_tokens']
            groups={m:[(b*5,tokens[m,b]/5) for b in range(bins)] for m in sorted({r['model'] for r in c['plan']})}
            draw(axes[0,col],groups,'Time (s)','Engine output tokens/s\n(including cancelled work)')
            residents={};live={};cursor=0;memory=collections.defaultdict(list)
            for b in range(bins+1):
                now=epoch+b*5
                while cursor<len(events) and events[cursor]['wall_s']<=now:
                    e=events[cursor];key=f"{e['pid']}:{e.get('model')}"
                    if e['kind']=='controlled_residency':residents[key]=e['weight_charge_bytes']
                    elif e['kind']=='controlled_release':
                        residents.pop(e['owner'],None);live.pop(e['owner'],None)
                    elif e['kind']=='engine_queue' and e.get('live_token_counter_valid') is True:live[key]=e['used_kv_bytes']
                    cursor+=1
                memory['Resident weight charge'].append((b*5,sum(residents.values())/2**30))
                memory['Live KV'].append((b*5,sum(live.values())/2**30))
            draw(axes[1,col],memory,'Time (s)','Logical weight / live KV (GiB)')
            violation=collections.defaultdict(list)
            for metric in ('ttft','tpot'):
                missed=sorted(r['end_s'] for r in c['requests'] if not r['ok'] or r.get(metric+'_s') is None
                              or r[metric+'_s']>c['slos'][r['model']][metric+'_s'])
                violation[metric.upper()]=[(b*5,sum(t<=b*5 for t in missed)) for b in range(bins+1)]
            draw(axes[2,col],violation,'Completion time (s)','Cumulative SLO misses')
            for ax in axes[:,col]:ax.axvline(600,color='gray',ls=':',lw=.7)
            axes[0,col].set_title(f"QLM port ({c['audit']['controller_interval_s']:g}s control poll)" if col==0 else 'Static space-sharing adaptation')
        save(fig,2,'Figure 2 adaptation — ten-minute offered trace plus drain; original artifact SLOs')
    (out/'l4-plot-points.json').write_text(json.dumps(points,indent=2)+'\n')
    import csv
    with (out/'l4-completion-summary.csv').open('w',newline='') as sink:
        writer=csv.DictWriter(sink,lineterminator='\n',fieldnames=['case','source_case','independent_trial','figure','panel','method','offered','successful','failed',
            'gpus','configured_models','traffic_models','replication','offered_duration_s','trace_start_s',
            'ttft_scale','tpot_scale','per_model_slo_overrides','materialized_plan_sha256',
            'client_overload','completion_fraction','wall_tokens_per_s','ttft_attainment','tpot_attainment',
            'mean_ttft_s_successes','mean_tpot_s_successes','p95_ttft_s_successes','p95_tpot_s_successes',
            'p99_tpot_s_successes','mean_e2e_s_successes','p95_e2e_s_successes',
            'active_output_tokens_per_s','active_requests_per_s'])
        writer.writeheader()
        for c in cases:
            s=c['summary'];writer.writerow({'case':c.get('plot_case_id',c['path'].name),
                'source_case':c['path'].name,'independent_trial':not bool(c.get('measurement_reuse')),
                'figure':c['case'].get('figure'),
                'panel':c['case'].get('panel'),'method':c['case']['mode'],
                'gpus':c['case']['gpus'],'configured_models':c['case']['models'],
                'traffic_models':len({r['model'] for r in c['plan']}),
                'replication':c['case'].get('replication',1),
                'offered_duration_s':c['meta']['duration_s'],'trace_start_s':c['meta'].get('start_s',0),
                'ttft_scale':c['case'].get('ttft_scale') if c['case'].get('ttft_scale') is not None else c['case'].get('slo_scale',5),
                'tpot_scale':c['case'].get('tpot_scale') if c['case'].get('tpot_scale') is not None else (5 if c['case'].get('figure')==8 else c['case'].get('slo_scale',5)),
                'per_model_slo_overrides':json.dumps({'model_1':{'ttft':8}} if c['case'].get('figure')==8 else c['case'].get('per_model_scales',{}),sort_keys=True),
                'materialized_plan_sha256':c['audit']['materialized_plan_sha256'],
                **{k:s[k] for k in ('offered','successful','failed','wall_tokens_per_s','ttft_attainment','tpot_attainment')},
                'client_overload':c['audit']['failures'].get('client_overload',0),
                'completion_fraction':s['successful']/s['offered'],
                **{key+'_successes':s[key] for key in ('mean_ttft_s','mean_tpot_s','p95_ttft_s','p95_tpot_s',
                                                       'p99_tpot_s','mean_e2e_s','p95_e2e_s')},
                'active_output_tokens_per_s':s['active_tokens_per_s'],
                'active_requests_per_s':s['active_requests_per_s']})
    return files


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('roots',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();cases,invalid=collect(args.roots);args.out.mkdir(parents=True,exist_ok=True)
    checks=matching(cases)
    from benchmarks.prism.figure_campaign import matrix
    expected=collections.Counter(c['figure'] for c in matrix())
    measured=collections.Counter(c['case'].get('figure') for c in cases)
    from benchmarks.prism.equivalent_conditions import expand
    alias_roots=sorted({path.parent for root in args.roots
                        for path in root.rglob('shared-conditions.json')})
    plot_cases,reuse=expand(cases,alias_roots)
    supported=collections.Counter(c['case'].get('figure') for c in plot_cases)
    report={'status':'raw measured diagnostics; not a claim of faithful full-paper reproduction',
            'sweep_coverage':{str(n):{'measured':measured[n],'planned':count,
                                    'supported_plot_points':supported[n],
                                    'shared_plot_points':supported[n]-measured[n],
                                    'complete':supported[n]==count} for n,count in expected.items()},
            'measurement_reuse':reuse,
            'cases':[c['audit'] for c in cases],'invalid':invalid,'output_parity':checks,
            'native_allocator_pairs':native_allocator_pairs(cases),
            'limitations':['Single repetitions, no confidence intervals','Private paper traces and modified baseline implementations unavailable',
                           'Model/rate scaling does not establish matched observed KVPR or bottlenecks']}
    report['attempt_history']=[{'source':str((root/'status.jsonl').resolve()),
                               'sha256':hashlib.sha256((root/'status.jsonl').read_bytes()).hexdigest(),
                               'records':jsonl(root/'status.jsonl')}
                              for root in args.roots if (root/'status.jsonl').exists()]
    report['unfinished_case_records']=[{'case':path.parent.name,'source':str(path.parent.resolve()),
                                       'meaning':'No completed summary in this snapshot; inspect attempt history for failure versus still-running work'}
                                      for root in args.roots for path in root.rglob('case.json')
                                      if not path.with_name('summary.json').exists()]
    (args.out/'l4-diagnostic-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    from benchmarks.prism.comparison_report import comparisons
    (args.out/'l4-matched-comparisons.json').write_text(json.dumps(comparisons(plot_cases),indent=2)+'\n')
    from benchmarks.prism.global_audit import comparisons as global_comparisons,case_memory
    (args.out/'l4-global-ablation.json').write_text(json.dumps({
        'comparisons':global_comparisons(cases),
        'memory_at_arrival':{c['path'].name:case_memory(c) for c in cases if c['case'].get('figure')==7}},indent=2)+'\n')
    from benchmarks.prism.repeat_audit import audit as repeat_audit
    (args.out/'l4-repeat-audit.json').write_text(json.dumps(repeat_audit(cases),indent=2)+'\n')
    files=render(plot_cases,args.out)
    # A newer checkpoint can explicitly supersede a trial. Do not let a stale
    # PNG/PDF make the gallery claim that the replacement has already run.
    current_stems={Path(name).stem for name in files}
    for old in args.out.glob('l4-figure*-diagnostic.*'):
        if old.suffix in ('.png','.pdf','.svg') and old.stem not in current_stems:
            old.unlink()
    activations=[]
    for root in args.roots:
        for path in Path(root).rglob('measurements.jsonl'):
            rows=jsonl(path)
            if rows and all(r.get('figure')==10 for r in rows):
                for row in rows:
                    # Relocate provenance from container to the downloaded snapshot.
                    row.setdefault('remote_source_file',row.get('source_file'))
                    row['source_file']=str(path.resolve())
                activations.extend(rows)
    if activations:
        from benchmarks.prism.figure_plots import render as render_activation
        files.append(render_activation(10,activations,args.out))
        (args.out/'l4-activation-measurements.json').write_text(json.dumps(activations,indent=2)+'\n')
    print(json.dumps({'cases':len(cases),'invalid':len(invalid),'figures':files}))

if __name__=='__main__':main()
