import itertools
import math
import pytest
from benchmarks.prism.baseline_policy import Group, adapt_quotas, qlm_plan, rwt, startup_choice


def objective(queues, current, now):
    total=0
    for gpu,queue in enumerate(queues):
        elapsed=0; previous=current[gpu]
        for group in queue:
            if previous!=group.model: elapsed+=group.load_s
            total+=max(0,now+elapsed+group.wait_s-group.deadline)
            elapsed+=group.completion_s; previous=group.model
    return total


def test_milp_matches_exhaustive_two_gpu_assignment():
    groups=[Group('a',('a',),1,.2,3,.5),Group('b',('b',),2,.4,2,1),Group('c',('c',),.5,.1,1,.7)]
    current=['a',None]
    expected=min(objective([p[:k],p[k:]],current,0)
                 for p in itertools.permutations(groups) for k in range(4))
    queues, info=qlm_plan(groups,current,0,time_limit=5)
    assert info['optimal']
    assert objective(queues,current,0)==pytest.approx(expected)
    assert sorted(g.model for q in queues for g in q)==['a','b','c']


def test_milp_preserves_late_work_and_empty_gpus():
    g=Group('a',('1','2'),-10,.1,2,1)
    queues,_=qlm_plan([g],[None]*4,0)
    assert sum(len(q) for q in queues)==1
    assert objective(queues,[None]*4,0)==pytest.approx(11.1)


def test_qlm_load_locality_changes_optimal_assignment():
    groups=[Group('a',('1',),.1,0,10,20),Group('b',('2',),.1,0,10,20)]
    queues,_=qlm_plan(groups,['b','a'],0)
    assert [[g.model for g in q] for q in queues]==[['b'],['a']]


def test_rwt_uses_uncertainty_and_upper_decode_bound():
    wait,completion=rwt(5,100,20,50,.1,.02,500)
    deterministic,_=rwt(5,100,0,50,.1,.02,500)
    assert wait>deterministic==8
    assert completion-wait==pytest.approx(10.1)
    assert rwt(1,100,20,50,.1,.02,500)==(0,10.1)


def test_mux_transfers_only_free_quota_and_conserves_total():
    quotas={'hot':1000,'cold':1000,'warm':1000}
    used={'hot':950,'cold':100,'warm':940}
    new=adapt_quotas(quotas,used,{'hot':5,'cold':0,'warm':0})
    assert new=={'hot':1100,'cold':900,'warm':1000}
    assert sum(new.values())==3000
    assert all(new[m]>=used[m] for m in new)
    assert adapt_quotas(quotas,used,{})==quotas


def test_serverless_locality_and_no_fabricated_single_host_difference():
    args=dict(model_bytes=100,cpu_cached={0:False,1:True},disk_cached={0:True,1:True},
              pcie_bytes_s={0:100,1:100},disk_bytes_s={0:10,1:10},remote_bytes_s={0:1,1:1})
    assert startup_choice('m',[0,1],**args)==(1,{0:11,1:1})
    args['cpu_cached'][0]=True
    assert startup_choice('m',[0,1],**args)==(0,{0:1,1:1})
    assert startup_choice('m',[],**args) is None

@pytest.mark.parametrize('mode',['muxserve-port','qlm-port','serverless-port'])
def test_native_baseline_queue_gates_memory_residency_and_virtual_head(tmp_path,monkeypatch,mode):
    import json,sys,types
    from pathlib import Path
    from benchmarks.prism.native_policy import install_queue
    stub=types.ModuleType('sglang.srt.managers.io_struct'); stub.GenerateReqInput=object
    monkeypatch.setitem(sys.modules,stub.__name__,stub)
    source=Path(__file__).resolve().parents[1]/'prism/python/sglang/multi_model/scheduling/gpu/request_queue.py'
    namespace={}; exec(compile(source.read_text(),str(source),'exec'),namespace)
    specification=tmp_path/'spec.json'
    specification.write_text(json.dumps({'baseline':mode,'capacity_bytes':100000,
                                        'slots':{'m':{'weight_charge_bytes':100}}}))
    monkeypatch.setenv('PRISM_BASELINE_SPEC',str(specification))
    monkeypatch.setenv('PRISM_BASELINE_STATE',str(tmp_path))
    (tmp_path/'decision.json').write_text(json.dumps({'allowed_ids':['r']}))
    install_queue(namespace['RequestQueue'])
    queue=namespace['RequestQueue']({'m':10})
    request=types.SimpleNamespace(model='m',rid='r',prompt_len=100,slo=1,arrival_time=0)
    queue.add_requests([request])
    assert not queue.admission_control(100000,{'m':0},{'m':'deactivated'})
    assert not queue.admission_control(1199,{'m':0},{'m':'activated'})
    assert len(queue)==1
    assert queue.admission_control(1200,{'m':0},{'m':'activated'})=={'m':[request]}
    assert len(queue)==0
    warmup=types.SimpleNamespace(model='m',rid='warmup',prompt_len=None,slo=1,arrival_time=1,is_warmup=True)
    queue.add_requests([warmup])
    assert queue.admission_control(10440,{'m':0},{'m':'activated'})=={'m':[warmup]}


def test_qlm_pins_started_groups_to_original_gpu():
    groups=[Group('a',('1',),.1,0,10,20,gpu=1),Group('b',('2',),.1,0,10,20,gpu=0)]
    queues,_=qlm_plan(groups,['a','b'],0)
    assert [[g.model for g in q] for q in queues]==[['b'],['a']]


def test_preemption_preserves_tokens_budget_and_timing():
    import types,copy
    from benchmarks.prism.native_preemption import snapshot,restore,preserve_first_token_time
    params=types.SimpleNamespace(max_new_tokens=10,regex=None,json_schema=None)
    values=dict(rid='r',origin_input_ids=[1,2],sampling_params=params,return_logprob=False,
                output_ids=[3,4,5],decode_timestamps=[10.1,10.2],prefill_finish_timestamp=10,
                out_queue_timestamp=9.9,completion_tokens_wo_jump_forward=3,vid=0,
                decoded_text='abc',surr_offset=0,read_offset=3)
    old=types.SimpleNamespace(**values)
    state=snapshot(old)
    new=types.SimpleNamespace(rid='r',origin_input_ids=[1,2],sampling_params=params,output_ids=[])
    restore(new,state)
    assert new.output_ids==[3,4,5] and new.prefill_finish_timestamp==10
    assert new.sampling_params.max_new_tokens==10 and new._paper_admitted
    wrong=copy.deepcopy(new); wrong.origin_input_ids=[9]
    with pytest.raises(ValueError,match='prompt'): restore(wrong,state)
    class Request:
        output_ids=[]
        prefill_finish_timestamp=None
        def set_prefill_finish_time(self): self.prefill_finish_timestamp=20
    preserve_first_token_time(Request)
    r=Request(); r.set_prefill_finish_time(); assert r.prefill_finish_timestamp==20
    r.output_ids=[1]; r.prefill_finish_timestamp=10
    r.set_prefill_finish_time(); assert r.prefill_finish_timestamp==10


def test_resumed_final_token_timing_is_recorded_before_stream_serialization(tmp_path,monkeypatch):
    import types
    from benchmarks.prism.native_preemption import install
    monkeypatch.setenv('PRISM_BASELINE_PREEMPT','1')
    monkeypatch.setenv('PRISM_BASELINE_STATE',str(tmp_path))
    class Engine:
        model_name='model_1'
        def _retract_running_batch_normal(self):pass
        def handle_generate_request(self,req):pass
        def handle_deactivate_request(self,req):pass
        def stream_output(self,requests):
            # Copy when serialized, so a post-stream patch cannot pass the test.
            return [{'decode':list(r.decode_timestamps),'first':r.prefill_finish_timestamp,
                     'finish':r.finish_timestamp} for r in requests]
    install(Engine)
    req=types.SimpleNamespace(rid='r',output_ids=[1,2,3,4],decode_timestamps=[10.1,10.2],
                             prefill_finish_timestamp=10,finish_timestamp=None,_baseline_restored=True)
    req.append_decode_time=lambda:req.decode_timestamps.append(20)
    req.set_finish_time=lambda:setattr(req,'finish_timestamp',20.001)
    req.finished=lambda:True
    assert Engine().stream_output([req])==[{'decode':[10.1,10.2,20],'first':10,'finish':20.001}]
    # A subsequent serialization must retain, not reset or duplicate, clocks.
    assert Engine().stream_output([req])[0]['decode']==[10.1,10.2,20]
    req.decode_timestamps=[]
    with pytest.raises(RuntimeError,match='more than one'):
        Engine().stream_output([req])


def test_eviction_filters_completed_requests_before_native_retract():
    from types import SimpleNamespace
    from benchmarks.prism.native_preemption import filter_finished_batches
    class Batch:
        def __init__(self,requests):self.reqs=requests;self.calls=0
        def filter_batch(self):
            self.calls+=1;self.reqs=[r for r in self.reqs if not r.finished()]
    done=SimpleNamespace(finished=lambda:True)
    active=SimpleNamespace(finished=lambda:False)
    batch=Batch([done,active])
    engine=SimpleNamespace(model_name='m',running_batch=batch,last_batch=batch)
    filter_finished_batches(engine)
    assert batch.reqs==[active] and batch.calls==1


def test_repeated_eviction_before_next_gpu_step_preserves_generated_prefix(tmp_path,monkeypatch):
    import hashlib,json,types
    from benchmarks.prism.native_preemption import install,restore
    monkeypatch.setenv('PRISM_BASELINE_PREEMPT','1')
    monkeypatch.setenv('PRISM_BASELINE_STATE',str(tmp_path))
    monkeypatch.setenv('PRISM_BASELINE_KV_TRANSPORT','recompute')
    forwarded=[]
    class Engine:
        model_name='model_1'
        tree_cache=types.SimpleNamespace(entries={})
        server_args=types.SimpleNamespace(frontend_generate_request_key_prefix='queue')
        redis_client=types.SimpleNamespace(send_pyobj=lambda **value:forwarded.append(value['obj']))
        def _retract_running_batch_normal(self):pass
        def handle_generate_request(self,req):pass
        def handle_deactivate_request(self,req):pass
        def stream_output(self,requests):pass
        def _convert_req_to_frontend_reqs(self,req):return types.SimpleNamespace(output_len=512)
    install(Engine)
    params=types.SimpleNamespace(max_new_tokens=10,regex=None,json_schema=None)
    req=types.SimpleNamespace(rid='again',origin_input_ids=[1,2],sampling_params=params,return_logprob=False,
        output_ids=[3,4],decode_timestamps=[10.1],prefill_finish_timestamp=10,out_queue_timestamp=9,
        completion_tokens_wo_jump_forward=2,vid=0,decoded_text='ab',surr_offset=0,read_offset=2,
        finished=lambda:False)
    engine=Engine();engine.waiting_queue=[req];engine._evict_all_waiting_requests()
    saved=tmp_path/'resume'/(hashlib.sha256(b'again').hexdigest()+'.json')
    state=json.loads(saved.read_text())
    assert state['state']['output_ids']==[3,4] and forwarded[0].output_len==10
    restored=types.SimpleNamespace(rid='again',origin_input_ids=[1,2],sampling_params=params)
    restore(restored,state)
    assert restored.decode_timestamps==[10.1] and restored.prefill_finish_timestamp==10
    assert engine.waiting_queue==[]


def test_l4_figure_matrix_preserves_targets_and_public_vs_synthetic_provenance():
    from benchmarks.prism.figure_campaign import matrix,two_workload,two_config
    from benchmarks.prism.controlled import configuration
    cases=matrix()
    assert len({c['name'] for c in cases})==len(cases)
    assert {c['figure'] for c in cases}=={5,6,7,8,14,15}
    for c in cases:
        if c['figure']==5:assert c['trace_start_s']==150 and c['duration']==120
        elif c['figure'] in (7,15):assert c['trace_start_s']==120 and c['duration']==180
    for mode in ('static','elastic','local','prism'):
        configs,plan=configuration(gpus=1,mode=mode,max_engines_per_gpu=8)
        assert len(configs)==8
        assert all(c['init_placements'][0]['gpu_ids']==[0] for c in configs)
    for c in cases:
        if c.get('two_model'):
            rows,meta=two_workload(c)
            assert len({r['id'] for r in rows})==len(rows)
            assert max(r['input_tokens']+r['output_tokens'] for r in rows)<=4096
            if c['figure']!=14: assert 'synthetic' in meta['source_identity']
    configs=two_config('static')
    from benchmarks.prism.workload import ARTIFACTS
    weight=ARTIFACTS['models']['medium']['weight_gib']
    assert sum(c['init_placements'][0]['max_memory_pool_size']+weight for c in configs)==pytest.approx(19)
    configs=two_config('static',18)
    assert sum(c['init_placements'][0]['max_memory_pool_size']+weight for c in configs)==pytest.approx(18)
    assert all(c['memory_budget_gib']==18 for c in cases if c['figure']==6)
    from benchmarks.prism.mechanism_sensitivity import matrix as sensitivity
    assert len(sensitivity())==12
    for c in sensitivity():
        rows,metadata=two_workload(c)
        assert c['supplemental']
        if c['figure']==8:
            assert len(rows)==64 and metadata['aggregate_rate']==2
            assert c['slo_scale'] in (1,2,3,4,5)
        else:
            assert c['use_mps'] and c['request_rate']==8


def test_diagnostic_report_preserves_failure_denominator_and_rejects_missing_work(tmp_path):
    import json
    from benchmarks.prism.adapted_report import read_case
    def write(name,value): (tmp_path/name).write_text(json.dumps(value))
    def lines(name,rows): (tmp_path/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write('case.json',{'mode':'static','gpus':1})
    write('summary.json',{'offered':999,'ttft_attainment':1})  # Must recompute, not trust cached metrics.
    write('plan.meta.json',{'duration_s':10,'requests':999})
    from benchmarks.prism.slos import reference_slos, scaled_slos
    write('effective-slos.json',scaled_slos(reference_slos(8),5,5))
    lines('materialized-plan.jsonl',[{'id':i,'model':'model_1','input_ids':[1],'output_tokens':2} for i in ('a','b')])
    rows=[{'id':'a','model':'model_1','ok':True,'status':'ok','ttft_s':.05,'tpot_s':.05,
           'input_tokens':1,'output_tokens':2,'output_ids':[2,3],'sent_s':0,'end_s':1,'client_lag_s':0,
           'service_ttft_s':.05,'server_decode_timestamps':[.15],
           'server_timing':{'prefill_finish_timestamp':.1,'finish_timestamp':.15}},
          {'id':'b','model':'model_1','ok':False,'status':'client_overload','end_s':10}]
    lines('requests.jsonl',rows)
    case=read_case(tmp_path)
    assert case['summary']['offered']==2 and case['summary']['ttft_attainment']==.5
    assert case['summary']['failed']==1 and not case['audit']['metadata_request_count_matches']
    assert case['audit']['not_dispatched_client_overload']==1
    rows[0]['server_decode_timestamps']=[];lines('requests.jsonl',rows)
    with pytest.raises(ValueError,match='timestamps'):read_case(tmp_path)
    rows[0]['server_decode_timestamps']=[.15]
    lines('requests.jsonl',rows[:1])
    with pytest.raises(ValueError,match='accounting'):read_case(tmp_path)
def test_mps_guard_ignores_exited_children_but_rejects_live_or_unknown(tmp_path):
    from benchmarks.prism.mps_runtime import live_controllers
    for pid,comm,state in [('11','nvidia-cuda-mps','Z (zombie)'),
                           ('12','nvidia-cuda-mps','S (sleeping)'),
                           ('13','python','R (running)'),
                           ('14','nvidia-cuda-mps',None)]:
        p=tmp_path/pid;p.mkdir();(p/'comm').write_text(comm+'\n')
        (p/'status').write_text('State:\t'+state+'\n' if state else 'Name:\tnvidia-cuda-mps\n')
    assert set(live_controllers(tmp_path))=={str(tmp_path/'12'),str(tmp_path/'14')}


def test_resource_audit_separates_offering_drain_and_dispatched_failure(tmp_path):
    import json
    from benchmarks.prism.resource_audit import audit
    (tmp_path/'requests.replay.json').write_text(json.dumps({'wall_epoch_s':100}))
    samples=[{'wall_s':t,'gpu_query_exit':0,'gpu_csv':[
        f'0, uuid, {mem}, 23034, {util}', '1, unused, 20480, 23034, 100']}
        for t,mem,util in [(99,22000,100),(102,1024,50),(112,2048,80)]]
    (tmp_path/'memory.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in samples))
    rows=[{'sent_s':0,'end_s':5,'ok':True}, {'sent_s':2,'end_s':15,'ok':False},
          {'end_s':3,'ok':False,'status':'client_overload'}]
    result=audit(tmp_path,{'gpus':1},rows,[],10)['windows']
    assert result['offering']['http_inflight']['time_mean']==pytest.approx(1.3)
    assert result['including_drain']['http_inflight']['time_mean']==pytest.approx(18/15)
    assert result['offering']['http_inflight']['peak']==2
    assert set(result['offering']['gpus'])=={'0'}
    assert result['offering']['gpus']['0']['memory_used_gib']['max']==1
    assert result['including_drain']['gpus']['0']['memory_used_gib']['max']==2


def test_global_ablation_parity_matches_on_and_off_panels(tmp_path):
    from benchmarks.prism.adapted_report import matching
    cases=[{'path':tmp_path/state,'case':{'mode':'prism','gpus':2,'figure':7,'panel':state},
            'audit':{'materialized_plan_sha256':'same'},'slos':{'m':{'ttft_s':1}},
            'requests':[{'id':'r','ok':True,'output_ids':[token]}]}
           for state,token in [('global-off',1),('global-on',2)]]
    checks=matching(cases)
    assert len(checks)==1 and checks[0]['mismatches']==['r'] and not checks[0]['passed']


def test_log_review_does_not_hide_allocator_or_cuda_failures(tmp_path):
    from benchmarks.prism.log_audit import review
    p=tmp_path/'server.log'
    p.write_text("Decode out of memory happened. #retracted_reqs: 3, #new_token_ratio: .1 -> .2\n"
                 "FileNotFoundError: missing checkpoint\n"
                 "torch.cuda.OutOfMemoryError: CUDA out of memory\n"
                 "Exception ignored in: <function PageAllocator.__del__ at 0x123>\n"
                 "  File shared_memory.py, line 1, in unlink\n"
                 "FileNotFoundError: [Errno 2] No such file or directory: '/ipc_0_model_1_user'\n"
                 "[GPU_Scheduler_0] GPUScheduler GPU 0 cleanup completed\n"
                 "  File redis/_parsers/socket.py, line 149, in purge\n"
                 "AttributeError: 'NoneType' object has no attribute 'seek'\n")
    result=review(p)
    assert result['counts']['native_decode_retracted_requests']==3
    assert result['counts']['ignored_shared_memory_double_unlink']==1
    assert result['counts']['closed_redis_buffer_after_scheduler_cleanup']==1
    assert [r['line'] for r in result['unclassified_error_lines']]==[2,3]


def test_repeat_audit_uses_actual_targets_and_rejects_different_memory(tmp_path):
    from benchmarks.prism.repeat_audit import audit
    from pathlib import Path
    cases=[]
    for i,panel in enumerate(('slo-ttft','gpu')):
        path=tmp_path/panel;path.mkdir()
        (path/'models.json').write_text('[{"model":"m"}]')
        (path/'controlled-spec.json').write_text('{"capacity_bytes":1000}')
        source={p.name:'same' for p in Path('benchmarks/prism').glob('*.py')}
        cases.append({'path':path,'case':{'figure':5,'mode':'prism','gpus':2,'panel':panel,
                      'ttft_scale':5 if i==0 else None},'slos':{'m':{'ttft_s':1,'tpot_s':.1}},
                      'audit':{'harness_sha256':source,'materialized_plan_sha256':'same','controller_interval_s':5},
                      'summary':{'ttft_attainment':.5+i/10,'tpot_attainment':.9,'successful':1,
                                 'mean_ttft_s':.5,'mean_tpot_s':.05,'wall_tokens_per_s':10},
                      'requests':[{'id':'r','ok':True,'output_ids':[1]}]})
    groups=audit(cases)['equivalent_condition_groups']
    assert len(groups)==1
    assert groups[0]['metrics']['ttft_attainment']['values']==[.5,.6]
    assert groups[0]['output_parity'][0]['passed']
    (cases[1]['path']/'controlled-spec.json').write_text('{"capacity_bytes":2000}')
    assert audit(cases)['equivalent_condition_groups']==[]


def test_matched_comparisons_keep_tradeoffs_and_reject_changed_memory(tmp_path):
    import json
    from benchmarks.prism.comparison_report import comparisons
    cases=[]
    for mode,ttft,tpot,token in [('static',.5,.8,1),('prism',.8,.4,2)]:
        path=tmp_path/mode;path.mkdir()
        (path/'controlled-spec.json').write_text(json.dumps(
            {'capacity_bytes':1000,'slots':{'m':{'weight_charge_bytes':100}},'logical_slab_pages':1}))
        cases.append({'path':path,'case':{'mode':mode,'gpus':2,'figure':5,'panel':'rate'},
                      'audit':{'materialized_plan_sha256':'same','request_sha256':mode},
                      'slos':{'m':{'ttft_s':1}},
                      'requests':[{'id':'r','ok':True,'output_ids':[token]}],
                      'summary':{'failed':0,'ttft_attainment':ttft,'tpot_attainment':tpot,
                                 'wall_tokens_per_s':10}})
    result=comparisons(cases);pair=result['comparisons'][0]
    assert pair['metrics']['ttft_attainment']['outcome']=='higher'
    assert pair['metrics']['tpot_attainment']['outcome']=='lower'
    assert not pair['output_parity']['passed']
    assert result['counts_by_baseline']['static'].get('complete_exact_output_pairs',0)==0
    aliases=[{**c,'case':{**c['case'],'panel':'gpu'},'plot_case_id':c['path'].name+'-alias'} for c in cases]
    shared=comparisons(cases+aliases)
    assert len(shared['comparisons'])==2
    assert shared['counts_by_baseline']['static']['matched_conditions']==1
    assert sum(r['reused_trial_pair'] for r in shared['comparisons'])==1
    core=('native_memory.py','native_cancel.py','replay.py','runtime.py','instrumentation.py',
          'controlled.py','configure.py','metrics.py','native_preemption.py')
    for c in cases:c['audit']['harness_sha256']={name:'same' for name in core}
    cases[1]['audit']['harness_sha256']['configure.py']='changed'
    changed=comparisons(cases)
    assert changed['counts_by_baseline']=={}
    assert changed['comparisons'][0]['shared_core_hashes_match'] is False
    assert changed['comparisons'][0]['included_in_matched_counts'] is False
    assert set(changed['comparisons'][0]['changed_core_modules'])=={'configure.py'}
    assert changed['comparisons'][0]['metrics']['tpot_attainment']['outcome']=='lower'
    path=cases[0]['path']/'controlled-spec.json';spec=json.loads(path.read_text())
    spec['capacity_bytes']=2000;path.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='memory/model geometry'):
        comparisons(cases)


def test_resumed_full_baseline_still_runs_audit(tmp_path, monkeypatch):
    from benchmarks.prism import baseline_cadence, adapted_report
    for mode in ('serverless-port', 'qlm-port'):
        target = tmp_path / (mode + '-s1-interval1')
        target.mkdir()
        (target / 'summary.json').write_text('{}')
    def reject_rerun(*args, **kwargs):
        raise AssertionError('Completed GPU replay must not repeat')
    def reject_bad_evidence(path):
        raise ValueError('Serving process died before benchmark cleanup')
    monkeypatch.setattr(baseline_cadence, 'run_case', reject_rerun)
    monkeypatch.setattr(adapted_report, 'read_case', reject_bad_evidence)
    with pytest.raises(ValueError, match='Serving process died'):
        baseline_cadence.run_full(tmp_path, tmp_path / 'profile.json')


def test_deactivation_updates_the_instance_on_the_requested_gpu():
    from types import SimpleNamespace
    from benchmarks.prism.native_baselines import resident_instance
    old = SimpleNamespace(instance_idx=2, gpu_ids=[2])
    new = SimpleNamespace(instance_idx=0, gpu_ids=[0])
    active = {'model_5': [new, old]}
    assert resident_instance(active, 'model_5', 2) is old
    assert resident_instance(active, 'model_5', 0) is new
    with pytest.raises(RuntimeError, match='Ambiguous'):
        resident_instance(active, 'model_5', 1)


def test_budget_order_preserves_grid_and_groups_five_methods():
    from benchmarks.prism.figure_campaign import matrix
    from benchmarks.prism.equivalent_conditions import plan, condition
    from benchmarks.prism.campaign_order import matched_sets
    cases, _ = plan([c for c in matrix() if c['figure'] == 5])
    ordered = matched_sets(cases)
    assert sorted(c['name'] for c in ordered) == sorted(c['name'] for c in cases)
    assert len(ordered) == 55
    assert ordered == matched_sets(list(reversed(cases)))
    for start in range(0, len(ordered), 5):
        group = ordered[start:start + 5]
        assert len({c['mode'] for c in group}) == 5
        inputs = []
        for case in group:
            value = condition(case)
            value.pop('mode'); value.pop('migration_threshold')
            inputs.append(value)
        assert all(value == inputs[0] for value in inputs)
    assert all(c.get('gpus', 2) == 2 and c['panel'] == 'gpu' for c in ordered[:5])
    assert all(c.get('gpus') == 4 for c in ordered[5:10])
    assert all(c.get('gpus') == 1 for c in ordered[-5:])
