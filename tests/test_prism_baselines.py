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
