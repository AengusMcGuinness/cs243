import asyncio
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS


def test_fatal_cuda_initialization_exits_without_waiting_for_warmup(tmp_path,monkeypatch):
    import json,time,urllib.error
    import pytest
    from benchmarks.prism import runtime
    config=tmp_path/'models.json';config.write_text('[{"init_placements":[{"on":true}]}]')
    monkeypatch.setattr(runtime,'monitor',lambda path,stop:stop.wait())
    def unavailable(*args,**kwargs):raise urllib.error.URLError('not ready')
    monkeypatch.setattr(runtime.urllib.request,'urlopen',unavailable)
    code="import time;print('torch.OutOfMemoryError: CUDA out of memory',flush=True);time.sleep(30)"
    before=time.monotonic()
    with pytest.raises(RuntimeError,match='initialization failed'):
        with runtime.server([sys.executable,'-c',code,'--model-config-file',str(config),'--port','29999'],tmp_path/'case'):
            pytest.fail('Failed initialization must not run inference')
    assert time.monotonic()-before<5
    assert json.loads((tmp_path/'case/process-cleanup.json').read_text())['parent_returncode_after'] is not None
    assert runtime.fatal_initialization_error('Decode out of memory happened. #retracted_reqs: 3') is None


def test_server_cleanup_retires_orphan_worker_and_preserves_unrelated_group():
    import json
    import subprocess
    import pytest
    if sys.platform!='linux':
        pytest.skip('The deployed runtime uses Linux process groups')
    # A separate subreaper process collects the intentionally orphaned worker,
    # so this regression test itself leaves no zombie or sleeping process.
    supervisor=r'''
import ctypes,json,os,signal,subprocess,sys
from benchmarks.prism.runtime import stop_server_group
assert ctypes.CDLL(None).prctl(36,1,0,0,0)==0
worker="""import os,signal,time
r,w=os.pipe()
pid=os.fork()
if pid==0:
 os.close(r);signal.signal(signal.SIGTERM,signal.SIG_IGN);os.write(w,b'1');os.close(w)
 time.sleep(60);os._exit(0)
os.close(w);os.read(r,1);os.close(r);print(pid,flush=True);os._exit(0)
"""
parent=subprocess.Popen([sys.executable,'-u','-c',worker],stdout=subprocess.PIPE,text=True,start_new_session=True)
child=int(parent.stdout.readline());parent.wait(timeout=5)
other=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True)
try:
 result=stop_server_group(parent)
 pid,status=os.waitpid(child,0)
 assert pid==child and os.WIFSIGNALED(status) and os.WTERMSIG(status)==signal.SIGKILL
 assert other.poll() is None
 print(json.dumps(result))
finally:
 other.terminate();other.wait(timeout=5)
 parent.stdout.close()
'''
    completed=subprocess.run([sys.executable,'-c',supervisor],capture_output=True,text=True,timeout=15)
    assert completed.returncode==0,completed.stderr
    result=json.loads(completed.stdout)
    assert result['parent_returncode_before']==0 and result['sent_kill']


def native_tracker(monkeypatch):
    io=types.ModuleType('sglang.srt.managers.io_struct')
    io.FinishReq=io.BatchRunReq=io.BatchRetractDecodeReq=io.GenerateReqInput=NS
    class Abort:
        def __init__(self,rid):self.rid=rid
    io.AbortReq=Abort
    monkeypatch.setitem(sys.modules,io.__name__,io)
    mod=types.ModuleType('test_prism_native_tracker')
    monkeypatch.setitem(sys.modules,mod.__name__,mod)
    source=Path(__file__).resolve().parents[1]/'prism/python/sglang/multi_model/scheduling/model_queue_tracker.py'
    exec(compile(source.read_text(),str(source),'exec'),mod.__dict__)
    return mod.ModelQueueTracker('m'),io


def test_stream_disconnect_releases_global_running_slot_once(tmp_path,monkeypatch):
    from benchmarks.prism.native_cancel import install_handler,cancelled
    monkeypatch.setenv('PRISM_BENCH_EVENT_FILE',str(tmp_path/'events.jsonl'))
    tracker,io=native_tracker(monkeypatch)
    request=NS(rid='old',model='m',arrival_time=0,slo=1,prompt_len=2,output_len=100,is_warmup=False)
    tracker.enqueue_req(request)
    tracker.start_running_reqs(NS(rids=['old'],run_time=1,gpu_id=0))
    assert tracker.get_num_running_reqs()==1
    notifications=[]
    def finish(obj):notifications.append(obj);tracker.finish_req(obj)
    class Handler:
        def __init__(self):
            self.rid_to_state={'old':object()};self.send_to_controller=NS(send_pyobj=finish)
            self.aborted=[]
        def abort_request(self,rid,model):self.aborted.append(rid);self.rid_to_state.pop(rid)
        async def _wait_for_response(self,state,obj,rid):
            yield {'partial':True}
            await asyncio.sleep(30)
    install_handler(Handler);handler=Handler()
    async def close_stream():
        stream=handler._wait_for_response(None,request,'old')
        assert await anext(stream)=={'partial':True}
        await stream.aclose()
    asyncio.run(close_stream())
    handler.abort_request('old','m')
    assert handler.aborted==['old'] and len(notifications)==1
    assert tracker.get_num_unfinished_reqs()==0 and cancelled()=={'old'}
    # A delayed native batch notification must not resurrect the cancelled RID.
    tracker.start_running_reqs(NS(rids=['old'],run_time=2,gpu_id=0))
    assert tracker.get_num_unfinished_reqs()==0
    request.rid='next';tracker.enqueue_req(request)
    assert [r.rid for r in tracker.waiting_reqs]==['next']


def test_cancel_tombstone_removes_local_queue_and_stale_backend_replay(tmp_path,monkeypatch):
    from benchmarks.prism.native_cancel import mark,install_queue,install_engine
    monkeypatch.setenv('PRISM_BENCH_EVENT_FILE',str(tmp_path/'events.jsonl'))
    tracker,io=native_tracker(monkeypatch)
    source=Path(__file__).resolve().parents[1]/'prism/python/sglang/multi_model/scheduling/gpu/request_queue.py'
    namespace={};exec(compile(source.read_text(),str(source),'exec'),namespace)
    cls=namespace['RequestQueue'];install_queue(cls);q=cls({'m':10})
    q.add_requests([NS(rid=rid,model='m',prompt_len=1,slo=1,arrival_time=0) for rid in ('old','next')])
    mark('old','m')
    admitted=q.admission_control(1000,{'m':0},{'m':'activated'})
    assert [r.rid for r in admitted['m']]==['next'] and len(q)==0
    class Engine:
        model_name='m';waiting_queue=[];last_batch=None
        running_batch=NS(reqs=[NS(rid='old',finished=lambda:False)])
        def recv_other_requests(self):return []
        def handle_generate_request(self,r):return r.rid
    install_engine(Engine);engine=Engine()
    assert engine.handle_generate_request(NS(rid='old')) is None
    assert engine.handle_generate_request(NS(rid='next'))=='next'
    assert [r.rid for r in engine.recv_other_requests()]==['old']
    mark('next','m')
    assert engine.handle_generate_request(NS(rid='next')) is None
