import asyncio
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS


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
