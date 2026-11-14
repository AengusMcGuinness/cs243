"""Conserve request lifecycle state after a benchmark client disconnects.

The pinned frontend aborts engines but does not notify the global queue tracker.
Per-case tombstones also prevent Redis/in-flight evictions from reviving work.
Timed-out requests remain failures in the client report, never successes.
"""
import hashlib
import heapq
import json
import os
import time
from pathlib import Path
from benchmarks.prism.instrumentation import emit

_cache={}


def directory():
    path=os.environ.get('PRISM_BENCH_EVENT_FILE')
    return Path(path).parent/'cancelled-requests' if path else None


def cancelled():
    root=directory()
    if root is None:return set()
    try:stamp=root.stat().st_mtime_ns
    except FileNotFoundError:return set()
    old,ids=_cache.get(str(root),(None,set()))
    if stamp!=old:
        ids={json.loads(p.read_text())['rid'] for p in root.glob('*.json')}
        _cache[str(root)]=(stamp,ids)
    return ids


def mark(rid,model):
    root=directory()
    if root is None:return
    root.mkdir(parents=True,exist_ok=True)
    path=root/(hashlib.sha256(str(rid).encode()).hexdigest()+'.json')
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps({'rid':rid,'model':model,'wall_s':time.time()}))
    temp.replace(path)


def install_handler(cls):
    if directory() is None or getattr(cls,'_benchmark_cancel_handler',False):return
    from sglang.srt.managers.io_struct import FinishReq
    abort=cls.abort_request
    wait=cls._wait_for_response
    def abort_request(self,rid,model_name):
        if rid not in self.rid_to_state:return
        mark(rid,model_name)
        try:
            abort(self,rid,model_name)
        finally:
            self.rid_to_state.pop(rid,None)
            if self.send_to_controller is not None:
                self.send_to_controller.send_pyobj(FinishReq(
                    rid=rid,model=model_name,finish_time=time.time(),is_warmup=False))
            emit('benchmark_cancelled',model=model_name,rid=rid,
                 controller_notified=self.send_to_controller is not None)
    async def wait_for_response(self,state,obj,rid,*args,**kwargs):
        try:
            async for out in wait(self,state,obj,rid,*args,**kwargs):yield out
        finally:
            # Starlette may close the streaming generator before its background
            # disconnect callback. A completed request already removed its state.
            if rid in self.rid_to_state:self.abort_request(rid,obj.model)
    cls.abort_request=abort_request
    cls._wait_for_response=wait_for_response
    cls._benchmark_cancel_handler=True


def install_queue(cls):
    if directory() is None or getattr(cls,'_benchmark_cancel_queue',False):return
    admit=cls.admission_control
    def admission(self,*args,**kwargs):
        ids=cancelled()
        if ids:
            with self._lock:
                removed=[w for w in self._queue if w.req.rid in ids]
                if removed:
                    for w in removed:
                        self._model_requests[w.model_name].discard(w)
                        if not self._model_requests[w.model_name]:del self._model_requests[w.model_name]
                    self._queue=[w for w in self._queue if w.req.rid not in ids]
                    heapq.heapify(self._queue)
        return admit(self,*args,**kwargs)
    cls.admission_control=admission
    cls._benchmark_cancel_queue=True


def install_engine(cls):
    if directory() is None or getattr(cls,'_benchmark_cancel_engine',False):return
    from sglang.srt.managers.io_struct import AbortReq
    receive=cls.recv_other_requests
    generate=cls.handle_generate_request
    def recv_other(self):
        messages=receive(self);ids=cancelled()
        if ids:
            reqs={r.rid for b in (self.running_batch,self.last_batch) if b is not None
                  for r in b.reqs if not r.finished()}
            reqs.update(r.rid for r in self.waiting_queue)
            already={r.rid for r in messages if isinstance(r,AbortReq)}
            messages.extend(AbortReq(rid) for rid in reqs & ids - already)
        return messages
    def generate_request(self,request):
        if request.rid in cancelled():
            emit('benchmark_cancelled_backend_drop',model=self.model_name,rid=request.rid)
            return
        return generate(self,request)
    cls.recv_other_requests=recv_other
    cls.handle_generate_request=generate_request
    cls._benchmark_cancel_engine=True
