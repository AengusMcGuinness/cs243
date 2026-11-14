"""QLM-port request eviction using exact token-state transport and KV recompute.

The paper retains KV on CPU. This backend reconstructs it from the original
prompt plus already generated tokens. No generated token is discarded or replayed
to the client as new output. Only CPU token and timing metadata is serialized as benchmark evidence.
Only unconstrained, greedy text generation is supported by this adapter.
"""
import hashlib
import json
import os
from pathlib import Path
from benchmarks.prism.instrumentation import emit
from benchmarks.prism.native_baselines import atomic

FIELDS=('output_ids','decode_timestamps','prefill_finish_timestamp','out_queue_timestamp',
        'completion_tokens_wo_jump_forward','vid','decoded_text','surr_offset','read_offset')


def snapshot(req):
    if req.return_logprob or req.sampling_params.regex or req.sampling_params.json_schema:
        raise ValueError('QLM recompute transport requires unconstrained greedy text')
    return {'rid':req.rid,'model':getattr(req,'model',None),
            'input_ids':list(req.origin_input_ids),
            'max_new_tokens':req.sampling_params.max_new_tokens,
            'state':{key:getattr(req,key) for key in FIELDS}}


def restore(req,state):
    if req.rid!=state['rid'] or list(req.origin_input_ids)!=state['input_ids']:
        raise ValueError('Preemption identity/prompt mismatch')
    if req.sampling_params.max_new_tokens!=state['max_new_tokens']:
        raise ValueError('Preemption changed output token budget')
    if len(state['state']['output_ids'])>=state['max_new_tokens']:
        raise ValueError('Cannot resume a completed request')
    for key,value in state['state'].items():
        if key not in FIELDS: raise ValueError('Unexpected preemption state')
        setattr(req,key,value)
    req._paper_admitted=True


def install(engine_class):
    if os.environ.get('PRISM_BASELINE_PREEMPT')!='1': return
    if getattr(engine_class,'_baseline_preemption_installed',False): return
    root=Path(os.environ['PRISM_BASELINE_STATE'])/'resume'
    def path(rid): return root/(hashlib.sha256(str(rid).encode()).hexdigest()+'.json')
    retract=engine_class._retract_running_batch_normal
    generate=engine_class.handle_generate_request
    deactivate=engine_class.handle_deactivate_request

    def retract_running(self):
        # Native code frees each old KV block and request-pool index.
        retract(self)
        if self.current_inflight_req is not None:
            raise RuntimeError('Unexpected chunked-prefill request during QLM eviction')
        for req in self.waiting_queue:
            state=snapshot(req); state['model']=self.model_name
            atomic(path(req.rid),state)
            forwarded=self._convert_req_to_frontend_reqs(req)
            forwarded.output_len=req.sampling_params.max_new_tokens
            self.redis_client.send_pyobj(
                key=f'{self.server_args.frontend_generate_request_key_prefix}:{self.model_name}',obj=forwarded)
            emit('baseline_request_evicted',model=self.model_name,rid=req.rid,
                 generated_tokens=len(req.output_ids),method='KV recompute with token-state preservation')
        self.waiting_queue=[]

    def generate_request(self,recv_req):
        generate(self,recv_req)
        saved=path(recv_req.rid)
        if saved.exists():
            state=json.loads(saved.read_text())
            if state['model']!=self.model_name: raise ValueError('Preemption model mismatch')
            req=self.waiting_queue[-1]; restore(req,state); saved.unlink()
            emit('baseline_request_resumed',model=self.model_name,rid=req.rid,
                 generated_tokens=len(req.output_ids))

    def deactivate_request(self,recv_req,*args,**kwargs):
        # Chunked-prefill handoff is not supported by the upstream retract path.
        # Finish this group rather than corrupting a partially prefetched request.
        if recv_req.preempt and self.current_inflight_req is not None:
            recv_req.preempt=False
            emit('baseline_preempt_drain_fallback',model=self.model_name,reason='chunked prefill in progress')
        return deactivate(self,recv_req,*args,**kwargs)

    engine_class._retract_running_batch_normal=retract_running
    engine_class.handle_generate_request=generate_request
    engine_class.handle_deactivate_request=deactivate_request
    engine_class._baseline_preemption_installed=True


def preserve_first_token_time(request_class):
    """Recomputation must not erase time spent decoding or waiting while evicted."""
    if getattr(request_class,"_benchmark_first_token_time",False): return
    original=request_class.set_prefill_finish_time
    def set_time(self):
        if not self.output_ids or self.prefill_finish_timestamp is None:
            original(self)
    request_class.set_prefill_finish_time=set_time
    request_class._benchmark_first_token_time=True
