"""QLM-port request eviction with CPU KV or explicit recompute transport.

CPU KV is held in host tmpfs and restored into the native chunk cache. The
fallback reconstructs KV from the original prompt plus generated tokens.
No generated token is discarded or replayed to the client as new output.
KV tensors are ephemeral host-local state, not benchmark archive contents.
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
    req._paper_admitted=bool(req.output_ids)


def filter_finished_batches(engine):
    """Native normal-loop eviction otherwise frees completed requests twice."""
    seen=set()
    for batch in (engine.running_batch,engine.last_batch):
        if batch is None or id(batch) in seen:continue
        seen.add(id(batch))
        before=len(batch.reqs)
        batch.filter_batch()
        if len(batch.reqs)!=before:
            emit('baseline_finished_filtered_before_eviction',model=engine.model_name,
                 removed=before-len(batch.reqs))


def install(engine_class):
    if os.environ.get('PRISM_BASELINE_PREEMPT')!='1': return
    if getattr(engine_class,'_baseline_preemption_installed',False): return
    root=Path(os.environ['PRISM_BASELINE_STATE'])/'resume'
    transport=os.environ.get('PRISM_BASELINE_KV_TRANSPORT','recompute')
    if transport not in ('recompute','cpu-kv'):raise ValueError('Unknown preemption transport')
    kv_root=Path('/dev/shm/prism-baseline-kv')/hashlib.sha256(str(root).encode()).hexdigest()[:16]
    def path(rid): return root/(hashlib.sha256(str(rid).encode()).hexdigest()+'.json')
    def kv_path(rid):return kv_root/(hashlib.sha256(str(rid).encode()).hexdigest()+'.pt')
    retract=engine_class._retract_running_batch_normal
    generate=engine_class.handle_generate_request
    deactivate=engine_class.handle_deactivate_request
    stream=engine_class.stream_output

    def stream_output(self, requests, *args, **kwargs):
        # Native prefill can also be the last decode step of a restored request.
        # Record its clocks BEFORE the output metadata is serialized, including
        # the case where this resumed step produces the final requested token.
        for req in requests:
            if not req.output_ids or req.prefill_finish_timestamp is None:
                continue
            missing=len(req.output_ids)-1-len(req.decode_timestamps)
            if missing:
                if missing!=1:
                    raise RuntimeError('Preemption stream has more than one unrecorded decode step')
                req.append_decode_time()
            if req.finished() and req.finish_timestamp is None:
                req.set_finish_time()
                emit('baseline_prefill_completion_timed',model=self.model_name,rid=req.rid,
                     output_tokens=len(req.output_ids),restored=getattr(req,'_baseline_restored',False))
        return stream(self,requests,*args,**kwargs)

    def retract_running(self):
        filter_finished_batches(self)
        if transport=='cpu-kv':
            import torch
            from sglang.srt.mem_cache.chunk_cache import ChunkCache
            if not isinstance(self.tree_cache,ChunkCache):raise ValueError('CPU KV transport requires disabled radix cache')
            # Last prefill batch may not yet have merged into running_batch.
            # Snapshot each request once before the native retract frees its KV.
            requests={r.rid:r for batch in (self.running_batch,self.last_batch) if batch is not None
                      for r in batch.reqs if not r.finished()}
            kv_root.mkdir(parents=True,exist_ok=True)
            for req in requests.values():
                count=len(req.origin_input_ids)+len(req.output_ids)-1
                if count<1:continue
                indices=self.req_to_token_pool.req_to_token[req.req_pool_idx,:count].long()
                pool=self.token_to_kv_pool
                keys=[pool.get_key_buffer(layer)[indices].cpu() for layer in range(pool.layer_num)]
                values=[pool.get_value_buffer(layer)[indices].cpu() for layer in range(pool.layer_num)]
                # tmpfs keeps CPU KV outside the result archive and on this host.
                torch.save({'rid':req.rid,'count':count,'keys':keys,'values':values},kv_path(req.rid))
                emit('baseline_kv_offload',model=self.model_name,rid=req.rid,tokens=count,
                     bytes=sum(t.numel()*t.element_size() for t in keys+values),storage='host tmpfs')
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
                 generated_tokens=len(req.output_ids),method=transport)
        self.waiting_queue=[]

    def evict_waiting(self):
        # A restored request can be evicted again before its next GPU step.
        # Preserve its generated prefix and release the restored chunk-cache KV.
        for req in self.waiting_queue:
            if req.finished():continue
            entry=self.tree_cache.entries.get(req.rid) if hasattr(self.tree_cache,'entries') else None
            if transport=='cpu-kv' and entry is not None and len(entry.value):
                import torch
                indices=entry.value.long();pool=self.token_to_kv_pool
                keys=[pool.get_key_buffer(layer)[indices].cpu() for layer in range(pool.layer_num)]
                values=[pool.get_value_buffer(layer)[indices].cpu() for layer in range(pool.layer_num)]
                kv_root.mkdir(parents=True,exist_ok=True)
                torch.save({'rid':req.rid,'count':len(indices),'keys':keys,'values':values},kv_path(req.rid))
                emit('baseline_kv_offload',model=self.model_name,rid=req.rid,tokens=len(indices),
                     bytes=sum(t.numel()*t.element_size() for t in keys+values),storage='host tmpfs')
                pool.free(entry.value);del self.tree_cache.entries[req.rid]
            state=snapshot(req);state['model']=self.model_name;atomic(path(req.rid),state)
            forwarded=self._convert_req_to_frontend_reqs(req)
            forwarded.output_len=req.sampling_params.max_new_tokens
            self.redis_client.send_pyobj(
                key=f'{self.server_args.frontend_generate_request_key_prefix}:{self.model_name}',obj=forwarded)
            emit('baseline_waiting_request_evicted',model=self.model_name,rid=req.rid,
                 generated_tokens=len(req.output_ids),method=transport)
        self.waiting_queue=[]

    def generate_request(self,recv_req):
        generate(self,recv_req)
        saved=path(recv_req.rid)
        if saved.exists():
            state=json.loads(saved.read_text())
            if state['model']!=self.model_name: raise ValueError('Preemption model mismatch')
            req=self.waiting_queue[-1]; restore(req,state); saved.unlink()
            req._baseline_restored=True
            if transport=='cpu-kv' and kv_path(req.rid).exists():
                import torch
                from sglang.srt.mem_cache.chunk_cache import ChunkCacheEntry
                kv=torch.load(kv_path(req.rid),map_location='cpu',weights_only=True)
                if kv['rid']!=req.rid or kv['count']!=len(req.origin_input_ids)+len(req.output_ids)-1:
                    raise ValueError('CPU KV identity/length mismatch')
                indices=self.token_to_kv_pool.alloc(kv['count'])
                if indices is None:raise RuntimeError('Insufficient KV capacity to restore preempted request')
                for layer,(key,value) in enumerate(zip(kv['keys'],kv['values'])):
                    self.token_to_kv_pool.get_key_buffer(layer)[indices.long()]=key.to(indices.device)
                    self.token_to_kv_pool.get_value_buffer(layer)[indices.long()]=value.to(indices.device)
                self.tree_cache.entries[req.rid]=ChunkCacheEntry(req.rid,indices)
                kv_path(req.rid).unlink()
                emit('baseline_kv_restore',model=self.model_name,rid=req.rid,tokens=kv['count'])
            elif transport=='cpu-kv' and req.output_ids:
                emit('baseline_kv_recompute_fallback',model=self.model_name,rid=req.rid,
                     reason='Request was already retracted with no resident KV at model eviction')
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
    engine_class._evict_all_waiting_requests=evict_waiting
    engine_class.handle_generate_request=generate_request
    engine_class.handle_deactivate_request=deactivate_request
    engine_class.stream_output=stream_output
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
