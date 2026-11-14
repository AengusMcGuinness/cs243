"""Opt-in common-SGLang-backend baseline ports; see BASELINES.md for fidelity.

These mechanisms never run in the primary Prism/ablation cases. Controller
choices are persisted atomically, and inference supplies all measured latencies.
"""
import collections
import heapq
import json
import os
import time
from pathlib import Path

from benchmarks.prism.baseline_policy import Group, adapt_quotas, qlm_plan, rwt, startup_choice
from benchmarks.prism.instrumentation import emit


def spec():
    path=os.environ.get('PRISM_BASELINE_SPEC')
    return json.loads(Path(path).read_text()) if path else None


def atomic(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value)); temp.replace(path)


def resident_instance(active, model, gpu):
    """A model can briefly have replicas while a placement transition drains."""
    matches = [state for state in active[model] if state.gpu_ids == [gpu]]
    if len(matches) != 1:
        raise RuntimeError(f'Ambiguous resident instance for {model} on GPU {gpu}')
    return matches[0]


def engine_state(engine, live_bytes):
    root=os.environ.get('PRISM_BASELINE_STATE')
    if root:
        atomic(Path(root)/f'{engine.model_name}.json',
               {'wall_s':time.time(),'gpu':engine.gpu_id,'used':live_bytes or 0,
                'running':len(engine.running_batch.reqs) if engine.running_batch else 0})


def install_queue(queue_class):
    specification=spec()
    if not specification: return
    mode=specification['baseline']
    state_root=Path(os.environ['PRISM_BASELINE_STATE'])

    def admission(self, available_resources, model_backend_queue_lens, model_states,
                  allow_sending_when_activating=False):
        with self._lock:
            available=max(0,available_resources); selected=set(); admitted=collections.defaultdict(list)
            eligible=[w for w in self._queue if model_states.get(w.model_name)=='activated'
                      and model_backend_queue_lens.get(w.model_name,0)==0]
            eligible.sort(key=lambda w:(w.req.arrival_time,str(w.req.rid)))
            if mode=='muxserve-port':
                names=sorted(m for m,s in model_states.items() if s=='activated')
                now=time.monotonic()
                if not names:
                    return admitted
                if set(getattr(self,'_mux_quotas',{})) != set(names):
                    weights=sum(specification['slots'][m]['weight_charge_bytes'] for m in names)
                    capacity=specification['capacity_bytes']-weights
                    self._mux_quotas={m:capacity//len(names) for m in names}
                    self._mux_last_adapt=now; self._mux_cursor=0
                used={}
                for m in names:
                    p=state_root/f'{m}.json'
                    used[m]=json.loads(p.read_text())['used'] if p.exists() else 0
                if now-self._mux_last_adapt>=8:
                    self._mux_quotas=adapt_quotas(self._mux_quotas,used,
                                                {m:len(self._model_requests.get(m,())) for m in names})
                    self._mux_last_adapt=now
                    emit('baseline_quota',baseline=mode,quotas=self._mux_quotas,used=used)
                # ADBS prefill RR admission, with native continuous decode.
                order=names[self._mux_cursor:]+names[:self._mux_cursor]
                chosen=next((m for m in order if any(w.model_name==m for w in eligible)),None)
                if chosen is not None: self._mux_cursor=(names.index(chosen)+1)%len(names)
                eligible=[w for w in eligible if w.model_name==chosen]
            else:
                decision=state_root/'decision.json'
                heads=json.loads(decision.read_text()).get('allowed_ids',[]) if decision.exists() else []
                allowed=set(heads)
                eligible=[w for w in eligible if getattr(w.req,'is_warmup',False) or str(w.req.rid) in allowed]
            for wrapper in eligible:
                model=wrapper.model_name
                amount=self._get_request_resources(wrapper.req)
                if mode=='muxserve-port' and not getattr(wrapper.req,'is_warmup',False):
                    if used.get(model,0)+amount>self._mux_quotas[model]: continue
                if amount>available: continue
                available-=amount; selected.add(wrapper); admitted[model].append(wrapper.req)
                if mode=='muxserve-port': used[model]=used.get(model,0)+amount
                self._model_requests[model].remove(wrapper)
                if not self._model_requests[model]: del self._model_requests[model]
            self._queue=[w for w in self._queue if w not in selected]; heapq.heapify(self._queue)
            return admitted
    queue_class.admission_control=admission


def policy_class():
    from sglang.multi_model.scheduling.action import ActivateAction, DeactivateAction
    from sglang.multi_model.scheduling.policy.base_global import GlobalPolicy
    from sglang.multi_model.scheduling.state import ModelState
    from sglang.srt.managers.io_struct import MemoryUsage
    import requests

    class Confirmed:
        def execute(self,url,states):
            activate=isinstance(self,ActivateAction)
            operation='activate' if activate else 'deactivate'
            started=time.monotonic()
            try:
                response=requests.post(f'{url}/{operation}',json=self.to_dict(),timeout=90)
                response.raise_for_status(); value=response.json()
                if value.get('success') is not True or value.get('memory_usage') is None:
                    raise RuntimeError('Missing engine readiness acknowledgement')
                usage=MemoryUsage.from_dict(value['memory_usage'])
                state=states[self.model_name][self.instance_idx]
                if activate: state.on_activate(usage,gpu_id=self.gpu_id)
                else: state.on_deactivate(usage)
                emit('baseline_transition',operation=operation,model=self.model_name,gpu=self.gpu_id,
                     elapsed_s=time.monotonic()-started)
                return True
            except Exception as exc:
                emit('baseline_error',operation=operation,model=self.model_name,
                     instance_idx=self.instance_idx,gpu=self.gpu_id,error=str(exc)); raise
    class Activate(Confirmed,ActivateAction): pass
    class Deactivate(Confirmed,DeactivateAction): pass

    class BaselineGlobal(GlobalPolicy):
        def __init__(self,num_gpus,gpu_mem,model_weights_info,workers_per_gpu):
            self.spec=spec(); self.num_gpus=num_gpus
            self.mode=self.spec['baseline']; self.root=Path(os.environ['PRISM_BASELINE_STATE'])
            self.profile=json.loads(Path(self.spec['baseline_profile']).read_text())
            self.heads={}; self.group_ids={}; self.last_plan=0
            self.pending_activate=None
            self.preempt=self.mode=='qlm-port' and os.environ.get('PRISM_BASELINE_PREEMPT')=='1'
            self.affinity={}

        def gen_actions(self,queues,states):
            now=time.time()
            active={m:[s for s in v if s.state==ModelState.ACTIVE] for m,v in states.items()}
            resident={s.gpu_ids[0]:m for m,v in active.items() for s in v}
            if sum(len(v) for v in active.values())!=len(resident):
                raise RuntimeError('Time-sharing baseline has colocated resident models')
            if self.pending_activate is not None:
                gpu,m=self.pending_activate
                self.pending_activate=None
                if queues[m].get_num_unfinished_reqs():
                    return [Activate(model_name=m,instance_idx=gpu,gpu_id=gpu,
                                     memory_pool_size=self.spec['capacity_bytes']/2**30)]
            # Keep running groups pinned until completion in the initial port.
            # This drain adaptation is explicit; preemptive QLM is not claimed.
            busy={g:m for g,m in resident.items() if queues[m].get_num_running_reqs()}
            waiting={m:list(q.waiting_reqs) for m,q in queues.items() if q.get_num_waiting_reqs()}
            if self.preempt:
                for gpu,m in busy.items(): self.affinity[m]=gpu
                busy={}
                waiting={m:list(q.running_reqs)+list(q.waiting_reqs) for m,q in queues.items()
                         if q.get_num_unfinished_reqs()}
                self.affinity={m:g for m,g in self.affinity.items() if m in waiting}
            groups=[]
            for m,requests_ in waiting.items():
                if m in busy.values(): continue
                request_group=sorted(requests_,key=lambda r:(r.arrival_time,r.rid))[:10]
                p=self.profile['models'][m]
                w,c=rwt(len(request_group),p['output_mean'],p['output_std'],p['decode_tokens_per_s'],
                        max((r.prompt_len or 1024)/p['prefill_tokens_per_s'] for r in request_group),
                        p['decode_s'],p['output_upper_bound'],inefficiency=p.get('inefficiency',1))
                groups.append(Group(m,tuple(r.rid for r in request_group),
                                    min(r.arrival_time+r.slo for r in request_group),w,c,p['load_s'],
                                    self.affinity.get(m) if self.preempt else None))
            free=[g for g in range(self.num_gpus) if g not in busy]
            heads=dict(busy); allowed=[]; info={}
            if self.mode=='qlm-port' and groups and free:
                planned,info=qlm_plan(groups,[resident.get(g) for g in free],now)
                for gpu,q in zip(free,planned):
                    if q: heads[gpu]=q[0].model; allowed.extend(q[0].ids)
            elif self.mode=='serverless-port':
                for group in sorted(groups,key=lambda r:min(queues[r.model].received_reqs[i].arrival_time for i in r.ids)):
                    if not free: break
                    # All checkpoints are in this host's shared CPU memory.
                    # Use measured activation latency; every local GPU ties.
                    scores={g:self.profile['models'][group.model]['load_s'] for g in free}
                    gpu=min(scores,key=lambda g:(scores[g],g)); free.remove(gpu); heads[gpu]=group.model
                    # No ServerlessLLM request-group cap: expose all queued work.
                    allowed.extend(r.rid for r in waiting[group.model])
                    info[group.model]=scores
            for g,m in busy.items():
                # Continue admitting the current group; newly arriving work waits
                # until this group's running members finish (QLM port).
                ids=self.group_ids.get(m,[]) if self.mode=='qlm-port' else [r.rid for r in waiting.get(m,[])]
                allowed.extend(ids)
            self.group_ids={m:[i for i in allowed if i in queues[m].received_reqs] for m in heads.values()}
            atomic(self.root/'decision.json',{'wall_s':now,'heads':heads,'allowed_ids':allowed})
            emit('baseline_decision',baseline=self.mode,heads=heads,solver=info)
            # Drain before replacing weights; no dropped/truncated request output.
            for gpu,m in resident.items():
                if heads.get(gpu)!=m:
                    state=resident_instance(active,m,gpu)
                    if gpu in heads: self.pending_activate=(gpu,heads[gpu])
                    return [Deactivate(model_name=m,instance_idx=state.instance_idx,gpu_id=gpu,
                                       preempt=self.preempt,evict_waiting_requests=True)]
            for gpu,m in heads.items():
                if resident.get(gpu)!=m:
                    return [Activate(model_name=m,instance_idx=gpu,gpu_id=gpu,
                                     memory_pool_size=self.spec['capacity_bytes']/2**30)]
            return []
    return BaselineGlobal
