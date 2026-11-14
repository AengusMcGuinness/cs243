"""Paper-v3 policies adapted to the pinned Prism runtime (opt-in).

Migration first waits for destination activation, then drains the source using
the authors' nonpreempting deactivate RPC. Failed activation leaves the source
serving. One transition per controller iteration avoids temporary overcommit.
The queue's late-work fallback is an explicit extension to Algorithm 2: when
no request can still meet its deadline, dispatch one late request rather than
starving all work forever. Rejected requests stay queued, never disappear.
"""

import collections
import asyncio
import heapq
import json
import os
import time
from pathlib import Path

from benchmarks.prism.instrumentation import emit
from benchmarks.prism.paper_policy import Model, Request, moore_hodgson, placement


def specification():
    path = os.environ.get("PRISM_BASELINE_SPEC") or os.environ.get("PRISM_POLICY_SPEC")
    return json.loads(Path(path).read_text()) if path else None


def install_engine(engine_class):
    if os.environ.get("PRISM_BASELINE_PREEMPT") == "1":
        from benchmarks.prism.native_preemption import install, preserve_first_token_time
        from sglang.srt.managers.schedule_batch import Req
        install(engine_class)
        preserve_first_token_time(Req)
    from benchmarks.prism.native_cancel import install_engine as install_cancel_engine
    install_cancel_engine(engine_class)
    if getattr(engine_class, "_paper_tokens_installed", False):
        return
    run, result = engine_class.run_batch, engine_class.process_batch_result

    def run_batch(self, batch):
        admitted = 0
        for req in batch.reqs:
            if not getattr(req, "_paper_admitted", False) and not getattr(req, "is_warmup", False):
                admitted += len(req.origin_input_ids)
                req._paper_admitted = True
        if admitted:
            emit("paper_tokens", model=self.model_name, gpu=self.gpu_id, input_tokens=admitted, decode_tokens=0)
        return run(self, batch)

    def process_result(self, batch, value):
        before = [(req, len(req.output_ids)) for req in batch.reqs]
        # KV retractions must not reset the first-token clock and hide stalls.
        from benchmarks.prism.native_preemption import preserve_first_token_time
        for req, _ in before:
            if hasattr(type(req), "set_prefill_finish_time"):
                preserve_first_token_time(type(req))
        answer = result(self, batch, value)
        for req,length in before:
            if length and len(req.output_ids)>length and hasattr(req,'decode_timestamps'):
                # A resumed prefill produces a decode token too. Native SGLang
                # records timestamps only on its decode-batch path.
                missing=len(req.output_ids)-1-len(req.decode_timestamps)
                if missing>0:req.decode_timestamps.extend([time.time()]*missing)
        produced = sum(max(0, len(req.output_ids) - length) for req, length in before
                       if not getattr(req, "is_warmup", False))
        if produced:
            emit("paper_tokens", model=self.model_name, gpu=self.gpu_id, input_tokens=0, decode_tokens=produced)
        return answer

    engine_class.run_batch, engine_class.process_batch_result = run_batch, process_result
    engine_class._paper_tokens_installed = True


class TokenWindow:
    def __init__(self, path, seconds=60):
        self.path, self.seconds, self.position = Path(path), seconds, 0
        self.events = collections.deque()

    def rates(self, now):
        if self.path.exists():
            with self.path.open() as stream:
                stream.seek(self.position)
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith("\n"):
                        self.position = position
                        break
                    event = json.loads(line)
                    if event["kind"] == "paper_tokens":
                        self.events.append(event)
        # Append order across processes need not equal timestamp order.
        self.events = collections.deque(e for e in self.events if now - self.seconds < e["wall_s"])
        counts = collections.Counter()
        for event in self.events:
            if event["wall_s"] <= now:
                counts[event["model"]] += event["input_tokens"] + event["decode_tokens"]
        return {m: count / self.seconds for m, count in counts.items()}


def install_queue(queue_class):
    from benchmarks.prism.native_cancel import install_queue as install_cancel_queue
    if os.environ.get("PRISM_BASELINE_SPEC"):
        from benchmarks.prism.native_baselines import install_queue as install_baseline_queue
        install_baseline_queue(queue_class)
        return install_cancel_queue(queue_class)
    spec = specification()
    if not spec:
        return install_cancel_queue(queue_class)
    profile_path = spec.get("prefill_profile")
    if not profile_path:
        raise ValueError("Paper Algorithm 2 requires an explicit measured prefill profile")
    profile = json.loads(Path(profile_path).read_text())
    if profile.get("status") != "measured_dedicated_prefill":
        raise ValueError("Unmeasured prefill speeds are forbidden")
    speeds = profile["tokens_per_s"]
    dispatch = spec.get("local_dispatch_policy", "one_per_model")
    if dispatch not in ("one_per_model", "accepted_set"):
        raise ValueError("Unknown local dispatch policy")

    def admission(self, available_resources, model_backend_queue_lens, model_states,
                  allow_sending_when_activating=False):
        # Wait for readiness and empty backend queues. This is a conservative
        # adaptation that prevents untracked batches accumulating in Redis.
        with self._lock:
            eligible = [w for w in self._queue if model_states.get(w.model_name) == "activated"
                        and model_backend_queue_lens.get(w.model_name, 0) == 0]
            now = time.time()
            warmups = [w for w in eligible if getattr(w.req, "is_warmup", False)]
            requests = [Request(str(w.req.rid), w.req.arrival_time, w.req.slo,
                                w.req.prompt_len, speeds[w.model_name]) for w in eligible
                        if not getattr(w.req, "is_warmup", False)]
            accepted, deferred = moore_hodgson(requests, now)
            by_id = {str(w.req.rid): w for w in eligible}
            # Algorithm 2 has no specified execution policy for already late
            # requests. Keep them and make progress only when no on-time set exists.
            if not accepted and deferred:
                accepted = deferred[:1]
            # Native startup warmups have no prompt_len. They must reach the
            # engine before readiness; keep the normal state/resource checks,
            # but do not score them as measured deadline-constrained work.
            accepted = [str(w.req.rid) for w in warmups] + accepted
            available = max(0, available_resources)
            selected, admitted = set(), collections.defaultdict(list)
            # Keep the predeclared conservative adapter as the default. The
            # separately labelled accepted-set variant dispatches Algorithm 2's
            # full feasible set, subject to the same shared memory budget.
            for key in accepted:
                wrapper = by_id[key]
                amount = self._get_request_resources(wrapper.req)
                if amount <= available and (dispatch == "accepted_set" or not admitted[wrapper.model_name]):
                    admitted[wrapper.model_name].append(wrapper.req)
                    selected.add(wrapper)
                    available -= amount
                    self._model_requests[wrapper.model_name].remove(wrapper)
                    if not self._model_requests[wrapper.model_name]:
                        del self._model_requests[wrapper.model_name]
            self._queue = [w for w in self._queue if w not in selected]
            heapq.heapify(self._queue)
            if dispatch == "accepted_set" and admitted:
                emit("paper_accepted_set_dispatch", accepted=len(accepted), deferred=len(deferred),
                     admitted={m:len(reqs) for m,reqs in admitted.items()}, remaining_resources=available)
            return admitted

    queue_class.admission_control = admission
    install_cancel_queue(queue_class)


def install_handler(handler_class, state_class):
    """The pinned worker-pool HTTP RPC otherwise acknowledges only enqueueing.

    Paper migration requires actual readiness. Register before sending to avoid
    racing an immediate engine response; keep serving until that response.
    """
    from benchmarks.prism.native_cancel import install_handler as install_cancel_handler
    install_cancel_handler(handler_class)
    if not specification() and os.environ.get("PRISM_CONFIRM_TRANSITIONS") != "1":
        return

    async def transition(self, request):
        if self.to_create_loop:
            self.create_handle_loop()
        state = state_class([], False, asyncio.Event())
        self.rid_to_state[request.rid] = state
        try:
            self._send_req_to_gpu_scheduler(request)
            await asyncio.wait_for(state.event.wait(), timeout=55)
            if not state.finished or not state.out_list:
                raise RuntimeError("Engine did not confirm the requested transition")
            return True, state.out_list[-1]
        finally:
            self.rid_to_state.pop(request.rid, None)

    handler_class.activate = transition
    handler_class.deactivate = transition


def policy_class():
    """Load upstream GPU-dependent classes only inside the serving environment."""
    if os.environ.get("PRISM_BASELINE_SPEC"):
        from benchmarks.prism.native_baselines import policy_class as baseline_policy
        return baseline_policy()
    from sglang.multi_model.scheduling.action import ActivateAction, DeactivateAction
    from sglang.multi_model.scheduling.policy.base_global import GlobalPolicy
    from sglang.multi_model.scheduling.state import ModelState
    from sglang.srt.managers.io_struct import MemoryUsage
    from sglang.srt.utils import get_available_gpu_memory
    import requests

    class ConfirmedActivate(ActivateAction):
        def execute(self, url, states):
            try:
                response = requests.post(f"{url}/activate", json=self.to_dict(), timeout=60)
                response.raise_for_status()
                value = response.json()
                if value.get("success") is not True or value.get("memory_usage") is None:
                    raise RuntimeError("Activation RPC did not confirm engine readiness")
                states[self.model_name][self.instance_idx].on_activate(
                    MemoryUsage.from_dict(value["memory_usage"]), gpu_id=self.gpu_id)
                return True
            except Exception as exc:
                emit("paper_policy_error", operation="activate", model=self.model_name, error=str(exc))
                raise

    class ConfirmedDeactivate(DeactivateAction):
        def execute(self, url, states):
            try:
                response = requests.post(f"{url}/deactivate", json=self.to_dict(), timeout=60)
                response.raise_for_status()
                value = response.json()
                if value.get("success") is not True or value.get("memory_usage") is None:
                    raise RuntimeError("Deactivation RPC did not confirm source drain")
                states[self.model_name][self.instance_idx].on_deactivate(
                    MemoryUsage.from_dict(value["memory_usage"]))
                return True
            except Exception as exc:
                emit("paper_policy_error", operation="deactivate", model=self.model_name, error=str(exc))
                raise

    class Migration(ConfirmedActivate):
        def execute(self, url, states):
            source = self.source
            if not super().execute(url, states):
                return False
            return ConfirmedDeactivate(model_name=self.model_name, instance_idx=source.instance_idx,
                                    gpu_id=source.gpu_ids[0], preempt=False,
                                    evict_waiting_requests=True).execute(url, states)

    class PaperGlobalPolicy(GlobalPolicy):
        def __init__(self, num_gpus, gpu_mem, model_weights_info, workers_per_gpu):
            self.spec = specification()
            self.num_gpus, self.workers = num_gpus, workers_per_gpu
            self.capacity = self.spec["capacity_bytes"]
            self.window = TokenWindow(os.environ["PRISM_BENCH_EVENT_FILE"],
                                      float(os.environ.get("PRISM_HISTORY_WINDOW_SECONDS", "60")))
            self.last_busy = {}

        def gen_actions(self, queues, states):
            now = time.time()
            rates = self.window.rates(now)
            active = {name: [s for s in group if s.state == ModelState.ACTIVE] for name, group in states.items()}
            if any(len(group) > 1 for group in active.values()):
                raise RuntimeError("Incomplete migration left duplicate active instances")
            demanded = {m for m, q in queues.items() if q.get_num_waiting_reqs() or q.get_num_running_reqs()}
            for name in demanded:
                self.last_busy[name] = now
            included = demanded | {m for m, group in active.items() if group}
            models = [Model(m, self.spec["slots"][m]["weight_charge_bytes"],
                            self.spec["slots"][m]["scaled_kv_bytes_per_token"], rates.get(m, 0),
                            self.spec["slots"][m]["tpot_s"], active[m][0].gpu_ids[0] if active[m] else None)
                      for m in sorted(included)]
            try:
                desired, pressures = placement(models, [self.capacity] * self.num_gpus,
                                               self.spec["migration_threshold"], self.workers)
            except ValueError:
                desired, pressures = {}, []
            counts = collections.Counter(s.gpu_ids[0] for group in active.values() for s in group)
            free = {g: get_available_gpu_memory("cuda", g) * 2**30 for g in range(self.num_gpus)}
            ledger_root = os.environ.get("PRISM_MEMORY_LEDGER")
            if ledger_root:
                from benchmarks.prism.memory_budget import Ledger
                free = {g: min(value, Ledger(ledger_root, g, self.capacity).remaining()) for g, value in free.items()}
            emit("paper_placement", observed_tokens_per_s=rates, target=desired, planned_kvpr=pressures,
                 window_s=self.window.seconds, migration_threshold=self.spec["migration_threshold"])
            for m in sorted(models, key=lambda m: (bool(active[m.name]), -m.urgency, m.name)):
                target = desired.get(m.name)
                if target is None or target == m.current_gpu:
                    continue
                if counts[target] >= self.workers or free[target] < m.weight_bytes + 256 * 2**20:
                    continue
                action_type = Migration if active[m.name] else ConfirmedActivate
                action = action_type(model_name=m.name, instance_idx=target, gpu_id=target,
                                     memory_pool_size=self.capacity / 2**30)
                if active[m.name]:
                    action.source = active[m.name][0]
                return [action]
            # Section 6.1 also evicts idle weights when another resident model
            # needs KV space, not only when an inactive model needs activation.
            activation_blocked = any(m in demanded and not active[m] for m in included)
            constrained_gpus = set()
            for name in demanded:
                if not active[name] or not queues[name].get_num_waiting_reqs():
                    continue
                gpu = active[name][0].gpu_ids[0]
                cell = self.spec['slots'][name]['scaled_kv_bytes_per_token']
                prompt = min((r.prompt_len or 1024) for r in queues[name].waiting_reqs)
                # Same prompt plus 20-token reserve as native queue admission.
                if (prompt + 20) * cell > free[gpu]:
                    constrained_gpus.add(gpu)
            idle = float(os.environ.get("PRISM_IDLE_THRESHOLD_SECONDS", "45"))
            if activation_blocked or constrained_gpus:
                for name in sorted(included):
                    self.last_busy.setdefault(name, now)
                    if active[name] and name not in demanded and now - self.last_busy[name] >= idle:
                        s = active[name][0]
                        if not activation_blocked and s.gpu_ids[0] not in constrained_gpus:
                            continue
                        emit('paper_idle_eviction',model=name,gpu=s.gpu_ids[0],
                             reason='activation pressure' if activation_blocked else 'resident KV pressure')
                        return [ConfirmedDeactivate(model_name=name, instance_idx=s.instance_idx,
                                                 gpu_id=s.gpu_ids[0], preempt=False, evict_waiting_requests=True)]
            return []

    return PaperGlobalPolicy
