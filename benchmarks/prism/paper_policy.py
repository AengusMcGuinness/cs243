"""Executable transcriptions of Prism v3 §6, Algorithms 1 and 2.

No CUDA or upstream imports: these functions can be checked against exhaustive
small scheduling instances. Units are bytes, seconds, and tokens/second.
Algorithm 1 line 6 uses *existing* pressure, despite 'resulting' in the prose.
We follow its pseudocode and add explicit physical feasibility constraints.
"""

import dataclasses
import heapq
import math


@dataclasses.dataclass(frozen=True)
class Model:
    name: str
    weight_bytes: float
    kv_bytes_per_token: int
    token_rate: float
    tpot_s: float
    current_gpu: int | None

    @property
    def urgency(self):
        return self.token_rate * self.kv_bytes_per_token / self.tpot_s


def placement(models, capacities, threshold, workers_per_gpu=4):
    """Algorithm 1, with capacity/worker guards; never silently overcommit."""
    if threshold < 0 or not math.isfinite(threshold) or workers_per_gpu < 1:
        raise ValueError("Invalid migration threshold or worker count")
    if not capacities or any(c <= 0 or not math.isfinite(c) for c in capacities):
        raise ValueError("Positive finite capacities required")
    if len({m.name for m in models}) != len(models):
        raise ValueError("Duplicate models")
    for m in models:
        if not all(math.isfinite(v) for v in (m.weight_bytes, m.token_rate, m.tpot_s)):
            raise ValueError("Nonfinite model inputs")
        if m.weight_bytes < 0 or m.token_rate < 0 or m.tpot_s <= 0 or m.kv_bytes_per_token <= 0:
            raise ValueError("Invalid model inputs")
        if m.current_gpu is not None and not 0 <= m.current_gpu < len(capacities):
            raise ValueError("Invalid current GPU")
    free, weighted, count = list(capacities), [0.] * len(capacities), [0] * len(capacities)
    assigned = {}
    for m in sorted(models, key=lambda m: (-m.urgency, m.name)):
        feasible = [g for g in range(len(free)) if free[g] > m.weight_bytes and count[g] < workers_per_gpu]
        if not feasible:
            raise ValueError(f"No feasible placement for {m.name}")
        best = min(feasible, key=lambda g: (weighted[g] / free[g], g))
        current = m.current_gpu
        if current in feasible and weighted[current] / free[current] - weighted[best] / free[best] <= threshold:
            best = current
        assigned[m.name] = best
        weighted[best] += m.urgency
        free[best] -= m.weight_bytes
        count[best] += 1
    return assigned, [weighted[g] / free[g] for g in range(len(free))]


@dataclasses.dataclass(frozen=True)
class Request:
    key: str
    arrival_s: float
    ttft_s: float
    prompt_tokens: int
    prefill_tokens_per_s: float

    @property
    def deadline(self):
        return self.arrival_s + self.ttft_s

    @property
    def execution_s(self):
        return self.prompt_tokens / self.prefill_tokens_per_s


def moore_hodgson(requests, now):
    """Algorithm 2: return on-time subset in deadline order plus deferred IDs.

This is optimal for the paper's serial prefill-time model, not a guarantee
about measured GPU completion times, which include contention and decoding.
"""
    if not math.isfinite(now) or len({r.key for r in requests}) != len(requests):
        raise ValueError("Invalid clock or duplicate request IDs")
    for r in requests:
        if (r.prompt_tokens < 0 or r.prefill_tokens_per_s <= 0 or r.ttft_s <= 0
                or r.arrival_s > now or not all(math.isfinite(v) for v in
                    (r.arrival_s, r.ttft_s, r.prefill_tokens_per_s))):
            raise ValueError("Invalid request or request has not arrived")
    ordered = sorted(requests, key=lambda r: (r.deadline, r.key))
    selected, heap, finish = set(), [], now
    for r in ordered:
        selected.add(r.key)
        heapq.heappush(heap, (-r.execution_s, r.key))
        finish += r.execution_s
        if finish > r.deadline:
            longest, key = heapq.heappop(heap)
            selected.remove(key)
            finish += longest
    return ([r.key for r in ordered if r.key in selected],
            [r.key for r in ordered if r.key not in selected])
