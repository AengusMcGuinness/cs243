"""CPU policy cores for explicitly labelled ports of the paper's baselines.

Sources and departures are recorded in BASELINES.md. No GPU latency is simulated:
these estimators only choose execution order; measured metrics come from inference.
"""
from dataclasses import dataclass
from statistics import NormalDist
import math


@dataclass(frozen=True)
class Group:
    model: str
    ids: tuple
    deadline: float
    wait_s: float
    completion_s: float
    load_s: float
    gpu: int | None = None


def rwt(count, output_mean, output_std, token_throughput, prefill_s,
        decode_s, max_output, probability=.99, inefficiency=1.0):
    """QLM equations 1–5; conservative normal quantile, no future outputs.

    epsilon=1 is an explicit unprofiled simplification unless provided.
    Sum of per-group upper quantiles is conservative rather than a fitted joint law.
    """
    if count < 1 or token_throughput <= 0 or decode_s <= 0 or not 0.5 < probability < 1:
        raise ValueError("Invalid RWT profile")
    if min(output_mean, output_std, prefill_s, max_output) < 0 or inefficiency < 1:
        raise ValueError("Invalid workload/profile statistic")
    n = count - 1
    wait = (n * output_mean + NormalDist().inv_cdf(probability) * math.sqrt(n) * output_std) / token_throughput
    return wait, wait + prefill_s + max_output * inefficiency * decode_s


def qlm_plan(groups, current_models, now, time_limit=1.0):
    """QLM virtual-queue assignment as a bounded HiGHS mixed-integer program.

    One head group per model in this single-replica runtime. Trailing slots can be
    empty, avoiding the infeasible no-empty-slots constraint in the public code.
    Positive lateness softens impossible SLOs; nothing is dropped. No EDF alias.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    n, ng = len(groups), len(current_models)
    if not n:
        return [[] for _ in current_models], {"status": "empty", "optimal": True}
    if len({r.model for r in groups}) != n:
        raise ValueError("One head group per model required")
    if ng < 1:
        raise ValueError("No GPUs")
    # x[g,i,j], start[g,j], tardiness[g,j]. Unique models imply a swap
    # between every adjacent nonempty group. An empty slot is a dummy group.
    nx = ng*n*n
    def x(g, i, j): return (g*n+i)*n+j
    def st(g,j): return nx+g*n+j
    def late(g,j): return nx+ng*n+g*n+j
    nv = nx+2*ng*n
    horizon = sum(r.completion_s+r.load_s for r in groups) + max(1, max(abs(r.deadline-now) for r in groups))
    big = 2*horizon + 1
    cost = np.zeros(nv); cost[nx:nx+ng*n] = 1e-6; cost[nx+ng*n:] = 1
    lb, ub = np.zeros(nv), np.full(nv, big)
    ub[:nx] = 1
    for i,r in enumerate(groups):
        if r.gpu is not None:
            if not 0 <= r.gpu < ng: raise ValueError("Invalid group GPU affinity")
            for g in range(ng):
                if g != r.gpu:
                    for j in range(n): ub[x(g,i,j)] = 0
    integer = np.zeros(nv); integer[:nx] = 1
    indices, values, lower, upper = [], [], [], []
    def row(coeff, lo=-np.inf, hi=np.inf):
        k=len(lower)
        for col,v in coeff.items():
            indices.append((k,col)); values.append(v)
        lower.append(lo); upper.append(hi)
    for i in range(n):
        row({x(g,i,j):1 for g in range(ng) for j in range(n)}, 1, 1)
    for g in range(ng):
        for j in range(n):
            row({x(g,i,j):1 for i in range(n)}, hi=1)
            if j:
                row({**{x(g,i,j):1 for i in range(n)}, **{x(g,i,j-1):-1 for i in range(n)}}, hi=0)
            for i,r in enumerate(groups):
                # This group's last request must start within its deadline.
                row({late(g,j):1, st(g,j):-1, x(g,i,j):-big},
                    lo=r.wait_s-(r.deadline-now)-big)
                load = 0 if j == 0 and current_models[g] == r.model else r.load_s
                if j == 0:
                    row({st(g,j):1,x(g,i,j):-big},lo=load-big)
                else:
                    row({st(g,j):1, st(g,j-1):-1, x(g,i,j):-big,
                         **{x(g,k,j-1):-groups[k].completion_s for k in range(n)}},lo=load-big)
            # Empty slots incur no objective/constraints on later slots.
            row({st(g,j):1, **{x(g,i,j):-big for i in range(n)}},hi=0)
    rows,cols=zip(*indices)
    a=coo_matrix((values,(rows,cols)),shape=(len(lower),nv)).tocsc()
    result=milp(cost,integrality=integer,bounds=Bounds(lb,ub),
                constraints=LinearConstraint(a,np.array(lower),np.array(upper)),
                options={"time_limit":time_limit,"mip_rel_gap":0.01})
    if result.x is None:
        # Explicit failure, never silently mislabel an EDF schedule as QLM.
        raise RuntimeError(f"QLM MILP produced no feasible incumbent: {result.message}")
    queues=[[] for _ in current_models]
    seen=[]
    for g in range(ng):
        for j in range(n):
            chosen=[i for i in range(n) if result.x[x(g,i,j)] > .5]
            if len(chosen)>1: raise RuntimeError("Nonintegral assignment")
            if chosen: queues[g].append(groups[chosen[0]]); seen.extend(chosen)
    if sorted(seen)!=list(range(n)): raise RuntimeError("MILP lost/duplicated a group")
    return queues, {"status":int(result.status),"optimal":result.status==0,
                    "objective":float(result.fun),"mip_gap":float(result.mip_gap)}


def adapt_quotas(quotas, used, waiting, step=.1):
    """MuxServe ADBS: reclaim underused blocks for saturated waiting models.

    Byte units allow heterogeneous KV layouts; keep 5% slack at donors and move
    at most 10% of the recipient quota per 8-second adaptation (public defaults).
    Existing allocations are never reclaimed by policy; only unused quota moves.
    """
    result=dict(quotas)
    donors={m:max(0,int(q-max(used.get(m,0)/.95,1))) for m,q in quotas.items()
            if used.get(m,0)<.9*q}
    for m in sorted(quotas,key=lambda m:(-used.get(m,0)/max(quotas[m],1),m)):
        if not waiting.get(m,0) or used.get(m,0)<.9*quotas[m]: continue
        need=max(1,int(step*quotas[m]))
        for donor in sorted(donors):
            take=min(need,donors[donor]); donors[donor]-=take
            result[donor]-=take; result[m]+=take; need-=take
            if not need: break
    if sum(result.values())!=sum(quotas.values()): raise AssertionError("Quota conservation")
    return result


def startup_choice(model, candidates, model_bytes, *, cpu_cached, disk_cached,
                   pcie_bytes_s, disk_bytes_s, remote_bytes_s, engine_seconds=0):
    """ServerlessLLM storage-aware startup objective for idle GPU candidates.

    One shared host makes CPU/disk checkpoint locality equal for all four GPUs.
    Keep the tier terms explicit instead of inventing cross-node asymmetry.
    """
    if not candidates: return None
    scores={}
    for gpu in candidates:
        seconds=engine_seconds+model_bytes/pcie_bytes_s[gpu]
        if not cpu_cached[gpu]: seconds+=model_bytes/disk_bytes_s[gpu]
        if not disk_cached[gpu]: seconds+=model_bytes/remote_bytes_s[gpu]
        scores[gpu]=seconds
    return min(scores,key=lambda g:(scores[g],g)),scores
