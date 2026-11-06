#!/usr/bin/env python3
"""One row per diagnose_case.sh run: latency, token sources and Qwen block counters.

Usage: python benchmarks/diagnose_summary.py [--json OUT] RUN_ROOT [RUN_ROOT ...]
RUN_ROOT is ~/results/diagnose/<name>; the mode directory is found inside it.
"""
import json
import re
import sys
from pathlib import Path

QWEN = "0bd84e14749ca18fa1640bd1b03d05fb5eae04f5e3b986e37be58c1aeeb3bd26"
LLAMA = "9501d8c3899af652fcc22ae445a27ec7f66b423e7432955ebef30a687975ae0f"


def prom(path, name):
    if not path.exists():
        return None
    pat = r"^" + re.escape(name) + r"(?:\{[^}]*\})? ([0-9.e+-]+)"
    return sum(float(x) for x in re.findall(pat, path.read_text(), re.M))


def counters(run, phase, model):
    path = run / f"hybrid_metrics_{phase}.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text()).get("counters", {})
    return {k.split(".", 1)[1]: v for k, v in raw.items() if k.startswith(model + ".")}


def summary(run, phase):
    path = run / f"{phase}.json"
    return json.loads(path.read_text())["summary"] if path.exists() else {}


def ttfts(run, phase):
    path = run / f"{phase}.json"
    if not path.exists():
        return []
    return [r["ttft_s"] for r in json.loads(path.read_text()).get("requests", [])
            if r.get("ok", True) and r.get("ttft_s") is not None]


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def row(root):
    run = next(p for p in (root / "multi").iterdir() if p.is_dir())
    ret, burst = summary(run, "return-qwen"), summary(run, "skewed-llama")
    tokens = {}
    for source, metric in (("compute", "vllm:prompt_tokens_by_source_total"),):
        pass
    a, b = run / "qwen_metrics_after_skewed.prom", run / "qwen_metrics_after_return.prom"
    text_a = a.read_text() if a.exists() else ""
    text_b = b.read_text() if b.exists() else ""
    for src in ("local_compute", "local_cache_hit", "external_kv_transfer"):
        pat = r'^vllm:prompt_tokens_by_source_total\{[^}]*source="' + src + r'"[^}]*\} ([0-9.e+-]+)'
        x = sum(float(v) for v in re.findall(pat, text_a, re.M))
        y = sum(float(v) for v in re.findall(pat, text_b, re.M))
        tokens[src] = y - x
    total = sum(tokens.values()) or float("nan")
    gap = {k: counters(run, "after_skewed", QWEN).get(k, 0) - counters(run, "after_warm", QWEN).get(k, 0)
           for k in ("blocks_evicted_total", "blocks_demoted_total", "pages_demoted_total",
                     "pages_dropped_total", "page_bundles_evicted_total")}
    ret_c = {k: counters(run, "after_return", QWEN).get(k, 0) - counters(run, "after_skewed", QWEN).get(k, 0)
             for k in ("blocks_evicted_total", "blocks_restored_total")}
    llama = counters(run, "after_skewed", LLAMA)
    return {
        "run": root.name,
        "status": (run / "status.txt").read_text().strip() if (run / "status.txt").exists() else "?",
        "burst_s": burst.get("wall_s"),
        "ret_p50_ms": ret.get("ttft_p50_ms"),
        "ret_p95_ms": ret.get("ttft_p95_ms"),
        "recomputed": tokens["local_compute"] / total,
        "gpu_hit_tok": tokens["local_cache_hit"],
        "store_tok": tokens["external_kv_transfer"],
        "q_pages_taken": gap["page_bundles_evicted_total"],
        "q_pages_saved": gap["pages_demoted_total"],
        "q_pages_dropped": gap["pages_dropped_total"],
        "q_ret_evicted": ret_c["blocks_evicted_total"],
        "q_restored": ret_c["blocks_restored_total"],
        "llama_saved_GB": llama.get("bytes_demoted_total", 0) / 1e9,
        # Time to first token per request, in seconds: burst (Llama) and return (Qwen).
        "llama_ttft_p50_s": median(ttfts(run, "skewed-llama")),
        "qwen_ttft_p50_s": median(ttfts(run, "return-qwen")),
        "mean_ttft_all_s": mean(ttfts(run, "skewed-llama") + ttfts(run, "return-qwen")),
        "llama_ttft_mean_s": mean(ttfts(run, "skewed-llama")),
        "qwen_ttft_mean_s": mean(ttfts(run, "return-qwen")),
        "qwen_within_1s": sum(t <= 1.0 for t in ttfts(run, "return-qwen")),
        "qwen_requests": len(ttfts(run, "return-qwen")),
    }


def fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}" if v < 1 else f"{v:,.1f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


if __name__ == "__main__":
    args = sys.argv[1:]
    out = None
    if args[:1] == ["--json"]:
        out, args = Path(args[1]), args[2:]
    rows = [row(Path(p)) for p in args]
    if out:
        out.write_text(json.dumps(rows, indent=2) + "\n")
    keys = list(rows[0])
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(fmt(r[k]) for k in keys))
