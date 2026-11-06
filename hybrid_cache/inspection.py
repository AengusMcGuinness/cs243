"""Read-only vLLM worker extension for benchmark geometry evidence."""
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path


def plain(value):
    if dataclasses.is_dataclass(value):
        return {field.name: plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class CacheInspectionExtension:
    def hybrid_cache_geometry(self):
        from vllm.v1.kv_cache_interface import group_kernel_blocks
        from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
        runner = self.model_runner
        config = runner.kv_cache_config
        scheduler = generate_scheduler_kv_cache_config([config])
        views = [group_kernel_blocks(cache, config.num_blocks) for cache in runner.kv_caches]
        tensors = [{'block_shape': list(view.shape[1:]), 'dtype': str(view.dtype),
                    'bytes_per_block': math.prod(view.shape[1:]) * view.element_size()}
                   for view in views]
        sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in Path(__file__).parent.glob('*.py')}
        runtime = getattr(runner, 'vllm_config', getattr(self, 'vllm_config', None))
        scheduler_config = getattr(runtime, 'scheduler_config', None)
        return {'num_blocks': config.num_blocks,
                'scheduler': {name: plain(getattr(scheduler_config, name, None)) for name in
                              ('enable_chunked_prefill', 'max_num_batched_tokens',
                               'max_num_seqs', 'async_scheduling')},
                'worker_cpu': {'visible_vcpus': os.cpu_count(),
                               'allowed_cpus': sorted(os.sched_getaffinity(0))},
                'groups': [{'kind': type(group.kv_cache_spec).__name__,
                            'spec': plain(group.kv_cache_spec), 'layers': group.layer_names}
                           for group in scheduler.kv_cache_groups],
                'tensors': tensors, 'dense_bytes_per_bundle': sum(t['bytes_per_block'] for t in tensors),
                'logical_tensor_bytes': sum(t['bytes_per_block'] for t in tensors) * config.num_blocks,
                'cache_layout': str(self.cache_config.get_resolved_kv_cache_layout()),
                'source_sha256': sources}
