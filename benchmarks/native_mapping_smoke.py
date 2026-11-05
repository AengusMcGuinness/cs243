#!/usr/bin/env python3
"""Exercise real CUDA mappings and the optional native metric patch."""

import json
import os
from pathlib import Path

import torch
from kvcached import vmm_ops as vmm


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("native mapping smoke test requires CUDA")
    page_size = 2 * 1024 * 1024
    vmm.init_kvcached("cuda:0", page_size, False)
    allocator = None
    # The pinned native API treats a leading slash as an absolute file path,
    # rather than a POSIX shm name. Use its /dev/shm-relative form for users.
    ipc_name = f"cs243-map-smoke-{os.getpid()}"
    try:
        tensors = vmm.create_kv_tensors(page_size * 4, 1, "cuda:0", 1,
                                        num_kv_buffers=1, unified_pool=True)
        allocator = vmm.PageAllocator(
            num_layers=1, mem_size_per_layer=page_size * 4, page_size=page_size,
            world_size=1, async_sched=False, contiguous_layout=False,
            enable_page_prealloc=False, num_kv_buffers=1,
            ipc_name=ipc_name)
        assert allocator.get_mapping_counters() == (0, 0)
        for cycle in range(3):
            page = allocator.alloc_page()
            view = tensors[0][page.page_id * page_size:page.page_id * page_size + 128]
            view.fill_(cycle + 7)
            torch.cuda.synchronize()
            assert torch.all(view == cycle + 7).item()
            assert allocator.get_mapping_counters() == (cycle + 1, cycle)
            allocator.free_page(page.page_id)
            # Returning a page to the mapped reserve is not an unmap.
            assert allocator.get_mapping_counters() == (cycle + 1, cycle)
            allocator.trim()
            assert allocator.get_mapping_counters() == (cycle + 1, cycle + 1)
        print(json.dumps({"real_cuda_readback": True, "maps": 3, "unmaps": 3,
                          "reserve_release_is_not_unmap": True}))
    finally:
        if allocator is not None:
            allocator.stop_prealloc_thread()
            allocator.trim()
            allocator.release_shared_segment()
        vmm.shutdown_kvcached()
        (Path("/dev/shm") / ipc_name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
