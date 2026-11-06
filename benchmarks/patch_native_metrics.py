#!/usr/bin/env python3
"""Add confirmed map/unmap counters to the pinned kvcached native allocator.

This is an observability-only patch. Apply it before building kvcached; it
does not change the submodule revision or allocator policy. Operations count
only after the direct CUDA operation or complete worker broadcast succeeds.
"""

import argparse
from pathlib import Path
import subprocess

REVISION = "04ccd1da0653d251622122d0695d72bb288fb8ec"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("pinned native source context does not match")
    return text.replace(old, new, 1)


def patch(root):
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"native metric patch requires kvcached {REVISION}")
    paths = [root / "csrc/inc/page_allocator.hpp", root / "csrc/page_allocator.cpp", root / "csrc/torch_bindings.cpp"]
    original = [p.read_text() for p in paths]
    if all("get_mapping_counters" in text for text in original):
        return
    header, implementation, bindings = original
    header = replace_once(header, "  TransactionState get_transaction_state() const;",
                          "  TransactionState get_transaction_state() const;\n"
                          "  std::pair<int64_t, int64_t> get_mapping_counters() const;")
    header = replace_once(header, "  // Preallocation settings\n",
                          "  // Confirmed physical mapping operations, in page bundles.\n"
                          "  mutable std::mutex mapping_stats_lock_;\n"
                          "  int64_t mapped_page_bundles_total_{0};\n"
                          "  int64_t unmapped_page_bundles_total_{0};\n\n"
                          "  // Preallocation settings\n")
    implementation = replace_once(implementation, "void PageAllocator::throw_if_failed() const {",
                          "std::pair<int64_t, int64_t> PageAllocator::get_mapping_counters() const {\n"
                          "  std::lock_guard<std::mutex> lock(mapping_stats_lock_);\n"
                          "  return {mapped_page_bundles_total_, unmapped_page_bundles_total_};\n"
                          "}\n\nvoid PageAllocator::throw_if_failed() const {")
    implementation = replace_once(implementation,
                          '  LOGGER(INFO, "Mapped %zu pages to KV tensors", page_ids.size());',
                          "  {\n    std::lock_guard<std::mutex> lock(mapping_stats_lock_);\n"
                          "    mapped_page_bundles_total_ += page_ids.size();\n  }\n"
                          '  LOGGER(INFO, "Mapped %zu pages to KV tensors", page_ids.size());')
    implementation = replace_once(implementation,
                          "    throw StateConsistencyError(reason);\n  }\n\n"
                          "  auto end_time = std::chrono::steady_clock::now();\n",
                          "    throw StateConsistencyError(reason);\n  }\n\n"
                          "  {\n    std::lock_guard<std::mutex> lock(mapping_stats_lock_);\n"
                          "    unmapped_page_bundles_total_ += page_ids.size();\n  }\n"
                          "  auto end_time = std::chrono::steady_clock::now();\n")
    bindings = replace_once(bindings, '      .def("get_transaction_state",',
                          '      .def("get_mapping_counters",\n'
                          "           [](const kvcached::PageAllocator &allocator) {\n"
                          "             py::gil_scoped_release release;\n"
                          "             return allocator.get_mapping_counters();\n"
                          "           })\n"
                          '      .def("get_transaction_state",')
    for path, text in zip(paths, [header, implementation, bindings], strict=True):
        path.write_text(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    patch(args.source.resolve())


if __name__ == "__main__":
    main()
