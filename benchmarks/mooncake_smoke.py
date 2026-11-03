#!/usr/bin/env python3
"""Check Mooncake's local Store path before starting a GPU model."""

import socket
import time

from mooncake.store import MooncakeDistributedStore


def main():
    host = socket.gethostbyname(socket.gethostname())
    store = MooncakeDistributedStore()
    began = time.monotonic()
    status = store.setup(
        host,
        "P2PHANDSHAKE",
        64 * 1024 * 1024,
        16 * 1024 * 1024,
        "tcp",
        "",
        "127.0.0.1:50063",
    )
    print(f"setup status={status} elapsed_s={time.monotonic() - began:.3f}", flush=True)
    if status != 0:
        raise RuntimeError(f"Mooncake setup returned {status}")
    key = "cs243_mooncake_smoke"
    store.put(key, b"ok")
    assert store.get(key) == b"ok"
    print("put/get OK", flush=True)
    store.close()


if __name__ == "__main__":
    main()
