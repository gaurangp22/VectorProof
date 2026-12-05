"""Environment capture, threading control, ground-truth caching and I/O helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = RESULTS / "cache"


def set_threads(n: int) -> None:
    import faiss

    faiss.omp_set_num_threads(int(n))


@contextmanager
def threads(n: int):
    import faiss

    old = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(int(n))
    try:
        yield
    finally:
        faiss.omp_set_num_threads(old)


def environment() -> dict:
    import faiss
    import scipy

    try:
        import usearch

        uv = usearch.__version__
    except Exception:
        uv = None
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "faiss": faiss.__version__,
        "usearch": uv,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        import ctypes

        class MEM(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong),
                        ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]

        m = MEM()
        m.dwLength = ctypes.sizeof(MEM)
        if hasattr(ctypes, "windll"):
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            info["ram_gb"] = round(m.ullTotalPhys / 2**30, 1)
    except Exception:
        pass
    return info


def array_digest(*arrays) -> str:
    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def cached_ground_truth(base, queries, k, metric="l2"):
    """Exact k-NN with an on-disk cache keyed by a digest of the inputs."""
    from vectorproof.exact import ExactSearch

    CACHE.mkdir(parents=True, exist_ok=True)
    key = f"gt-{array_digest(base, queries)}-{metric}-k{k}.npz"
    p = CACHE / key
    if p.exists():
        z = np.load(p)
        return z["d"], z["i"]
    d, i = ExactSearch(base, metric=metric).search(queries, k)
    np.savez(p, d=d, i=i)
    return d, i


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=default))


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t0
