"""Shared helpers for experiment scripts (dataset loading, GT caching, output)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from vectorproof.datasets import load_ann_benchmarks, make_dataset
from vectorproof.utils import RESULTS, cached_ground_truth, environment, write_json


def load(cfg: dict):
    kind = cfg["kind"]
    params = {k: v for k, v in cfg.items() if k != "kind"}
    if kind == "ann-benchmarks":
        return load_ann_benchmarks(**params)
    return make_dataset(kind, **params)


def ground_truth(ds, k: int = 100):
    return cached_ground_truth(ds.base, ds.queries, k, ds.metric)


class Out:
    """Collects rows and writes CSV + a JSON manifest (config + environment)."""

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.dir = RESULTS / cfg.get("output", name)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.t0 = time.time()
        self.notes: list[str] = []

    def csv(self, rows, fname: str):
        df = pd.DataFrame(rows)
        p = self.dir / fname
        df.to_csv(p, index=False, compression="gzip" if fname.endswith(".gz") else None)
        print(f"  wrote {p.relative_to(RESULTS.parent)} ({len(df)} rows)")
        return df

    def npz(self, fname: str, **arrays):
        np.savez_compressed(self.dir / fname, **arrays)

    def note(self, s: str):
        print("  note:", s)
        self.notes.append(s)

    def finish(self, extra: dict | None = None):
        write_json(
            {
                "experiment": self.name,
                "config": self.cfg,
                "environment": environment(),
                "wall_seconds": round(time.time() - self.t0, 1),
                "notes": self.notes,
                **(extra or {}),
            },
            self.dir / "manifest.json",
        )


def log(msg: str):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)
