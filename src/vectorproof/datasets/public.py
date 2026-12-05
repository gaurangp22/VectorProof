"""Loader for ANN-Benchmarks HDF5 datasets (Aumüller, Bernhardsson & Faithfull).

Files are *not* downloaded automatically: place them under ``data/`` (see
README, "Reproducing"). The file's own reference neighbours are returned
alongside the vectors so that our exact NumPy engine can be cross-checked
against an independently computed ground truth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vectorproof.datasets.synthetic import Dataset

KNOWN = {
    "sift-128-euclidean": ("http://ann-benchmarks.com/sift-128-euclidean.hdf5", "l2"),
    "glove-100-angular": ("http://ann-benchmarks.com/glove-100-angular.hdf5", "cosine"),
    "fashion-mnist-784-euclidean": ("http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5", "l2"),
}


def load_ann_benchmarks(
    name: str = "sift-128-euclidean",
    data_dir: str | Path = "data",
    n_base: int | None = None,
    n_queries: int | None = None,
    normalize: bool = False,
) -> Dataset:
    """Load ``<data_dir>/<name>.hdf5``.

    ``n_base`` keeps the first n base vectors (the reference neighbours are then
    invalid and are dropped). ``n_queries`` keeps the first queries.
    ``normalize`` L2-normalises base and queries and switches the metric to l2:
    for an angular dataset the neighbour ranking is identical
    (||x-y||^2 = 2 - 2 cos on unit vectors) and Euclidean tools (IVF
    certificates, relative contrast) apply unchanged.
    """
    import h5py

    path = Path(data_dir) / f"{name}.hdf5"
    if not path.exists():
        url = KNOWN.get(name, ("<unknown>",))[0]
        raise FileNotFoundError(f"{path} not found. Download it from {url} into {data_dir}/")
    with h5py.File(path, "r") as f:
        metric = "cosine" if f.attrs.get("distance", "euclidean") in ("angular", "cosine") else "l2"
        base = f["train"][: n_base if n_base else None].astype(np.float32)
        queries = f["test"][: n_queries if n_queries else None].astype(np.float32)
        ref = None
        if n_base is None:
            ref = f["neighbors"][: len(queries)].astype(np.int64)
    if normalize:
        base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
        queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
        metric = "l2"
    return Dataset(name if n_base is None else f"{name}-{n_base}", base, queries, metric=metric,
                   meta={"source": str(path), "reference_neighbors": ref})
