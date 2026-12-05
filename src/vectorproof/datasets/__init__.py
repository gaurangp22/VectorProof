from vectorproof.datasets.public import load_ann_benchmarks
from vectorproof.datasets.synthetic import (
    Dataset,
    clustered,
    drifting_mixture,
    gaussian,
    sparse,
    uniform,
)

GENERATORS = {"uniform": uniform, "gaussian": gaussian, "clustered": clustered, "sparse": sparse}


def make_dataset(kind: str, **params) -> Dataset:
    if kind == "ann-benchmarks":
        return load_ann_benchmarks(**params)
    if kind not in GENERATORS:
        raise ValueError(f"unknown dataset kind {kind!r}")
    return GENERATORS[kind](**params)


__all__ = ["Dataset", "uniform", "gaussian", "clustered", "sparse", "drifting_mixture",
           "load_ann_benchmarks", "make_dataset"]
