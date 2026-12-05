"""Index backends with a uniform interface and explicit update capabilities."""

from vectorproof.indexes.base import ANNIndex, Capabilities, SearchResult, UnsupportedOperation
from vectorproof.indexes.faiss_backends import FaissFlat, FaissHNSW, FaissIVFFlat, FaissIVFPQ
from vectorproof.indexes.usearch_backend import HAVE_HNSWLIB, HAVE_USEARCH, HnswlibHNSW, UsearchHNSW

REGISTRY = {
    "faiss-flat": FaissFlat,
    "faiss-hnsw": FaissHNSW,
    "faiss-ivfflat": FaissIVFFlat,
    "faiss-ivfpq": FaissIVFPQ,
    "usearch-hnsw": UsearchHNSW,
}
if HAVE_HNSWLIB:  # pragma: no cover
    REGISTRY["hnswlib"] = HnswlibHNSW


def make_index(kind: str, dim: int, metric: str = "l2", **params) -> ANNIndex:
    if kind not in REGISTRY:
        raise ValueError(f"unknown index {kind!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[kind](dim=dim, metric=metric, **params)


def capability_table() -> list[dict]:
    """Rows documenting which update operations each backend supports natively."""
    rows = []
    for name, cls in REGISTRY.items():
        c = cls.capabilities
        rows.append(
            {
                "backend": name,
                "incremental_insert": c.incremental_insert,
                "native_delete": c.native_delete,
                "requires_training": c.requires_training,
                "exact_distances": c.exact_distances,
                "notes": c.notes,
            }
        )
    return rows


__all__ = [
    "ANNIndex",
    "Capabilities",
    "SearchResult",
    "UnsupportedOperation",
    "FaissFlat",
    "FaissHNSW",
    "FaissIVFFlat",
    "FaissIVFPQ",
    "UsearchHNSW",
    "REGISTRY",
    "make_index",
    "capability_table",
]
