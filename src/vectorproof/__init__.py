"""VectorProof: an experimental framework for evaluating the per-query
reliability of approximate nearest-neighbour retrieval."""

from vectorproof.exact import ExactSearch, exact_knn

__version__ = "0.1.0"
__all__ = ["ExactSearch", "exact_knn", "__version__"]
