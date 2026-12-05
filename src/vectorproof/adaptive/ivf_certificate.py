"""Certified adaptive probing for IVF-Flat (L2 / normalised cosine).

Geometry (a standard Voronoi bisector bound; see docs/MATH.md §5)
------------------------------------------------------------------
IVF assigns every base vector x to its nearest centroid. So if x lies in cell j,
then for every other centroid c_a,  ||x - c_j|| <= ||x - c_a||, i.e. x lies in
the half-space H_{j,a} = { x : <x, c_a - c_j> <= (||c_a||^2 - ||c_j||^2)/2 }.
For a query q outside H_{j,a}, the Euclidean distance from q to H_{j,a} is

    LB_{j,a}(q) = ( ||q - c_j||^2 - ||q - c_a||^2 ) / ( 2 ||c_j - c_a|| ).

Hence every point of cell j is at distance >= LB_j(q) = max_a LB_{j,a}(q) from q.
If, after scanning a set P of cells, the k-th best exact distance found
satisfies  r_k <= min_{j not in P} LB_j(q),  no unscanned point can be closer
than the current k-th result, and **the top-k is exact** (up to distance ties
at exactly r_k). This is a guarantee, not a heuristic - but it holds only
because (i) assignment used the same centroids with exact distances and (ii)
IVF-Flat distances are exact. It does not hold for IVF-PQ.

We maximise over a ∈ A, the |A| centroids nearest to q (a subset, so the bound
remains valid, merely less tight). The ``alpha`` parameter gives a *relaxed*,
non-certified variant that stops as soon as alpha * r_k <= LB_min with
alpha < 1 (i.e. it accepts a k-th distance up to LB_min / alpha). alpha = 1 is
the certificate.

Probing is incremental: each round scans only the newly added cells through
FAISS ``search_preassigned`` and merges with the running top-k, so the cost
(distance computations) equals that of a single scan of the final cell set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import faiss
import numpy as np

from vectorproof.indexes.faiss_backends import FaissIVFFlat


@dataclass
class CertifiedResult:
    ids: np.ndarray
    sq_dists: np.ndarray
    nprobe_used: np.ndarray
    certified: np.ndarray
    ndis: np.ndarray
    seconds: np.ndarray


class CertifiedIVF:
    def __init__(self, ivf: FaissIVFFlat, n_anchor: int = 8, bound: str = "bisector", dual_iters: int = 25):
        """``bound``:

        * ``"bisector"`` - max of single-plane Voronoi bounds (geometry only);
        * ``"dual"``     - Lagrangian-dual bound on the distance to the intersection
          of ``n_anchor`` half-spaces (:meth:`dual_lower_bounds`; geometry only);
        * ``"data"``     - data-aware: distance from q to each list's bounding box
          in a PCA-rotated basis, combined (max) with the bisector bound
          (:meth:`data_lower_bounds`). Uses the stored vectors themselves.
        """
        if bound not in ("bisector", "dual", "data"):
            raise ValueError("bound must be 'bisector', 'dual' or 'data'")
        self.bound = bound
        self.dual_iters = dual_iters
        if type(ivf) is not FaissIVFFlat:
            raise TypeError("the certificate requires exact distances: IVF-Flat only")
        if ivf.metric not in ("l2", "cosine"):
            raise ValueError("unsupported metric")
        self.ivf = ivf
        self.n_anchor = n_anchor
        self.C = ivf.centroids.astype(np.float64)
        cn = (self.C**2).sum(1)
        cc = cn[:, None] - 2 * self.C @ self.C.T + cn[None, :]
        self.CC = np.sqrt(np.maximum(cc, 0.0))  # centroid-centroid distances
        self.C32 = self.C.astype(np.float32)
        self.K = self.C @ self.C.T  # centroid Gram matrix (for the dual bound)
        if bound == "data":
            self._build_boxes()

    # ------------------------------------------------------------ data-aware bound
    def _list_vectors(self, j: int) -> np.ndarray:
        inv = self.ivf._index.invlists
        n = inv.list_size(j)
        if n == 0:
            return np.empty((0, self.ivf.dim), np.float32)
        codes = faiss.rev_swig_ptr(inv.get_codes(j), n * inv.code_size)
        return np.frombuffer(codes, dtype=np.float32, count=n * self.ivf.dim).reshape(n, self.ivf.dim).copy()

    def _build_boxes(self, sample: int = 100_000, seed: int = 0):
        """Per-list axis-aligned boxes in a global PCA basis U (orthonormal).

        For x in list j:  ||q - x||^2 = ||Uᵀ(q - x)||^2 >= Σ_t dist(ũ_t(q), [lo_jt, hi_jt])^2,
        because U is orthogonal (a rotation preserves distances) and each squared
        coordinate gap is at least the gap to the box. Valid for any rotation;
        PCA makes the boxes tight on anisotropic data. Must be refreshed (min/max
        update) when vectors are added; we build it after all insertions.
        """
        L, d = self.ivf.nlist, self.ivf.dim
        vecs = [self._list_vectors(j) for j in range(L)]
        allv = np.concatenate([v for v in vecs if len(v)]) if any(len(v) for v in vecs) else np.zeros((1, d))
        rng = np.random.default_rng(seed)
        s = allv[rng.choice(len(allv), min(sample, len(allv)), replace=False)].astype(np.float64)
        self.mu = s.mean(0)
        _, _, vt = np.linalg.svd(s - self.mu, full_matrices=False)
        self.U = vt.T  # (d, d) orthonormal columns, by decreasing variance
        self.lo = np.full((L, d), np.inf)
        self.hi = np.full((L, d), -np.inf)
        for j, v in enumerate(vecs):
            if len(v):
                z = (v.astype(np.float64) - self.mu) @ self.U
                self.lo[j], self.hi[j] = z.min(0), z.max(0)
        self.empty = np.array([len(v) == 0 for v in vecs])

    def data_lower_bounds(self, q: np.ndarray, dq: np.ndarray, order: np.ndarray) -> np.ndarray:
        z = (q.reshape(-1).astype(np.float64) - self.mu) @ self.U
        gap = np.maximum(0.0, np.maximum(self.lo - z, z - self.hi))
        box = np.sqrt((gap**2).sum(1)) * (1 - 1e-9)  # tiny slack for rounding
        box[self.empty] = np.inf  # an empty list can never contain a neighbour
        return np.maximum(box, self.lower_bounds(q, dq, order))

    def lower_bounds(self, q: np.ndarray, dq: np.ndarray, order: np.ndarray) -> np.ndarray:
        """LB_j for all cells j for a single query (dq: squared dist to every centroid)."""
        anchors = order[: self.n_anchor]
        num = dq[None, :] - dq[anchors][:, None]  # (A, nlist)
        den = 2.0 * self.CC[anchors]  # (A, nlist)
        with np.errstate(divide="ignore", invalid="ignore"):
            lb = np.where(den > 0, num / den, -np.inf)
        return np.maximum(lb.max(0), 0.0)

    def dual_lower_bounds(self, q: np.ndarray, dq: np.ndarray, order: np.ndarray) -> np.ndarray:
        """Lower bound on dist(q, cell_j) from the polyhedron P_j = ∩_{a∈A} H_{j,a}.

        dist(q, P_j)^2 / 2 = min_x ½||x - q||^2  s.t.  G_j x <= h_j  (rows a ∈ A).
        Its Lagrangian dual is  max_{λ>=0}  D_j(λ) = λᵀ b_j - ½ λᵀ M_j λ  with
        b_{j,a} = (||q-c_j||² - ||q-c_a||²)/2 and M_{j,ab} = <c_a - c_j, c_b - c_j>.
        By weak duality *every* λ >= 0 gives a valid bound, so the certificate is
        sound after any number of (projected coordinate-ascent) iterations; the
        single-plane bisector bound is the special case of one non-zero λ_a.
        All cells are processed in one vectorised pass.
        """
        A = order[: self.n_anchor]
        K = self.K
        L = len(dq)
        Kaa = K[np.ix_(A, A)]  # (m, m)
        Kaj = K[A].T  # (L, m)
        Kjj = np.diag(K)  # (L,)
        M = Kaa[None] - Kaj[:, :, None] - Kaj[:, None, :] + Kjj[:, None, None]  # (L, m, m)
        b = 0.5 * (dq[:, None] - dq[A][None, :])  # (L, m)
        diag = np.einsum("jaa->ja", M).copy()
        valid = diag > 1e-12  # a == j gives a zero row
        b = np.where(valid, b, 0.0)
        lam = np.zeros_like(b)
        Ml = np.zeros_like(b)  # M @ lam, maintained incrementally
        safe = np.where(valid, diag, 1.0)
        for _ in range(self.dual_iters):
            for a in range(len(A)):
                new = np.where(valid[:, a], np.maximum(0.0, lam[:, a] + (b[:, a] - Ml[:, a]) / safe[:, a]), 0.0)
                delta = new - lam[:, a]
                if not np.any(delta):
                    continue
                lam[:, a] = new
                Ml += M[:, :, a] * delta[:, None]
        D = (lam * b).sum(1) - 0.5 * (lam * Ml).sum(1)
        lb_dual = np.sqrt(np.maximum(2.0 * D, 0.0))
        return np.maximum(lb_dual, self.lower_bounds(q, dq, order))

    def search(
        self,
        queries: np.ndarray,
        k: int,
        nprobe_start: int = 1,
        nprobe_max: int | None = None,
        growth: float = 2.0,
        alpha: float = 1.0,
    ) -> CertifiedResult:
        if not 0 < alpha <= 1.0 + 1e-12:
            raise ValueError("alpha must be in (0, 1]")
        idx = self.ivf._index
        nlist = self.ivf.nlist
        nprobe_max = nlist if nprobe_max is None else min(nprobe_max, nlist)
        from vectorproof.exact import normalize_rows

        Q = np.ascontiguousarray(queries, dtype=np.float32)
        if self.ivf.metric == "cosine":
            Q = normalize_rows(Q)
        nq = len(Q)
        out_i = np.full((nq, k), -1, np.int64)
        out_d = np.full((nq, k), np.inf)
        used = np.zeros(nq, np.int64)
        cert = np.zeros(nq, bool)
        ndis = np.zeros(nq)
        secs = np.zeros(nq)
        for i in range(nq):
            t0 = time.perf_counter()
            q = Q[i : i + 1]
            dq = ((self.C - q.astype(np.float64)) ** 2).sum(1)
            order = np.argsort(dq, kind="stable")
            lb = {"dual": self.dual_lower_bounds, "data": self.data_lower_bounds}.get(self.bound, self.lower_bounds)(q, dq, order)
            # suffix minima of LB over the probing order: min over unprobed cells
            lb_ord = lb[order]
            suffix_min = np.minimum.accumulate(lb_ord[::-1])[::-1]
            best_d = np.full(k, np.inf)
            best_i = np.full(k, -1, np.int64)
            done = 0
            p = max(1, nprobe_start)
            nd = float(nlist)  # coarse quantisation
            while True:
                p = min(p, nprobe_max)
                new = order[done:p].astype(np.int64)[None, :]
                faiss.cvar.indexIVF_stats.reset()
                idx.nprobe = new.shape[1]
                D, I = idx.search_preassigned(q, k, new, dq[new].astype(np.float32))
                nd += float(faiss.cvar.indexIVF_stats.ndis)
                cd = np.r_[best_d, D[0].astype(np.float64)]
                ci = np.r_[best_i, I[0]]
                cd = np.where(ci >= 0, cd, np.inf)
                o = np.lexsort((ci, cd))[:k]
                best_d, best_i = cd[o], ci[o]
                done = p
                rk = np.sqrt(best_d[-1]) if np.isfinite(best_d[-1]) else np.inf
                rem = suffix_min[done] if done < nlist else np.inf
                if done >= nlist or alpha * rk <= rem:
                    cert[i] = (done >= nlist) or (rk <= rem)
                    break
                if done >= nprobe_max:
                    break
                p = max(done + 1, int(np.ceil(done * growth)))
            secs[i] = time.perf_counter() - t0
            out_i[i], out_d[i], used[i], ndis[i] = best_i, best_d, done, nd
        if self.ivf.metric == "cosine":
            out_d = out_d / 2.0
        return CertifiedResult(out_i, out_d, used, cert, ndis, secs)
