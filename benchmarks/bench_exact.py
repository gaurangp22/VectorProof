"""Empirical complexity of the NumPy exact engine.

Measures wall time of ExactSearch.search while varying n, d and the number of
queries, and fits the exponent of a power law t ∝ x^b on log-log axes. The
theory (docs/MATH.md §1) predicts b ≈ 1 in each of n, d and |Q| once the work
is large enough to amortise fixed overheads.

    python benchmarks/bench_exact.py          # writes results/bench_exact/*.csv and a figure
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from vectorproof.exact import ExactSearch
from vectorproof.utils import FIGURES, RESULTS


def _time(n, d, nq, k=10, reps=3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d), dtype=np.float32)
    q = rng.standard_normal((nq, d), dtype=np.float32)
    s = ExactSearch(x)
    s.search(q[:2], k)  # warm-up
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        s.search(q, k)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    rows = []
    for n in [10_000, 30_000, 100_000, 300_000, 1_000_000]:
        rows.append({"vary": "n", "n": n, "d": 128, "nq": 200, "seconds": _time(n, 128, 200)})
    for d in [16, 32, 64, 128, 256, 512, 1024]:
        rows.append({"vary": "d", "n": 100_000, "d": d, "nq": 200, "seconds": _time(100_000, d, 200)})
    for nq in [10, 30, 100, 300, 1000, 3000]:
        rows.append({"vary": "nq", "n": 100_000, "d": 128, "nq": nq, "seconds": _time(100_000, 128, nq)})
    df = pd.DataFrame(rows)
    out = RESULTS / "bench_exact"
    out.mkdir(parents=True, exist_ok=True)
    fits = []
    for v, g in df.groupby("vary"):
        x = np.log(g[v].values.astype(float))
        y = np.log(g.seconds.values)
        b, a = np.polyfit(x[1:], y[1:], 1)  # drop the smallest point (overhead-dominated)
        fits.append({"vary": v, "exponent": b})
        print(f"t ∝ {v}^{b:.2f}")
    df.to_csv(out / "timings.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fits.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vectorproof.plotting import C, _style

    _style()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, (v, lab) in zip(axes, [("n", "base size n (d=128, 200 queries)"), ("d", "dimension d (n=100k)"),
                                   ("nq", "number of queries (n=100k, d=128)")]):
        g = df[df.vary == v]
        ax.loglog(g[v], g.seconds, marker="o", color=C[0])
        b = [f["exponent"] for f in fits if f["vary"] == v][0]
        ax.set_title(f"slope ≈ {b:.2f}")
        ax.set_xlabel(lab)
        ax.set_ylabel("seconds")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_exact_complexity.png", dpi=200)
    fig.savefig(FIGURES / "fig11_exact_complexity.pdf")


if __name__ == "__main__":
    main()
