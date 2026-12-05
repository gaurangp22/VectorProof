"""Publication figures generated from results/ (never from hard-coded numbers).

Each ``fig_*`` function reads the CSV/NPZ outputs of one experiment and writes
``figures/<name>.png`` (and ``.pdf``). Missing inputs are skipped with a note so
that partial reproductions still produce whatever figures they can.
"""

from __future__ import annotations

import ast
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vectorproof.utils import FIGURES, RESULTS  # noqa: E402

# validated categorical palette (fixed order, never cycled)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 220, "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 4.5, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "font.family": "DejaVu Sans",
    })


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  figure {name}")


def _label(row):
    p = ast.literal_eval(row["params"]) if isinstance(row["params"], str) else {}
    idx = row["index"].replace("faiss-", "")
    if "M" in p:
        return f"{idx} M={p['M']}"
    if "m" in p:
        return f"{idx} m={p['m']}" + (f" +rerank" if p.get("refine", 1) > 1 else "")
    return idx


# ------------------------------------------------------------------ E1
def fig_tradeoff():
    df = pd.read_csv(RESULTS / "e1_tradeoff" / "summary.csv")
    df["label"] = df.apply(_label, axis=1)
    keep = ["hnsw M=16", "usearch-hnsw M=16", "ivfflat", "ivfpq m=16", "ivfpq m=64", "ivfpq m=16 +rerank"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for ax, (col, title) in zip(axes, [("r10_mean", "Mean recall@10"), ("r10_p5", "5th-percentile recall@10")]):
        for ci, lab in enumerate(keep):
            g = df[df.label == lab]
            if g.empty:
                continue
            a = g.groupby("budget").agg(x=("lat_ms_p50", "mean"), y=(col, "mean"), s=(col, "std")).reset_index()
            ax.errorbar(a.x, a.y, yerr=a.s.fillna(0), color=C[ci], marker="o", label=lab, capsize=2, elinewidth=1)
        flat = df[df["index"] == "faiss-flat"]
        if not flat.empty:
            ax.axvline(flat.lat_ms_p50.iloc[0], color=INK2, ls=":", lw=1.2)
            ax.text(flat.lat_ms_p50.iloc[0], 0.02, " exact\n (FAISS flat)", color=INK2, fontsize=7, va="bottom")
        ax.set_xscale("log")
        ax.set_xlabel("median single-query latency (ms, 1 thread, log scale)")
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("recall@10")
    axes[1].legend(loc="lower right")
    fig.suptitle("SIFT-1M: recall–latency trade-off (error bars: std over 3 construction seeds)", fontsize=10)
    _save(fig, "fig1_recall_vs_latency")

    # Pareto frontier of mean and p5 recall vs. distance computations
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for ci, lab in enumerate(["hnsw M=8", "hnsw M=16", "hnsw M=32", "ivfflat"]):
        g = df[(df.label == lab) & (df.seed == 0)].sort_values("budget")
        if g.empty:
            continue
        ax.plot(g.ndis_mean, g.r10_mean, color=C[ci], marker="o", label=f"{lab}: mean")
        ax.plot(g.ndis_mean, g.r10_p5, color=C[ci], marker="s", ls="--", label=f"{lab}: p5")
    ax.set_xscale("log")
    ax.set_xlabel("distance computations per query (log)")
    ax.set_ylabel("recall@10")
    ax.set_ylim(0, 1.02)
    ax.legend(ncol=2, fontsize=7, loc="lower right")
    ax.set_title("SIFT-1M: mean vs 5th-percentile recall at equal work")
    _save(fig, "fig1b_mean_vs_p5_by_work")


def fig_per_query():
    z = np.load(RESULTS / "e1_tradeoff" / "per_query_recall10.npz")
    df = pd.read_csv(RESULTS / "e1_tradeoff" / "summary.csv")
    df["label"] = df.apply(_label, axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    keys = [k for k in z.files if k.startswith("faiss-hnsw|{'M': 16") and k.endswith(("|16", "|32", "|64", "|128")) and "|s0|" in k]
    keys = sorted(keys, key=lambda k: int(k.split("|")[-1]))
    vals = np.round(np.linspace(0, 1, 11), 1)
    w = 0.2
    for i, k in enumerate(keys):
        r = np.round(z[k] * 10) / 10
        frac = [(r == v).mean() for v in vals]
        ax.bar(vals + (i - 1.5) * w / 1, frac, width=w * 0.9 / 1, color=C[i], label=f"ef={k.split('|')[-1]} (mean {z[k].mean():.3f})")
    ax.set_yscale("log")
    ax.set_xlabel("per-query recall@10")
    ax.set_ylabel("fraction of queries (log)")
    ax.set_title("HNSW M=16 on SIFT-1M: per-query recall")
    ax.legend(loc="upper left")
    # iso-mean comparison: for each family pick the config with mean closest to 0.95
    ax = axes[1]
    target = 0.95
    fams = ["hnsw M=16", "ivfflat", "ivfpq m=64", "ivfpq m=16 +rerank", "usearch-hnsw M=16"]
    for ci, fam in enumerate(fams):
        g = df[(df.label == fam) & (df.seed == 0)]
        if g.empty:
            continue
        row = g.iloc[(g.r10_mean - target).abs().argmin()]
        key = f"{row['index']}|{row['params']}|s0|{row['budget'] if not pd.isna(row['budget']) else None}"
        key = key.replace(".0", "") if key not in z.files else key
        if key not in z.files:
            continue
        r = np.sort(z[key])
        ecdf = np.arange(1, len(r) + 1) / len(r)
        ax.step(r, ecdf, where="post", color=C[ci], label=f"{fam} ({row['budget_param']}={int(row['budget'])}): mean {row['r10_mean']:.3f}, "
                f"{100 * row['r10_frac_lt_0.8']:.1f}% <0.8")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.05)
    ax.set_xlabel("per-query recall@10")
    ax.set_ylabel("fraction of queries with recall ≤ x (log)")
    ax.set_title(f"Configurations with mean recall ≈ {target}")
    ax.legend(fontsize=6.5, loc="upper left")
    _save(fig, "fig2_per_query_recall")

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for ci, fam in enumerate(["hnsw M=8", "hnsw M=16", "hnsw M=32", "usearch-hnsw M=16", "ivfflat", "ivfpq m=16", "ivfpq m=32", "ivfpq m=64"]):
        g = df[(df.label == fam)]
        g = g[g["r10_frac_lt_0.8"] > 0]
        ax.plot(g.r10_mean, g["r10_frac_lt_0.8"], ls="none", marker="o", color=C[ci % 8], label=fam, alpha=0.85)
    ax.set_yscale("log")
    ax.set_xlabel("mean recall@10")
    ax.set_ylabel("fraction of queries with recall@10 < 0.8 (log)")
    ax.set_title("SIFT-1M: what the mean hides")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, "fig3_mean_vs_failure_rate")


def fig_memory():
    df = pd.read_csv(RESULTS / "e1_tradeoff" / "summary.csv")
    df["label"] = df.apply(_label, axis=1)
    g = df[df.seed == 0].groupby("label").agg(mem=("bytes_per_vector", "first"), best=("r10_mean", "max"),
                                               p5=("r10_p5", "max"), build=("build_s", "first")).reset_index()
    g = g.sort_values("mem")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(g.mem, g.best, ls="none", marker="o", color=C[0], label="best mean recall@10 over budgets")
    ax.plot(g.mem, g.p5, ls="none", marker="s", color=C[1], label="best 5th-percentile recall@10")
    for _, r in g.iterrows():
        ax.annotate(r["label"], (r.mem, r.best), fontsize=6.5, color=INK2, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("index size (bytes per vector, log; raw float32 = 512)")
    ax.set_ylabel("recall@10")
    ax.set_title("SIFT-1M: memory vs. attainable accuracy")
    ax.legend(loc="lower right")
    _save(fig, "fig10_memory_vs_accuracy")


# ------------------------------------------------------------------ E2
def fig_hardness():
    dec = pd.read_csv(RESULTS / "e2_hardness" / "lid_deciles.csv")
    ood = pd.read_csv(RESULTS / "e2_hardness" / "ood.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    cfgs = [c for c in dec.config.unique() if "hnsw" in c]
    for ci, c in enumerate(cfgs):
        g = dec[dec.config == c]
        lab = c.split("|")[-1]
        ax.plot(g.lid_decile, g.recall_mean, color=C[ci], marker="o", label=f"HNSW {lab}: mean")
        ax.plot(g.lid_decile, g.recall_p5, color=C[ci], marker="s", ls="--", label=f"HNSW {lab}: p5")
    ax.set_xlabel("decile of ground-truth LID (1 = lowest)")
    ax.set_ylabel("recall@10 within decile")
    ax.set_xticks(range(1, 11))
    ax.set_title("SIFT-1M: recall by local intrinsic dimensionality")
    ax.legend(fontsize=7)
    ax = axes[1]
    sets = list(ood[ood.dataset == "sift-1m"].query_set.unique())
    sub = ood[(ood.dataset == "sift-1m")]
    cfg = sub.groupby(["index", "budget"]).size().index.tolist()
    w = 0.8 / max(len(cfg), 1)
    for ci, (ix, b) in enumerate(cfg):
        g = sub[(sub["index"] == ix) & (sub.budget == b)].set_index("query_set").reindex(sets)
        xs = np.arange(len(sets)) + (ci - (len(cfg) - 1) / 2) * w
        ax.bar(xs, g["r10_frac_lt_0.8"], width=w * 0.9, color=C[ci],
               label=f"{ix.replace('faiss-', '')} {'ef' if 'hnsw' in ix else 'nprobe'}={b}")
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([s.replace("-", "\n", 1) for s in sets], fontsize=7)
    ax.set_ylabel("fraction of queries with recall@10 < 0.8")
    ax.set_title("SIFT-1M: out-of-distribution query sets")
    ax.legend(fontsize=6.5)
    _save(fig, "fig4_hardness_and_ood")


# ------------------------------------------------------------------ E3
def fig_scaling():
    df = pd.read_csv(RESULTS / "e3_scaling" / "dimension.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    panels = [("faiss-hnsw", 64, "HNSW M=16, ef=64"), ("faiss-ivfflat", 16, "IVF-Flat nlist=√n, nprobe=16")]
    gens = ["uniform", "gaussian", "clustered"]
    for ax, (ix, b, title) in zip(axes[:2], panels):
        for ci, gname in enumerate(gens):
            g = df[(df.generator == gname) & (df["index"] == ix) & (df.budget == b)]
            a = g.groupby("d").agg(m=("r10_mean", "mean"), p5=("r10_p5", "mean"), lo=("r10_mean", "min"), hi=("r10_mean", "max")).reset_index()
            ax.plot(a.d, a.m, color=C[ci], marker="o", label=f"{gname}: mean")
            ax.fill_between(a.d, a.lo, a.hi, color=C[ci], alpha=0.15, lw=0)
            ax.plot(a.d, a.p5, color=C[ci], marker="s", ls="--", label=f"{gname}: p5")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("dimension d (log2)")
        ax.set_ylabel("recall@10")
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
    axes[0].legend(fontsize=6.5)
    ax = axes[2]
    for ci, gname in enumerate(gens):
        g = df[(df.generator == gname) & (df["index"] == "faiss-hnsw") & (df.budget == 64)].groupby("d").lid_median.mean()
        ax.plot(g.index, g.values, color=C[ci], marker="o", label=gname)
    ax.plot([4, 512], [4, 512], color=INK2, ls=":", lw=1, label="LID = d")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("dimension d (log2)")
    ax.set_ylabel("median ground-truth LID (log2)")
    ax.set_title("Intrinsic vs. ambient dimension")
    ax.legend(fontsize=7)
    fig.suptitle("Synthetic data, n = 100,000: band = range over 2 seeds", fontsize=10)
    _save(fig, "fig5_dimensionality")

    s = pd.read_csv(RESULTS / "e3_scaling" / "size.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    for ax, ix, title in zip(axes, ["faiss-hnsw", "faiss-ivfflat"], ["HNSW M=16 (fixed ef)", "IVF-Flat, nlist=√n (fixed nprobe)"]):
        for ci, b in enumerate(sorted(s[s["index"] == ix].budget.unique())):
            g = s[(s["index"] == ix) & (s.budget == b)]
            ax.plot(g.n, g.r10_mean, color=C[ci], marker="o", label=f"{'ef' if 'hnsw' in ix else 'nprobe'}={b}: mean")
            ax.plot(g.n, g.r10_p5, color=C[ci], marker="s", ls="--", label=f"{'ef' if 'hnsw' in ix else 'nprobe'}={b}: p5")
        ax.set_xscale("log")
        ax.set_xlabel("number of base vectors n (SIFT prefix, log)")
        ax.set_title(title)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("recall@10")
    _save(fig, "fig5b_dataset_size")


# ------------------------------------------------------------------ E4
def _frontier(x, y):
    o = np.argsort(x)
    x, y = np.asarray(x)[o], np.asarray(y)[o]
    keep = []
    best = -np.inf
    for i in range(len(x)):
        if y[i] > best + 1e-12:
            keep.append(i)
            best = y[i]
    return x[keep], y[keep]


def fig_adaptive():
    b = pd.read_csv(RESULTS / "e4_adaptive" / "policies.csv.gz")
    for ds in b.dataset.unique():
        d = b[b.dataset == ds]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
        for ax, (col, lab, better) in zip(axes, [("mean_recall", "mean recall@10", 1), ("p5_recall", "5th-percentile recall@10", 1),
                                                 ("frac_lt_0.8", "fraction of queries with recall@10 < 0.8", -1)]):
            fx = d[d.policy == "fixed"].groupby("ef0")[["mean_ndis", col]].mean().sort_values("mean_ndis")
            ax.plot(fx.mean_ndis, fx[col], color=INK, marker="o", ms=3, label="fixed ef (baseline)")
            two = d[d.policy == "two-stage"].groupby(["signal", "ef0", "ef1", "rate_target"])[["mean_ndis", col]].mean().reset_index()
            for ci, sig in enumerate(["combined", "boundary", "lid_hat", "contrast", "short_walk", "random", "oracle"]):
                g = two[two.signal == sig]
                if g.empty:
                    continue
                x, y = _frontier(g.mean_ndis, better * g[col])
                ax.plot(x, better * y, color=C[ci], lw=1.6, ls="--" if sig in ("random", "oracle") else "-",
                        label=f"two-stage: {sig}" + (" (control)" if sig == "random" else " (uses GT)" if sig == "oracle" else ""))
            st = d[d.policy == "stability-doubling"].groupby(["signal", "ef0", "ef1"])[["mean_ndis", col]].mean().reset_index()
            if not st.empty:
                x, y = _frontier(st.mean_ndis, better * st[col])
                ax.plot(x, better * y, color=C[7], marker="^", ls=":", lw=1.4, label="stability doubling")
            ax.set_xscale("log")
            lo, hi = fx.mean_ndis.min(), fx.mean_ndis.max()
            ax.set_xlim(lo * 0.9, hi * 1.1)
            if better < 0:
                ax.set_yscale("log")
            ax.set_xlabel("mean distance computations per query (log)")
            ax.set_ylabel(lab)
        axes[0].legend(fontsize=6.3, loc="lower right")
        fig.suptitle(f"{ds}: adaptive vs fixed-budget HNSW search (test splits, mean of 5; upper/lower envelope over policy settings)", fontsize=9.5)
        _save(fig, f"fig6_adaptive_{ds}")

    a = pd.read_csv(RESULTS / "e4_adaptive" / "detection_auroc.csv")
    a = a[(a.target == 0.8)]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    sigs = list(a.signal.unique())
    groups = a.groupby(["dataset", "ef0"]).size().index.tolist()
    w = 0.8 / len(groups)
    for ci, (ds, ef0) in enumerate(groups):
        g = a[(a.dataset == ds) & (a.ef0 == ef0)].set_index("signal").reindex(sigs)
        ax.bar(np.arange(len(sigs)) + (ci - (len(groups) - 1) / 2) * w, g.auroc, width=w * 0.9, color=C[ci % 8],
               label=f"{ds}, ef0={ef0} (base rate {g.base_rate.iloc[0]:.1%})")
    ax.axhline(0.5, color=INK2, ls=":", lw=1)
    ax.set_xticks(range(len(sigs)))
    ax.set_xticklabels(sigs, rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("AUROC for recall@10 < 0.8")
    ax.set_ylim(0, 1)
    ax.set_title("Can a query detect its own failure? (GT: = uses ground truth, reference only)")
    ax.legend(fontsize=6.5, ncol=2, loc="lower left")
    _save(fig, "fig7_failure_detection_auroc")


def fig_certificate():
    p = RESULTS / "e4_adaptive" / "certified_ivf.csv"
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ax = axes[0]
    for ds in df.dataset.unique():
        d = df[df.dataset == ds]
        f = d[d.policy == "fixed-nprobe"].sort_values("mean_ndis")
        ax.plot(f.mean_ndis, f.r10_mean, color=C[0], marker="o", label="fixed nprobe: mean")
        ax.plot(f.mean_ndis, f.r10_p5, color=C[0], marker="s", ls="--", label="fixed nprobe: p5")
        c = d[d.policy == "certified-ivf"].sort_values("mean_ndis")
        ax.plot(c.mean_ndis, c.r10_mean, color=C[1], marker="D", label="bisector rule α (mean)")
        for _, r in c.iterrows():
            ax.annotate(f"α={r.param:g}\n{100 * r.certified_frac:.0f}% cert.", (r.mean_ndis, r.r10_mean), fontsize=6,
                        color=INK2, xytext=(3, -14), textcoords="offset points")
        o = d[d.policy == "oracle-nprobe"]
        ax.plot(o.mean_ndis, o.r10_mean, color=C[2], marker="*", ms=11, ls="none", label="oracle: minimal exact nprobe")
        ax.set_title(f"{ds}: certified / relaxed probing (IVF-Flat)")
    ax.set_xscale("log")
    ax.set_xlabel("mean distance computations per query (log)")
    ax.set_ylabel("recall@10")
    ax.legend(fontsize=6.5, loc="lower right")
    q = RESULTS / "e4_adaptive" / "certificate_vs_dim.csv"
    if q.exists():
        v = pd.read_csv(q)
        ax = axes[1]
        nl = v[v.policy == "fixed-nprobe"].param.max()
        o = v[v.policy == "oracle-nprobe"].sort_values("d")
        c = v[(v.policy == "certified-ivf") & (v.param == 1.0)].sort_values("d")
        ax.plot(o.d, o.mean_nprobe / nl, color=C[2], marker="o", label="oracle (minimal cells for exact top-10)")
        ax.plot(c.d, c.mean_nprobe / nl, color=C[1], marker="D", label="certificate α = 1 (guaranteed exact)")
        ax.set_xlabel("dimension d (Gaussian, n = 100,000)")
        ax.set_ylabel("fraction of IVF cells scanned")
        ax.set_ylim(0, 1.05)
        ax.set_title("The certification gap grows with dimension")
        ax.legend(fontsize=7)
    _save(fig, "fig8_certified_ivf")


# ------------------------------------------------------------------ E5
def fig_dynamic():
    base = RESULTS / "e5_dynamic"
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    g = pd.read_csv(base / "growth.csv")
    ax = axes[0]
    for ci, (ix, b) in enumerate(g.groupby(["index", "budget"]).size().index):
        h = g[(g["index"] == ix) & (g.budget == b)]
        ax.plot(h.n, h.r10_mean, color=C[ci], marker="o", label=f"{ix} @{b}: mean")
        ax.plot(h.n, h.r10_p5, color=C[ci], marker="s", ls="--", lw=1.4, label=f"{ix} @{b}: p5")
    ax.set_xlabel("live vectors (SIFT, inserted in 100k chunks)")
    ax.set_ylabel("recall@10")
    ax.set_title("Growth")
    ax.legend(fontsize=5.8)
    d = pd.read_csv(base / "drift.csv")
    ax = axes[1]
    d = d[d.budget == d[d["index"].str.startswith("ivf")].budget.min()]
    for ci, sh in enumerate(sorted(d["shift"].unique())):
        for ls, ix in (("-", "ivf-flat (trained on phase 0)"), ("--", "ivf-flat (rebuilt)")):
            h = d[(d["shift"] == sh) & (d["index"] == ix)].groupby("phase").r10_mean.agg(["mean", "std"]).reset_index()
            ax.errorbar(h.phase, h["mean"], yerr=h["std"], color=C[ci], ls=ls, marker="o", capsize=2, elinewidth=1,
                        label=f"shift={sh}: {'frozen' if 'phase 0' in ix else 'rebuilt'}")
    ax.set_xlabel("phase (each adds 40k vectors from the shifted mixture)")
    ax.set_ylabel("mean recall@10, current-phase queries")
    ax.set_title(f"Drift: IVF-Flat, nprobe={int(d.budget.iloc[0])} (±std, 3 seeds)")
    ax.legend(fontsize=5.8, ncol=2)
    c = pd.read_csv(base / "churn.csv").dropna(subset=["cycle"])
    ax = axes[2]
    ci = 0
    for (be, b), h in c.groupby(["backend", "budget"]):
        for ls, var in (("-", "native updates"), ("--", "explicit rebuild")):
            k = h[h.variant == var].groupby("replaced_frac").r10_mean.mean()
            ax.plot(k.index * 100, k.values, color=C[ci], ls=ls, marker="o",
                    label=f"{be} @{int(b)}: {var}")
        ci += 1
    ax.set_xlabel("cumulative replaced fraction of the live set (%)")
    ax.set_ylabel("mean recall@10")
    ax.set_title("Delete/insert churn (200k live SIFT vectors)")
    ax.legend(fontsize=5.8)
    _save(fig, "fig9_dynamic")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ax = axes[0]
    ci = 0
    for (be, b), h in c[c.backend == "usearch-hnsw"].groupby(["backend", "budget"]):
        for ls, var in (("-", "native updates"), ("--", "explicit rebuild")):
            k = h[h.variant == var].groupby("replaced_frac").self_reach.mean()
            ax.plot(k.index * 100, 100 * (1 - k.values), color=C[ci], ls=ls, marker="o", label=f"ef={int(b)}: {var}")
        ci += 1
    ax.set_xlabel("cumulative replaced fraction (%)")
    ax.set_ylabel("points not found by self-query (%)")
    ax.set_title("usearch HNSW: unreachable points under churn")
    ax.legend(fontsize=7)
    ax = axes[1]
    dd = pd.read_csv(base / "drift.csv")
    dd = dd[dd["index"] == "ivf-flat (trained on phase 0)"]
    for ci, sh in enumerate(sorted(dd["shift"].unique())):
        h = dd[(dd["shift"] == sh)].groupby("phase").list_max_over_mean.mean()
        ax.plot(h.index, h.values, color=C[ci], marker="o", label=f"shift={sh}")
    ax.set_xlabel("phase")
    ax.set_ylabel("largest / mean inverted-list size")
    ax.set_yscale("log")
    ax.set_title("Drift: IVF list imbalance with frozen centroids")
    ax.legend(fontsize=7)
    _save(fig, "fig9b_dynamic_diagnostics")


# ------------------------------------------------------------------ E6
def fig_resume():
    b = pd.read_csv(RESULTS / "e6_novel" / "policies_restart_vs_resume.csv.gz")
    for ds in b.dataset.unique():
        d = b[b.dataset == ds]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
        for ax, (col, lab, better) in zip(axes, [("mean_recall", "mean recall@10", 1), ("p5_recall", "5th-percentile recall@10", 1),
                                                 ("frac_lt_0.8", "fraction of queries with recall@10 < 0.8", -1)]):
            fx = d[(d.policy == "fixed") & (d["mode"] == "restart")].groupby("ef0")[["mean_ndis", col]].mean().sort_values("mean_ndis")
            ax.plot(fx.mean_ndis, fx[col], color=INK, marker="o", ms=3, label="fixed ef (baseline)")
            ci = 0
            for mode, ls in (("restart", "--"), ("resume", "-")):
                for sig in ("combined", "random", "oracle"):
                    g = d[(d.policy == "two-stage") & (d["mode"] == mode) & (d.signal == sig)]
                    g = g.groupby(["ef0", "ef1", "rate_target"])[["mean_ndis", col]].mean().reset_index()
                    x, y = _frontier(g.mean_ndis, better * g[col])
                    ax.plot(x, better * y, color=C[["combined", "random", "oracle"].index(sig)], ls=ls, lw=1.6,
                            label=f"{mode}: {sig}")
                st = d[(d.policy == "stability-doubling") & (d["mode"] == mode)]
                st = st.groupby(["signal", "ef0", "ef1"])[["mean_ndis", col]].mean().reset_index()
                if not st.empty:
                    x, y = _frontier(st.mean_ndis, better * st[col])
                    ax.plot(x, better * y, color=C[6], ls=ls, marker="^", ms=3.5, lw=1.4, label=f"{mode}: stability doubling")
            ax.set_xscale("log")
            ax.set_xlim(fx.mean_ndis.min() * 0.9, fx.mean_ndis.max() * 1.1)
            if better < 0:
                ax.set_yscale("log")
            ax.set_xlabel("mean distance computations per query (log)")
            ax.set_ylabel(lab)
        axes[0].legend(fontsize=6.2, loc="lower right")
        fig.suptitle(f"{ds}: restart (dashed) vs lossless resumption (solid); envelopes over policy settings, mean of 5 test splits", fontsize=9.5)
        _save(fig, f"fig12_resume_vs_restart_{ds}")


def fig_conformal():
    c = pd.read_csv(RESULTS / "e6_novel" / "conformal.csv")
    for ds in c.dataset.unique():
        d = c[c.dataset == ds]
        targets = sorted(d.target.unique())
        fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.5), squeeze=False)
        for ax, t in zip(axes[0], targets):
            for ci, alpha in enumerate(sorted(d.alpha.unique())):
                fx = d[(d.target == t) & (d.alpha == alpha) & (d.policy == "conformal-fixed")]
                m = d[(d.target == t) & (d.alpha == alpha) & (d.policy == "conformal-mondrian") & (d.score == "budget-regression")]
                if fx.empty:
                    continue
                base = fx.mean_ndis.mean()
                g = m.groupby(["ef0", "bins"]).agg(cov=("coverage", "mean"), covmin=("coverage", "min"), nd=("mean_ndis", "mean")).reset_index()
                ax.plot(g.nd / base, g["cov"], ls="none", marker="o", color=C[ci], alpha=0.8,
                        label=f"Mondrian, α={alpha} (mean over 20 splits)")
                ax.plot([1.0], [fx.coverage.mean()], marker="*", ms=12, color=C[ci], ls="none", label=f"single conformal ef, α={alpha}")
                ax.axhline(1 - alpha, color=C[ci], ls=":", lw=1)
            ax.axvline(1.0, color=INK2, lw=0.8)
            ax.set_xlabel("cost relative to single conformal ef")
            ax.set_ylabel(f"test coverage P(recall@10 ≥ {t})")
            ax.set_title(f"target r* = {t}")
        axes[0][0].legend(fontsize=6.5, loc="lower right")
        fig.suptitle(f"{ds}: distribution-free tail guarantees (dotted line = 1 - α)", fontsize=10)
        _save(fig, f"fig13_conformal_{ds}")


def fig_cert_anatomy():
    g = pd.read_csv(RESULTS / "e6_novel" / "certification_gap.csv")
    lim = pd.read_csv(RESULTS / "e6_novel" / "exact_cell_limit.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    gd = g[g.dataset.str.startswith("gaussian")]
    for ci, b in enumerate(["oracle", "bisector(A=8)", "dual(A=16)", "data(A=8)"]):
        h = gd[gd.bound == b].sort_values("d")
        ax.plot(h.d, h.frac_cells, color=C[ci], marker="o", label=b.replace("oracle", "oracle (minimal, uses GT)"))
    s = g[g.dataset == "sift1m"]
    for ci, b in enumerate(["oracle", "bisector(A=8)", "dual(A=16)", "data(A=8)"]):
        h = s[s.bound == b]
        if not h.empty:
            ax.plot([128], h.frac_cells, color=C[ci], marker="*", ms=11, ls="none")
    ax.text(128, 0.03, "SIFT-1M ★", fontsize=7, color=INK2, ha="center")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("dimension d (Gaussian, n = 100k, nlist = 316)")
    ax.set_ylabel("fraction of IVF cells scanned")
    ax.set_ylim(0, 1.05)
    ax.set_title("Certified probing: geometry vs data-aware bounds")
    ax.legend(fontsize=7)
    ax = axes[1]
    a = lim.groupby("d")[["cells_with_a_neighbour", "open_bisector", "open_data_box", "open_exact_cell"]].mean()
    for ci, (col, lab) in enumerate([("cells_with_a_neighbour", "cells that contain a top-10 neighbour"),
                                     ("open_bisector", "left open by bisector bound"),
                                     ("open_data_box", "left open by data-aware box bound"),
                                     ("open_exact_cell", "left open by EXACT cell distance (best possible geometry)")]):
        ax.plot(a.index, a[col], color=C[ci], marker="o", label=lab)
    ax.axhline(128, color=INK2, ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("dimension d (Gaussian, n = 20k, nlist = 128)")
    ax.set_ylabel("number of cells (of 128)")
    ax.set_title("Exact cell distance still fails in high d")
    ax.legend(fontsize=6.5)
    _save(fig, "fig14_certification_anatomy")


ALL = [fig_tradeoff, fig_per_query, fig_memory, fig_hardness, fig_scaling, fig_adaptive, fig_certificate, fig_dynamic,
       fig_resume, fig_conformal, fig_cert_anatomy]


def make_all():
    _style()
    for f in ALL:
        try:
            f()
        except FileNotFoundError as e:
            print(f"  skip {f.__name__}: missing {e.filename}")
        except Exception:  # keep going; report
            print(f"  FAILED {f.__name__}")
            traceback.print_exc()
