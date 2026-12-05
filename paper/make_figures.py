"""Paper figures (IEEE two-column sizing) generated from results/.

    .venv/Scripts/python paper/make_figures.py

Every plotted number is read from a CSV written by an experiment; nothing is
typed in by hand. GloVe-100 panels are drawn only if results/glove/ exists.
"""

from __future__ import annotations

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# categorical slots in fixed order (validated reference palette); black = baseline
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, MUTED = "#191919", "#666666"
COL1, COL2 = 3.5, 7.16  # IEEE column / page width in inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.4,
    "lines.markersize": 3.5, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})

DATASETS = [("sift1m", RES, "SIFT-1M")]
if (RES / "glove").exists():
    DATASETS.append(("glove100", RES / "glove", "GloVe-100"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def _hnsw_ivf(root):
    s = pd.read_csv(root / "e1_tradeoff" / "summary.csv")
    s["M"] = s["params"].map(lambda p: ast.literal_eval(p).get("M") if isinstance(p, str) and p.startswith("{") else None)
    h = s[(s["index"] == "faiss-hnsw") & (s["M"] == 16)].groupby("budget").mean(numeric_only=True).reset_index()
    i = s[s["index"] == "faiss-ivfflat"].groupby("budget").mean(numeric_only=True).reset_index()
    return h, i


# ---------------------------------------------------------------- fig: tails
def fig_tails():
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.1))
    styles = {"SIFT-1M": "-", "GloVe-100": "--"}
    for _, root, name in DATASETS:
        if not (root / "e1_tradeoff" / "summary.csv").exists():
            continue
        h, i = _hnsw_ivf(root)
        for d, lab, c, m in ((h, "HNSW", BLUE, "o"), (i, "IVF-Flat", ORANGE, "s")):
            axes[0].plot(d["r10_mean"], d["r10_frac_lt_0.8"].where(d["r10_frac_lt_0.8"] > 0), styles[name], color=c, marker=m,
                         label=f"{lab}, {name}")
            axes[1].plot(d["ndis_mean"], d["r10_frac_lt_0.8"].where(d["r10_frac_lt_0.8"] > 0), styles[name], color=c, marker=m)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylabel(r"failure rate  $P(\mathrm{recall@10}<0.8)$")
    axes[0].set_xlabel("mean recall@10")
    axes[0].axvline(0.95, color=MUTED, lw=0.6, ls=":")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("mean distance computations per query")
    axes[0].legend(loc="lower left")
    axes[0].set_title("(a) tail vs. mean", loc="left")
    axes[1].set_title("(b) tail vs. work", loc="left")
    fig.tight_layout()
    save(fig, "fig_tails")


# ------------------------------------------------- fig: which queries fail
def fig_hardness():
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.1))
    ax = axes[0]
    cols = {16: BLUE, 32: ORANGE, 64: AQUA}
    for _, root, name in DATASETS:
        p = root / "e2_hardness" / "lid_deciles.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d = d[d["config"].str.startswith("faiss-hnsw")]
        for ef, c in cols.items():
            x = d[d["config"].str.endswith(f"ef_search={ef}")]
            ax.plot(x["lid_decile"], x["share_of_all_failures"], "-" if name == "SIFT-1M" else "--", color=c,
                    marker="o", label=f"ef={ef}, {name}")
    ax.axhline(0.1, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("LID decile of the query (10 = hardest)")
    ax.set_ylabel("share of all failing queries")
    ax.set_xticks(range(1, 11))
    ax.legend(loc="upper left", ncol=1)
    ax.set_title("(a) failures concentrate in the high-LID tail", loc="left")

    ax = axes[1]
    sig = [("instability(ef0,2ef0)", "instability", VIOLET), ("lid_hat", r"$\widehat{\mathrm{LID}}$ (free)", BLUE),
           ("boundary", "boundary (free)", AQUA), ("GT:lid", "true LID (reference)", MUTED),
           ("contrast", "contrast (free)", YELLOW), ("short_walk", "short walk (free)", ORANGE)]
    w = 0.8 / len(sig)
    roots = [(r, n) for _, r, n in DATASETS if (r / "e4_adaptive" / "detection_auroc.csv").exists()]
    a = pd.concat([pd.read_csv(r / "e4_adaptive" / "detection_auroc.csv") for r, _ in roots])
    a = a[(a["target"] == 0.8) & a["dataset"].isin(["sift1m", "glove100"])]
    groups = [(ds, ef) for ds in ["sift1m", "glove100"] if ds in set(a["dataset"]) for ef in (16, 32, 64)]
    for j, (s, lab, c) in enumerate(sig):
        ys = [a[(a.dataset == ds) & (a.ef0 == ef) & (a.signal == s)]["auroc"].mean() for ds, ef in groups]
        ax.bar(np.arange(len(groups)) + (j - len(sig) / 2 + 0.5) * w, ys, w * 0.9, color=c, label=lab)
    ax.axhline(0.5, color=INK, lw=0.6)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([("SIFT " if ds == "sift1m" else "GloVe ") + rf"$ef_0$={ef}" for ds, ef in groups], fontsize=6.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUROC for recall@10 < 0.8")
    ax.legend(loc="upper center", ncol=3, fontsize=5.8, bbox_to_anchor=(0.5, 1.0), handlelength=1)
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title("(b) detecting failures without ground truth", loc="left")
    fig.tight_layout()
    save(fig, "fig_hardness")


# --------------------------------------------- fig: restart vs resumption
SIGNALS = [("oracle", "oracle (uses GT)", GREEN, "^"), ("lid_hat", r"$\widehat{\mathrm{LID}}$", BLUE, "o"),
           ("combined", "combined", VIOLET, "D"), ("boundary", "boundary", AQUA, "s"),
           ("random", "random (control)", ORANGE, "x")]


def fig_resume(root, label, tag):
    p = root / "e6b_dense_fixed" / "dense_matched.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d = d[d["policy"] == "two-stage"]
    key = ["mode", "signal", "ef0", "ef1", "rate_target"]
    g = d.groupby(key).agg(ndis=("mean_ndis", "mean"), gm=("gain_mean_dense", "mean"),
                           gf=("gain_frac_lt_0.8_dense", "mean")).reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(COL2, 3.6), sharex=True, sharey="row")
    for j, mode in enumerate(("restart", "resume")):
        for s, lab, c, m in SIGNALS:
            x = g[(g["mode"] == mode) & (g["signal"] == s)]
            for i, col in enumerate(("gm", "gf")):
                y = x[col] * (100 if col == "gf" else 1)
                axes[i, j].scatter(x["ndis"], y, s=4, color=c, marker=m, linewidths=0.5 if m == "x" else 0,
                                   alpha=0.25)
                # upper envelope: best setting in each log-cost bin
                bins = np.logspace(np.log10(380), np.log10(3000), 16)
                b = np.digitize(x["ndis"], bins)
                env = pd.DataFrame({"b": b, "x": x["ndis"].to_numpy(), "y": y.to_numpy()}).groupby("b").agg(
                    x=("x", "median"), y=("y", "max"))
                axes[i, j].plot(env["x"], env["y"], color=c, lw=1.1, marker=m, ms=2.5,
                                label=lab if (i == 0 and j == 0) else None)
        for i in range(2):
            axes[i, j].axhline(0, color=INK, lw=0.7)
            axes[i, j].set_xscale("log")
        axes[0, j].set_title(f"({'ab'[j]}) {mode}: escalated queries are {'re-searched from scratch' if mode == 'restart' else 'resumed'}",
                             loc="left")
        axes[1, j].set_xlabel("mean distance computations per query")
    axes[0, 0].set_ylabel("mean recall@10 gain\nvs. fixed ef at equal cost")
    axes[1, 0].set_ylabel("failure-rate reduction (pp)\nvs. fixed ef at equal cost")
    for ax in axes[0]:
        ax.set_ylim(-0.12, 0.05)
    for ax in axes[1]:
        ax.set_ylim(-20, 10)
    fig.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.01, 0.995, f"{label}. Dots: all policy settings (mean of 5 test splits); lines: best setting per cost bin.",
             fontsize=6.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, f"fig_resume_{tag}")


# ------------------------------------------------------- fig: conformal
def fig_conformal():
    rows = []
    # SIFT only: on GloVe the single budget is mostly exact-search fallback, so a
    # saving relative to it is not comparable (reported in the text instead).
    for ds, root, name in DATASETS[:1]:
        p = root / "e6_novel" / "conformal.csv"
        if not p.exists():
            continue
        c = pd.read_csv(p)
        c = c[c["dataset"] == ds]
        f = c[c.policy == "conformal-fixed"].set_index(["split", "target", "alpha"])["mean_ndis"]
        m = c[c.policy == "conformal-mondrian"].copy()
        base = f.reindex(pd.MultiIndex.from_frame(m[["split", "target", "alpha"]])).to_numpy()
        m["save_resume"] = 100 * (1 - m["mean_ndis"].to_numpy() / base)
        m["save_restart"] = 100 * (1 - m["mean_ndis_restart"].to_numpy() / base)
        s = m.groupby(["target", "alpha", "score", "ef0", "bins"])[["save_resume", "save_restart"]].mean().reset_index()
        s["name"] = name
        rows.append(s)
    if not rows:
        return
    s = pd.concat(rows)
    cells = sorted(set(zip(s.target, s.alpha)))
    names = list(dict.fromkeys(s.name))
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    rng = np.random.default_rng(0)
    for k, name in enumerate(names):
        for i, (t, a) in enumerate(cells):
            x = s[(s.name == name) & (s.target == t) & (s.alpha == a)]
            off = (k - (len(names) - 1) / 2) * 0.35
            for col, c, m, lab in (("save_resume", BLUE, "o", "Mondrian + resumption"),
                                   ("save_restart", ORANGE, "x", "Mondrian + restart")):
                ax.scatter(i + off + rng.uniform(-0.08, 0.08, len(x)), x[col], s=5, color=c, marker=m,
                           linewidths=0.6 if m == "x" else 0, alpha=0.7,
                           label=lab if (i == 0 and k == 0) else None)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"$r^*$={t:g}\n$\\alpha$={a:g}" for t, a in cells], fontsize=6)
    ax.set_ylabel("cost saving vs. one conformal ef (%)")
    ax.legend(loc="lower left", markerscale=2)
    if len(names) > 1:
        ax.set_title("left of each tick: " + names[0] + ";  right: " + names[1], fontsize=6.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_conformal")


# ------------------------------------------------- fig: certification gap
def fig_certificate():
    g = pd.read_csv(RES / "e6_novel" / "certification_gap.csv")
    lim = pd.read_csv(RES / "e6_novel" / "exact_cell_limit.csv")
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.0))
    ax = axes[0]
    gd = g[g["d"].notna()]
    for b, lab, c, m in (("oracle", "needed (oracle)", GREEN, "^"), ("bisector(A=8)", "bisector", ORANGE, "o"),
                         ("dual(A=16)", "Lagrangian dual", VIOLET, "D"), ("data(A=8)", "PCA box", AQUA, "s")):
        x = gd[gd.bound == b]
        ax.plot(x["d"], x["frac_cells"], color=c, marker=m, label=lab)
    for ds, root, name in DATASETS:
        pg = root / "e6_novel" / "certification_gap.csv"
        if not pg.exists():
            continue
        r = pd.read_csv(pg)
        r = r[r.dataset == ds]
        for b, c, m in (("oracle", GREEN, "^"), ("bisector(A=8)", ORANGE, "o")):
            v = r[r.bound == b]["frac_cells"]
            if len(v):
                ax.scatter([128 if ds == "sift1m" else 100], v, color=c, marker="*" if ds == "sift1m" else "P", s=40, zorder=5)
        ax.annotate(name, (128 if ds == "sift1m" else 100, r[r.bound == "bisector(A=8)"]["frac_cells"].mean()),
                    textcoords="offset points", xytext=(-4, 5), ha="right", fontsize=6, color=MUTED)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("dimension $d$")
    ax.set_ylabel("fraction of IVF cells scanned")
    ax.legend(loc="upper left", fontsize=6)
    ax.set_title("(a) certificate cost", loc="left")

    ax = axes[1]
    m = lim.groupby("d").mean(numeric_only=True).reset_index()
    for col, lab, c, mk in (("cells_with_a_neighbour", "contain a top-10 nbr.", GREEN, "^"),
                            ("open_bisector", "open: bisector", ORANGE, "o"),
                            ("open_data_box", "open: PCA box", AQUA, "s"),
                            ("open_exact_cell", "open: exact cell dist.", INK, "D")):
        ax.plot(m["d"], m[col], color=c, marker=mk, label=lab)
    ax.axhline(128, color=MUTED, lw=0.6, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("dimension $d$")
    ax.set_ylabel("cells (of 128)")
    ax.legend(loc="upper left", fontsize=6)
    ax.set_title("(b) cells left open", loc="left")

    ax = axes[2]
    ax.plot(m["d"], m["median_cell_dist_over_rk"], color=VIOLET, marker="D", label="query-to-cell distance")
    ax.plot(m["d"], m["median_nearest_point_in_cell_over_rk"], color=BLUE, marker="o", label="query-to-nearest-point")
    ax.axhline(1, color=INK, lw=0.7)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_yticks([0.4, 0.7, 1, 2, 4])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("dimension $d$")
    ax.set_ylabel(r"median over cells, $/\,r_{10}$")
    ax.legend(loc="upper right", fontsize=6)
    ax.set_title("(c) distance ratios", loc="left")
    fig.tight_layout()
    save(fig, "fig_certificate")


# ------------------------------------------------------------ fig: churn
def fig_churn():
    ch = pd.read_csv(RES / "e5_dynamic" / "churn.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COL1 * 1.0, 1.7))
    for (b, v), c, ls in ((("usearch-hnsw", "native updates"), BLUE, "-"), (("usearch-hnsw", "explicit rebuild"), BLUE, ":"),
                          (("faiss-ivfflat", "native updates"), ORANGE, "-")):
        x = ch[(ch.backend == b) & (ch.variant == v) & (ch.budget == 16)].groupby("replaced_frac").mean(numeric_only=True).reset_index()
        lab = ("HNSW" if "hnsw" in b else "IVF") + (", rebuild" if "rebuild" in v else ", native")
        axes[0].plot(100 * x["replaced_frac"], x["r10_frac_lt_0.8"] * 100, ls, color=c, marker="o", label=lab)
        if "hnsw" in b:
            axes[1].plot(100 * x["replaced_frac"], x["self_reach"] * 100, ls, color=c, marker="o", label=lab)
    axes[0].set_ylabel("failure rate (%)")
    axes[1].set_ylabel("self-reachable points (%)")
    for ax in axes:
        ax.set_xlabel("points replaced (%)")
    axes[0].legend(fontsize=5.5, loc="center right", bbox_to_anchor=(1.0, 0.3))
    fig.tight_layout()
    save(fig, "fig_churn")


if __name__ == "__main__":
    fig_tails()
    fig_hardness()
    for ds, root, name in DATASETS:
        fig_resume(root, name, ds)
    fig_conformal()
    fig_certificate()
    fig_churn()
