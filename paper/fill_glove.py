"""Write paper/glove_numbers.tex from results/glove/ (GloVe-100 replication).

    .venv/Scripts/python paper/fill_glove.py

Every sentence is a template filled with numbers read from experiment outputs.
A part whose results do not exist yet renders as a red "pending" marker, so the
paper never states a GloVe number that was not measured.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "results" / "glove"
OUT = Path(__file__).resolve().parent / "glove_numbers.tex"


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def done(exp):
    return (G / exp / "manifest.json").exists()


def e0():
    if not done("e0_groundtruth"):
        return None
    r = json.loads((G / "e0_groundtruth" / "manifest.json").read_text())["results"]
    return (f"{pct(r['ref_set_agreement'], 2)} of top-100 sets "
            f"({r['queries_with_set_mismatch']} queries differ), and {pct(r['frac_queries_with_tie_at_k'], 2)} of queries "
            f"have a tie at rank 100")


def tails():
    if not done("e1_tradeoff"):
        return None
    s = pd.read_csv(G / "e1_tradeoff" / "summary.csv")
    h = s[s["index"] == "faiss-hnsw"].groupby("budget").mean(numeric_only=True)
    i = s[s["index"] == "faiss-ivfflat"].groupby("budget").mean(numeric_only=True)
    parts = [f"$\\ef={int(b)}$: mean {h.loc[b, 'r10_mean']:.3f}, failure rate {pct(h.loc[b, 'r10_frac_lt_0.8'])}"
             for b in (64, 128, 256, 512) if b in h.index]
    # IVF-Flat at the smallest nprobe reaching HNSW's ef=128 mean recall
    tgt = h.loc[128, "r10_mean"] if 128 in h.index else None
    ivf = ""
    if tgt is not None:
        ok = i[i["r10_mean"] >= tgt]
        if len(ok):
            b = ok.index.min()
            ivf = (f" IVF-Flat first reaches that mean at $\\mathit{{nprobe}}={int(b)}$ (mean {ok.loc[b, 'r10_mean']:.3f}, "
                   f"failure rate {pct(ok.loc[b, 'r10_frac_lt_0.8'])}) with "
                   f"{ok.loc[b, 'ndis_mean'] / h.loc[128, 'ndis_mean']:.0f}$\\times$ the distance computations of HNSW at $\\ef=128$.")
    return "HNSW ($M=16$, three seeds) gives " + "; ".join(parts) + "." + ivf


def hard():
    bits = []
    if done("e2_hardness"):
        d = pd.read_csv(G / "e2_hardness" / "lid_deciles.csv")
        d = d[d["config"].str.startswith("faiss-hnsw")]
        sh = {int(c.split("=")[-1]): g.sort_values("lid_decile")["share_of_all_failures"].iloc[-1] for c, g in d.groupby("config")}
        ks = sorted(sh)
        bits.append("On GloVe-100 the top LID decile holds " + ", ".join(pct(sh[k], 0) for k in ks[:-1])
                    + f" and {pct(sh[ks[-1]], 0)} of failures at $\\ef=" + ", ".join(str(k) for k in ks[:-1]) + f"$ and ${ks[-1]}$")
        o = pd.read_csv(G / "e2_hardness" / "ood.csv")
        o = o[(o["index"] == "faiss-hnsw") & (o["budget"] == 64)]
        if len(o) > 1:
            ind = o[o.query_set == "in-distribution"].iloc[0]
            oth = o[o.query_set != "in-distribution"]
            nm = {"noisy-2xNN": "real queries plus noise", "gaussian-moment-matched": "moment-matched Gaussian",
                  "uniform-box": "uniform in the bounding box"}
            bits.append("out-of-distribution queries reach a mean recall of " + ", ".join(
                f"{r.r10_mean:.3f} ({nm.get(r.query_set, r.query_set)})" for r in oth.itertuples())
                + f" at $\\ef=64$, against {ind.r10_mean:.3f} in distribution")
    if done("e4_adaptive"):
        a = pd.read_csv(G / "e4_adaptive" / "detection_auroc.csv")
        a = a[(a.target == 0.8) & (a.dataset == "glove100")]
        f = lambda s: "/".join(f"{a[(a.signal == s) & (a.ef0 == e)].auroc.mean():.2f}" for e in (16, 32, 64))
        bits.append(f"detection AUROC at $\\ef_0=16/32/64$ is {f('lid_hat')} for $\\widehat{{\\mathrm{{LID}}}}$, "
                    f"{f('instability(ef0,2ef0)')} for instability and {f('short_walk')} for the work signal")
    if not bits:
        return None
    return "; ".join(bits) + "."


def faiss():
    bits = []
    if done("e6_novel"):
        p = pd.read_csv(G / "e6_novel" / "prefix_monotonicity.csv")
        m = p[p.check == "recall_monotone_in_ef"]["frac_queries_violating"]
        rv = p[p.check == "resume_vs_fresh"]
        if len(m):
            v0 = float(m.iloc[0])
            bits.append("On GloVe-100, whose float coordinates make exact ties rare, recall "
                        + ("never decreases along the 27-value grid with FAISS's default search" if v0 == 0 else
                           f"decreases on the 27-value grid for {pct(v0, 2)} of queries with FAISS's default search"))
        if len(rv):
            bits.append(f"resumed and fresh searches agree in results for {pct(rv.frac_identical_ids.min(), 1)} and in cost for "
                        f"{pct(rv.frac_identical_cost.min(), 1)} of checked queries")
    if done("e6c_faiss_variants"):
        v = pd.read_csv(G / "e6c_faiss_variants" / "variants.csv")
        dft = v[v.bounded_queue & v.check_relative_distance].iloc[0]
        unb = v[~v.bounded_queue].n_queries_with_decrease.max()
        lr = pd.read_csv(G / "e6c_faiss_variants" / "loop_on_violators.csv")
        viol = lr[lr.kind == "faiss_violator"]
        bits.append((f"over every integer $\\ef\\in[10,128]$ no query decreases under any of the four option combinations, "
                     f"so the bounded queue departs from the textbook loop without breaking monotonicity on this dataset"
                     if int(v.n_queries_with_decrease.max()) == 0 else
                     f"over every integer $\\ef\\in[10,128]$, {int(dft.n_queries_with_decrease)} queries decrease with the default "
                     f"options and {int(unb)} with an unbounded queue")
                    + (f"; the textbook loop is monotone on {int(viol.loop_monotone.sum())} of {len(viol)} FAISS violators" if len(viol) else ""))
    if not bits:
        return None
    return "; ".join(bits) + "."


def resume():
    if not done("e6b_dense_fixed"):
        return None
    d = pd.read_csv(G / "e6b_dense_fixed" / "dense_matched.csv")
    d = d[d.policy == "two-stage"]
    key = ["mode", "signal", "ef0", "ef1", "rate_target"]
    w = d.groupby(key).agg(win=("gain_mean_dense", lambda x: bool((x > 0.0005).all())),
                           fw=("gain_frac_lt_0.8_dense", lambda x: bool((x > 0.001).all())),
                           gf=("gain_frac_lt_0.8_dense", "mean")).reset_index()
    share = lambda mode, s, col="win": w[(w["mode"] == mode) & (w.signal == s)][col].mean()
    sigs = ["random", "lid_hat", "combined", "boundary", "oracle"]
    names = {"random": "random", "lid_hat": "$\\widehat{\\mathrm{LID}}$", "combined": "combined", "boundary": "boundary", "oracle": "oracle"}
    txt = ("On GloVe-100 the share of robust wins on mean recall is, under restart, "
           + ", ".join(f"{pct(share('restart', s), 0)} ({names[s]})" for s in sigs)
           + "; under resumption, " + ", ".join(f"{pct(share('resume', s), 0)} ({names[s]})" for s in sigs) + ".")
    best = w[(w["mode"] == "resume") & (w.signal == "combined") & w.win]
    if len(best):
        b = best.sort_values("gf").iloc[-1]
        txt += (f" The best robust combined-signal setting ($\\ef_0={int(b.ef0)}$, $\\ef_1={int(b.ef1)}$, rate {b.rate_target:g}) "
                f"lowers the failure rate by {100 * b.gf:.1f}\\pp{{}} at equal cost.")
    return txt


def conformal():
    if not done("e6_novel"):
        return None
    c = pd.read_csv(G / "e6_novel" / "conformal.csv")
    c = c[c.dataset == "glove100"]
    if c.empty:
        return None
    f = c[c.policy == "conformal-fixed"].set_index(["split", "target", "alpha"])["mean_ndis"]
    m = c[c.policy == "conformal-mondrian"].copy()
    base = f.reindex(pd.MultiIndex.from_frame(m[["split", "target", "alpha"]])).to_numpy()
    m["sr"], m["st"] = 1 - m.mean_ndis / base, 1 - m.mean_ndis_restart / base
    s = m.groupby(["target", "alpha", "score", "ef0", "bins"])[["sr", "st"]].mean().reset_index()
    med = s.groupby(["target", "alpha"])[["sr", "st"]].median()
    cov = c.groupby(["target", "alpha", "policy"]).coverage.mean()
    slack = (cov - (1 - cov.index.get_level_values("alpha"))).min()
    fx = c[c.policy == "conformal-fixed"].groupby(["target", "alpha"]).frac_unbounded.mean()
    fb = ""
    if (fx > 0.5).any():
        cells = ", ".join(f"$r^*={t:g},\\alpha={a:g}$" for (t, a), v in fx.items() if v > 0.5)
        fb = (f"HNSW with $\\ef\\le1024$ is too weak on GloVe-100 for most targets: for {cells} the single conformal "
              f"budget falls back to exact search, which keeps the guarantee at full cost. ")
    ok = [ix for ix in med.index if fx.get(ix, 1) <= 0.5]
    fbk = [ix for ix in med.index if fx.get(ix, 1) > 0.5]
    txt = fb + f"Minimum mean coverage slack is {slack:+.3f}. "
    if ok:
        m2 = med.loc[ok]
        sv = lambda v: (f"costs {1 - v:.0f}$\\times$ as much as the single budget" if v < -1 else f"saves {pct(v)}")
        rng = lambda col: sv(m2[col].min()) if np.isclose(m2[col].min(), m2[col].max()) else f"{sv(m2[col].min())} to {sv(m2[col].max())}"
        if np.allclose(m2.sr.to_numpy(), m2.st.to_numpy(), rtol=0.05):
            how = f"{rng('sr')} under both cost models"
        else:
            how = f"{rng('sr')} with resumption and {rng('st')} with restart"
        txt += (f"Where the single budget is finite, the median Mondrian setting {how}, "
                f"because the highest-risk bins must fall back to exact search. ")
    if fbk:
        m3 = med.loc[fbk]
        txt += (f"Where it falls back, binning lets low-risk bins avoid exact search, saving a median of "
                f"{pct(m3.sr.min())} to {pct(m3.sr.max())} of the exact-search cost.")
    return txt


def cert():
    if not done("e6_novel"):
        return None
    g = pd.read_csv(G / "e6_novel" / "certification_gap.csv")
    g = g[g.dataset == "glove100"]
    if g.empty:
        return None
    o = g[g.bound == "oracle"].iloc[0]
    b = g[g.bound.str.startswith("bisector")].iloc[0]
    bv = int(g.violations.fillna(0).sum())
    corr = pd.read_csv(G / "e6_novel" / "certificate_vs_contrast.csv")
    rho = corr[corr.bound.str.startswith("bisector")].spearman_rc_vs_nprobe
    return (f"On GloVe-100 the bisector certificate scans {b.mean_nprobe:.0f} cells ({pct(b.frac_cells, 0)}) where "
            f"{o.mean_nprobe:.1f} ({pct(o.frac_cells)}) suffice, with {bv} violations"
            + (f" (Spearman $\\rho$ with relative contrast ${rho.iloc[0]:.2f}$)" if len(rho) else "") + ".")


def main():
    P = "\\pend{GloVe-100: pending}"
    vals = {"gloveEzeroAgree": e0(), "gloveTailSentence": tails(), "gloveHardSentence": hard(),
            "gloveFaissSentence": faiss(), "gloveResumeSentence": resume(), "gloveConformalSentence": conformal(),
            "gloveCertSentence": cert()}
    lines = ["% generated by paper/fill_glove.py from results/glove/ - do not edit by hand"]
    for k, v in vals.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v if v else P}}}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(f"{k}: {'ok' if v else 'pending'}" for k, v in vals.items()))


if __name__ == "__main__":
    main()
