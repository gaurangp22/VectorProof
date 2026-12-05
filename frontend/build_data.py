"""Bundle results/ into frontend/data.js for the static results explorer.

    .venv/Scripts/python frontend/build_data.py

The explorer reads only this file, so it opens straight from disk (no server).
Every value is computed from experiment outputs; nothing is typed in by hand.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATASETS = {"sift1m": ("SIFT-1M", RES), "glove100": ("GloVe-100", RES / "glove")}


def _r(x, n=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def tails(root):
    p = root / "e1_tradeoff" / "summary.csv"
    if not p.exists():
        return None
    s = pd.read_csv(p)
    z = np.load(root / "e1_tradeoff" / "per_query_recall10.npz")
    out = []
    for kind, label in (("faiss-hnsw", "HNSW (M=16)"), ("faiss-ivfflat", "IVF-Flat (1024 lists)"),
                        ("usearch-hnsw", "usearch HNSW (M=16)")):
        sel = s[s["index"] == kind]
        if kind == "faiss-hnsw":
            sel = sel[sel["params"].map(lambda p: ast.literal_eval(p).get("M") == 16)]
        if sel.empty:
            continue
        rows = []
        for b, g in sel.groupby("budget"):
            key = next((k for k in z.files if k.startswith(kind) and k.endswith(f"|{int(b)}")
                        and ("|s0|" in k or "|s" not in k) and ("'M': 16" in k or "hnsw" not in kind)), None)
            hist = None
            if key is not None:
                v = np.round(z[key] * 10).astype(int)
                hist = np.bincount(v, minlength=11)[:11].tolist()
            rows.append({"budget": int(b), "mean": _r(g.r10_mean.mean()), "p5": _r(g.r10_p5.mean(), 2),
                         "p1": _r(g.r10_p1.mean(), 2), "fail": _r(g["r10_frac_lt_0.8"].mean(), 5),
                         "fail5": _r(g["r10_frac_lt_0.5"].mean(), 5), "ndis": _r(g.ndis_mean.mean(), 1),
                         "lat50": _r(g.lat_ms_p50.mean(), 3), "lat99": _r(g.lat_ms_p99.mean(), 3),
                         "seeds": int(len(g)), "hist": hist})
        out.append({"index": label, "budget_name": "ef" if "hnsw" in kind else "nprobe", "rows": rows})
    return out


def lid(root):
    p = root / "e2_hardness" / "lid_deciles.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[d["config"].str.startswith("faiss-hnsw")]
    return {int(c.split("=")[-1]): g.sort_values("lid_decile")[["share_of_all_failures", "recall_mean"]].round(4).values.tolist()
            for c, g in d.groupby("config")}


def auroc(root):
    p = root / "e4_adaptive" / "detection_auroc.csv"
    if not p.exists():
        return None
    a = pd.read_csv(p)
    a = a[a["target"] == 0.8]
    return [{"dataset": r.dataset, "ef0": int(r.ef0), "signal": r.signal, "auroc": _r(r.auroc, 3)} for r in a.itertuples()]


def policies(root):
    p = root / "e6b_dense_fixed" / "dense_matched.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[d["policy"] == "two-stage"]
    g = d.groupby(["mode", "signal", "ef0", "ef1", "rate_target"]).agg(
        ndis=("mean_ndis", "mean"), recall=("mean_recall", "mean"), fail=("frac_lt_0.8", "mean"),
        gm=("gain_mean_dense", "mean"), gf=("gain_frac_lt_0.8_dense", "mean"),
        wins=("gain_mean_dense", lambda x: int((x > 0.0005).sum())), n=("gain_mean_dense", "size")).reset_index()
    curve = pd.read_csv(root / "e6b_dense_fixed" / "dense_fixed_curve.csv")
    return {"rows": [[r.mode, r.signal, int(r.ef0), int(r.ef1), r.rate_target, _r(r.ndis, 1), _r(r.recall), _r(r.fail),
                      _r(r.gm, 5), _r(r.gf, 5), r.wins, r.n] for r in g.itertuples()],
            "fixed": curve[["ef", "mean_ndis", "mean_recall", "frac_lt_0.8"]].round(5).values.tolist()}


def conformal(root, ds):
    p = root / "e6_novel" / "conformal.csv"
    if not p.exists():
        return None
    c = pd.read_csv(p)
    c = c[c["dataset"] == ds]
    f = c[c.policy == "conformal-fixed"]
    base = f.set_index(["split", "target", "alpha"])
    m = c[c.policy == "conformal-mondrian"].copy()
    idx = pd.MultiIndex.from_frame(m[["split", "target", "alpha"]])
    b = base["mean_ndis"].reindex(idx).to_numpy()
    m["sr"] = 1 - m["mean_ndis"].to_numpy() / b
    m["st"] = 1 - m["mean_ndis_restart"].to_numpy() / b
    s = m.groupby(["target", "alpha", "score", "ef0", "bins"]).agg(sr=("sr", "mean"), st=("st", "mean"),
                                                                 cov=("coverage", "mean")).reset_index()
    fx = f.groupby(["target", "alpha"]).agg(cov=("coverage", "mean"), ndis=("mean_ndis", "mean"),
                                           ef=("mean_final_ef", "median")).reset_index()
    return {"settings": [[r.target, r.alpha, r.score, int(r.ef0), int(r.bins), _r(r.sr), _r(r.st), _r(r.cov)] for r in s.itertuples()],
            "single": [[r.target, r.alpha, _r(r.cov), _r(r.ndis, 1), _r(r.ef, 0)] for r in fx.itertuples()]}


def monotone(root):
    out = {}
    p = root / "e6c_faiss_variants" / "variants.csv"
    if p.exists():
        out["variants"] = pd.read_csv(p).round(5).to_dict("records")
    p = root / "e6_novel" / "prefix_monotonicity.csv"
    if p.exists():
        d = pd.read_csv(p)
        out["prefix"] = json.loads(d.to_json(orient="records"))
    return out or None


def certificate(root):
    p = root / "e6_novel" / "certification_gap.csv"
    if not p.exists():
        return None
    g = pd.read_csv(p)
    if "d" not in g:  # real-data-only runs (GloVe) have no synthetic dimension sweep
        g["d"] = None
    out = {"gap": json.loads(g[["dataset", "bound", "frac_cells", "mean_nprobe", "violations", "d"]].to_json(orient="records"))}
    p = root / "e6_novel" / "exact_cell_limit.csv"
    if p.exists() and p.stat().st_size > 8:
        lim = pd.read_csv(p)
        if not lim.empty and "d" in lim:
            lim = lim.groupby("d").mean(numeric_only=True).reset_index()
            out["exact"] = json.loads(lim.drop(columns=["query"], errors="ignore").round(4).to_json(orient="records"))
    return out


def churn():
    p = RES / "e5_dynamic" / "churn.csv"
    ch = pd.read_csv(p)
    g = ch.groupby(["backend", "variant", "budget", "replaced_frac"]).agg(
        recall=("r10_mean", "mean"), fail=("r10_frac_lt_0.8", "mean"), reach=("self_reach", "mean")).reset_index()
    return [[r.backend, r.variant, int(r.budget), _r(r.replaced_frac, 3), _r(r.recall), _r(r.fail), _r(r.reach)] for r in g.itertuples()]


def main():
    data = {"datasets": {}, "churn": churn()}
    for ds, (label, root) in DATASETS.items():
        if not root.exists():
            continue
        entry = {"label": label, "tails": tails(root), "lid": lid(root), "auroc": auroc(root),
                 "policies": policies(root), "conformal": conformal(root, ds), "monotone": monotone(root),
                 "certificate": certificate(root)}
        if any(v for k, v in entry.items() if k != "label"):
            data["datasets"][ds] = entry
    js = "// generated by frontend/build_data.py from results/ - do not edit\nwindow.VP_DATA = " + json.dumps(
        data, separators=(",", ":"), allow_nan=False, default=lambda o: None) + ";\n"
    (ROOT / "frontend" / "data.js").write_text(js, encoding="utf-8")
    print(f"wrote frontend/data.js ({len(js) / 1024:.0f} KiB); datasets: {list(data['datasets'])}")


if __name__ == "__main__":
    main()
