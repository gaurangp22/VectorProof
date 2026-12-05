"""Budget-adaptive search policies for graph indexes, evaluated on search traces.

Trace-based evaluation
----------------------
FAISS HNSW search is deterministic for a fixed index, query and ef. We therefore
search every query once at every ef of a grid (``build_trace``), recording its
top-k ids, recall, distance computations, latency and observable signals.
A multi-stage policy that "searches at ef0, then re-searches at ef1 if the risk
is high" produces exactly the stage results already in the trace, with cost
equal to the *sum* of its stages' costs (a restart, so stage-0 work is not
reused - this is charged honestly). Evaluating policies on traces is exact and
lets us sweep thousands of policy settings without re-running searches; the
determinism assumption is checked by tests/test_adaptive.py and by an online
re-execution in the experiment script.

Leakage control: thresholds and the logistic model are fitted on a calibration
split of the queries and evaluated on a disjoint test split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vectorproof.adaptive.signals import LogisticRisk, instability, single_search_signals
from vectorproof.metrics.recall import recall_per_query


@dataclass
class Stage:
    ids: np.ndarray  # (nq, k)
    recall: np.ndarray  # (nq,)
    ndis: np.ndarray  # (nq,)
    seconds: np.ndarray  # (nq,)
    signals: dict  # name -> (nq,)


def build_trace(index, queries, true_ids, k, ef_grid, metric="l2", candidates=True) -> dict[int, Stage]:
    """Per-query search at every ef in ``ef_grid`` (one query at a time)."""
    trace = {}
    for ef in ef_grid:
        kk = max(k, ef) if candidates else k
        res = index.search(queries, kk, per_query=True, ef_search=ef)
        ids = res.ids[:, :k]
        sig = single_search_signals(res.distances, k, metric)
        # graph-walk length is observable too; short walks = greedy search
        # converged early, possibly in a local minimum (larger = harder)
        sig["short_walk"] = -np.log(np.maximum(res.ndis, 1.0))
        trace[int(ef)] = Stage(ids, recall_per_query(ids, true_ids, k), res.ndis, res.seconds, sig)
    return trace


def subset(trace: dict[int, Stage], idx: np.ndarray) -> dict[int, Stage]:
    return {
        ef: Stage(s.ids[idx], s.recall[idx], s.ndis[idx], s.seconds[idx], {n: v[idx] for n, v in s.signals.items()})
        for ef, s in trace.items()
    }


@dataclass
class PolicyOutcome:
    recall: np.ndarray
    ndis: np.ndarray
    seconds: np.ndarray
    escalated: np.ndarray

    def summary(self) -> dict:
        r = self.recall
        return {
            "mean_recall": float(r.mean()),
            "p5_recall": float(np.quantile(r, 0.05, method="lower")),
            "p1_recall": float(np.quantile(r, 0.01, method="lower")),
            "frac_lt_0.8": float(np.mean(r < 0.8)),
            "frac_lt_0.5": float(np.mean(r < 0.5)),
            "mean_ndis": float(self.ndis.mean()),
            "p99_ndis": float(np.percentile(self.ndis, 99)),
            "mean_ms": float(self.seconds.mean() * 1e3),
            "p99_ms": float(np.percentile(self.seconds, 99) * 1e3),
            "escalation_rate": float(self.escalated.mean()),
        }


def fixed(trace, ef) -> PolicyOutcome:
    s = trace[ef]
    return PolicyOutcome(s.recall, s.ndis, s.seconds, np.zeros(len(s.recall), bool))


def two_stage(trace, ef0, ef1, escalate: np.ndarray, resume: bool = False) -> PolicyOutcome:
    """``resume=False``: escalated queries restart at ef1 (cost c0 + c1).
    ``resume=True``: escalated queries continue the ef0 search up to ef1. By
    prefix-monotonicity (docs/MATH.md section 10, verified in E6) the result and the
    total cost then equal those of a fresh ef1 search, so cost = c1."""
    s0, s1 = trace[ef0], trace[ef1]
    e = np.asarray(escalate, bool)
    if resume:
        nd, sec = np.where(e, s1.ndis, s0.ndis), np.where(e, s1.seconds, s0.seconds)
    else:
        nd, sec = s0.ndis + e * s1.ndis, s0.seconds + e * s1.seconds
    return PolicyOutcome(np.where(e, s1.recall, s0.recall), nd, sec, e)


def stability_doubling(trace, ef0, ef_max, k, tau: float = 1.0, resume: bool = False) -> PolicyOutcome:
    """Search at ef0, 2ef0, 4ef0, ...; stop once two consecutive top-k lists
    overlap by >= tau (fraction), or at ef_max. Cost = sum of all searches
    (restart) or the cost of the last ef reached (``resume=True``)."""
    nq = len(trace[ef0].recall)
    efs = [ef0]
    while efs[-1] * 2 <= ef_max:
        efs.append(efs[-1] * 2)
    missing = [e for e in efs if e not in trace]
    if missing:
        raise KeyError(f"trace lacks ef values {missing}")
    rec = trace[ef0].recall.copy()
    nd = trace[ef0].ndis.copy()
    sec = trace[ef0].seconds.copy()
    active = np.ones(nq, bool)
    esc = np.zeros(nq, bool)
    for a, b in zip(efs[:-1], efs[1:]):
        if not active.any():
            break
        sa, sb = trace[a], trace[b]
        if resume:
            nd[active] = sb.ndis[active]
            sec[active] = sb.seconds[active]
        else:
            nd[active] += sb.ndis[active]
            sec[active] += sb.seconds[active]
        rec[active] = sb.recall[active]
        esc |= active
        stable = (1.0 - instability(sa.ids, sb.ids, k)) >= tau - 1e-12
        active &= ~stable
    return PolicyOutcome(rec, nd, sec, esc)


def threshold_for_rate(score_cal: np.ndarray, rate: float) -> float:
    """Threshold so that a fraction ``rate`` of calibration queries exceeds it."""
    if rate <= 0:
        return np.inf
    if rate >= 1:
        return -np.inf
    return float(np.quantile(score_cal, 1.0 - rate))


def risk_scores(stage: Stage, which: str, model: LogisticRisk | None = None, names=None) -> np.ndarray:
    if which == "combined":
        X = np.c_[tuple(stage.signals[n] for n in names)]
        return model.score(X)
    return stage.signals[which]


def fit_combined(cal_stage: Stage, cal_target_bad: np.ndarray, names) -> LogisticRisk:
    X = np.c_[tuple(cal_stage.signals[n] for n in names)]
    return LogisticRisk().fit(X, cal_target_bad.astype(float))


def matched_fixed(fixed_curve: list[tuple[float, dict]], cost: float, key: str) -> dict:
    """Compare against fixed-budget search at the same mean cost.

    ``fixed_curve`` = [(mean_ndis, summary), ...] for increasing ef. Returns the
    linearly interpolated metric (in log-cost) and the conservative value of the
    cheapest fixed configuration whose cost is >= ``cost``.
    """
    curve = sorted(fixed_curve, key=lambda t: t[0])
    c = np.array([t[0] for t in curve])
    m = np.array([t[1][key] for t in curve])
    interp = float(np.interp(np.log(cost), np.log(c), m))
    ge = np.where(c >= cost)[0]
    cons = float(m[ge[0]]) if ge.size else float("nan")
    return {"interp": interp, "conservative": cons}
