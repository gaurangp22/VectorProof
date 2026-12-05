# What mean recall hides: per-query reliability, lossless resumption, and the limits of certification in approximate nearest-neighbour search

*VectorProof technical report, December 2026. This is a research artifact. **It has not been peer-reviewed.** Every number below is computed by code in this repository from files in `results/`; figures are in `figures/`.*

---

## Abstract

Approximate nearest-neighbour (ANN) indexes are normally summarised by mean recall. We treat recall as a **distribution over queries** and study HNSW, IVF-Flat and IVF-PQ on SIFT-1M and controlled synthetic data, using an independent exact search engine as ground truth (validated against the ANN-Benchmarks reference: 112 of 10,000 top-100 sets differ, all only by exactly tied points). Five findings follow.
(1) **Mean recall hides failures.** HNSW (M=16) at mean recall@10 = 0.967 still returns fewer than 8 of 10 true neighbours for 2.4% of queries, and some queries get 0. At ef=64, 65% of the remaining failures sit in the 10% of queries with the highest local intrinsic dimensionality (LID).
(2) **Restart-based adaptive search loses.** Escalating suspicious queries by re-searching at a larger ef loses to plain fixed-ef search at equal cost: −0.062 mean recall, with 95% CI [−0.066, −0.058], and 12.3 percentage points more failing queries. We prove this is structural for random escalation.
(3) **HNSW search can be resumed losslessly.** We prove a *prefix-monotonicity* property of HNSW layer-0 search: resuming an ef₀ search up to ef₁ yields exactly the results and exactly the cost of a fresh ef₁ search, and per-query recall is monotone in ef (up to distance ties). We verify it on SIFT-1M on top of FAISS's own graph, and show that FAISS's default *bounded* candidate queue is what breaks it for 0.16% of queries. With resumption, informative signals robustly beat fixed search, winning in every test split, in up to 21% of policy settings; the best cuts the failure rate from 11.5% to 9.0% at equal cost. The random-escalation control never wins. Mondrian-conformal budgets with a tail-probability guarantee P(recall ≥ r\*) ≥ 1−α cost 4% less than one conformal ef on average (best setting 10% less). Under restart, every one of the 216 conformal settings costs 13–40% *more*.
(4) **Certificates hit a hard limit.** A provable exactness certificate for IVF-Flat (Voronoi bisector bound, 0 violations in all runs) must scan 64% of SIFT's cells, while 1.8% would suffice. A stronger Lagrangian-dual bound, data-aware boxes, and even the *exact* distance to each Voronoi cell do not close this gap. At d=32 the cells' regions come within 0.42·r₁₀ of the query, but their nearest *points* are 1.14·r₁₀ away. What limits the certificate is the local relative contrast of the data.
(5) **Updates and distribution shift.** Native deletes and inserts in usearch HNSW lower recall@10 at ef=16 from 0.83 to 0.72 after 200% churn, raise the share of failing queries from 29% to 50%, and leave about 4% of points unable to find themselves. A rebuild, or IVF's exact deletion, shows no such loss.

---

## 1. Introduction

Vector search underpins retrieval-augmented generation, deduplication and recommendation. In these applications **individual queries** matter. A retrieval system that silently returns the wrong documents for 2% of questions has a 2% failure rate, whatever its mean recall. Yet the standard benchmark headline, mean recall at a given throughput (Aumüller et al., 2020), averages over a heavy-tailed distribution.

This project asks four questions:

1. How do HNSW and IVF trade accuracy for work **on average and in the tail**?
2. Does high aggregate recall hide severe per-query failures, and **which** queries fail?
3. How do dimensionality, clustering, data size, distribution shift and **updates** change reliability?
4. Can **query-adaptive** search beat fixed-budget search **at equal cost**? What does it take to *guarantee* a recall level?

**Contributions.** Items (a)–(c) are measurement and engineering. Items (d)–(f) are, to our knowledge, new; see §3 for what we could and could not verify.

- (a) A tail-first evaluation harness. It reports per-query recall, p1/p5, failure rates, distribution-free quantile intervals, paired bootstrap tests, and construction-seed variance kept separate from query sampling.
- (b) A measurement of which queries fail (LID, relative contrast, out-of-distribution queries) and of how well *ground-truth-free* signals detect them.
- (c) A capability-explicit update simulator that never rebuilds silently. It measures recall and self-reachability under churn.
- (d) A **budget-matched** evaluation of adaptive search, with a random-escalation control, an oracle, and an analytic break-even argument. It shows that restart-based escalation is structurally disadvantaged.
- (e) **Prefix-monotonicity of HNSW search.** A short proof that resumption is lossless and that recall is monotone in ef, verified on SIFT-1M. Building on it, adaptive and **Mondrian-conformal** budgets that become worthwhile only with resumption.
- (f) An **anatomy of the certification gap** for IVF. Progressively stronger bounds, up to exact cell geometry, show that the gap comes from the data (local relative contrast) rather than from the bounds.

---

## 2. Background

Details and proofs are in [docs/MATH.md](docs/MATH.md).

**Exact k-NN** costs Θ(n·d) per query. We use a float32 GEMM expansion and re-rank the best k+32 candidates in float64, with ties broken by (distance, id) (MATH §1). **HNSW** (Malkov & Yashunin, 2020) runs greedy descent through a layer hierarchy, then a best-first search on layer 0 with a candidate list of size ef (MATH §2). **IVF** (Sivic & Zisserman, 2003; Jégou et al., 2011) partitions space into the Voronoi cells of k-means centroids and scans the `nprobe` nearest cells (MATH §3). **PQ** compresses vectors into m sub-quantiser codes; its distances are approximate, so recall plateaus below 1 (MATH §4).

**Metrics.** Recall@k(q) = |A_k(q) ∩ N_k(q)|/k. We also report tie-aware recall, which counts any returned point no farther than the true k-th neighbour (MATH §6). The **failure rate** is P(recall@10 < 0.8). The **cost** of a search is its number of distance computations, read from FAISS's own counters (`hnsw_stats`, `indexIVF_stats`). These counts are deterministic, so they can be compared across policies regardless of timing noise.

**Hardness.** LID is estimated by maximum likelihood (Levina & Bickel, 2004; Amsaleg et al., 2015). Relative contrast is RC = E‖q−x‖ / r₁ (He et al., 2012). Expansion is r₂ₖ/rₖ.

---

## 3. Related work

A full annotated list is in [docs/RELATED_WORK.md](docs/RELATED_WORK.md). In brief:

- **Benchmarks.** ANN-Benchmarks (Aumüller et al., 2020) and Big-ANN (Simhadri et al., 2022; 2024) report mean recall. Aumüller & Ceccarello (2019; 2021) show that LID, relative contrast and expansion predict per-query difficulty. We use those measures as *ground-truth references* and ask whether difficulty can be detected *without* ground truth.
- **Worst-case behaviour.** Indyk & Xu (2023) construct inputs on which HNSW-style graphs need linear time. For this reason we never call an HNSW signal a guarantee.
- **Adaptive early termination.** Li et al. (2020) learn per-query stopping points; Teofili & Lin (2025) stop on saturation; DARTH (Chatzakis et al., 2026) and Ada-ef (Zhang & Miller, 2026) target declared recall or a per-query ef. All of these optimise *mean* recall per unit of work. We evaluate against the tail, under a random-escalation control and an oracle.
- **Recall guarantees.** PQR-Search (Loh & Lee, 2026) gives a per-query guarantee for an IVF operator via a random rotation inside the index. Certify-then-Rectify (Li et al., 2026) gives a population guarantee for HNSW and reuses distances already computed when recovering. Ours is weaker than PQR-Search: marginal over the query distribution, and assuming exchangeability. In return it needs no change to the index. We did not find an explicit statement of prefix-monotonicity in these works, but we cannot rule out that it appears elsewhere.
- **Updates.** FreshDiskANN (Singh et al., 2021) handles streaming updates; Xiao et al. (2024) name the *unreachable points* phenomenon after HNSW update cycles.

---

## 4. Mathematical results used in the experiments

Full statements are in MATH.md §5, §9–§12.

**Break-even argument (§9).** A two-stage policy searches all queries at ef₀ and re-searches a fraction f at ef₁. With restart, its cost is c₀ + f·c₁. *Random* escalation traces the chord from (c₀, R₀) to (c₀+c₁, R₁). If the fixed-ef curve R(c) is concave, as it is in every curve we measured, that chord lies on or below the curve. So random escalation cannot beat fixed search on mean recall, and a signal must overcome both the concavity gap and the wasted c₀.

**Proposition (prefix-monotonicity, §10).** Run layer-0 best-first HNSW search from the same entry point with ef₀ < ef₁. If all distances are distinct, the ef₁ run's sequence of expansions *begins with* the ef₀ run's entire sequence. *Corollary 1:* resuming an ef₀ search up to ef₁ gives identical results and identical total cost to a fresh ef₁ search. Escalation therefore costs c(ef₁), not c(ef₀)+c(ef₁). *Corollary 2:* per-query recall@k is non-decreasing in ef.

**Conformal budgets (§11).** Let ef\*(q) be the smallest grid ef with recall ≥ r\*. By Corollary 2 this is well defined. The split-conformal quantile of ef\* over calibration queries guarantees P(recall ≥ r\*) ≥ 1−α for exchangeable queries. In the *Mondrian* version, queries are binned by a score from stage-0 signals and calibrated per bin. A bin with too few samples is answered by exact search, which keeps the guarantee.

**IVF certificate (§5).** If x lies in cell j, then for any other centroid a, ‖q−x‖ ≥ (‖q−c_j‖² − ‖q−c_a‖²) / (2‖c_j−c_a‖). If the current k-th distance r_k is no larger than this lower bound for every unscanned cell, the top-k is exact. We also test a Lagrangian-dual bound over 16 half-spaces, which is valid at every iterate by weak duality; per-list PCA bounding boxes; and the exact point-to-cell distance (§12).

---

## 5. Methodology

- **Ground truth.** `vectorproof.exact` imports no ANN library. It is validated against float64 brute force (tests), the ANN-Benchmarks reference neighbours, and FAISS `IndexFlatL2` (E0).
- **Uncertainty.** We use the percentile bootstrap over queries, and the *paired* bootstrap for differences on the same queries. Quantile intervals use distribution-free order statistics. These need n ≥ 59 queries before *any* 95% lower bound on p5 exists (MATH §7). Construction variance (HNSW insertion order, k-means seed) is reported as an across-seed s.d. and never pooled with query sampling.
- **Budget matching.** Policies are compared with fixed-ef search at the **same mean number of distance computations**. Thresholds and the logistic risk model are fit on a calibration half of the queries and evaluated on the other half, over 5 random splits (20 for conformal). Every comparison includes **random escalation** at the same rate and an **oracle** that escalates by true gain.
- **Trace evaluation.** Policies are evaluated from per-query traces of FAISS searches. This relies on FAISS being deterministic and on the top-k of a `k_out = ef` search equalling a k-search at the same ef. E4 re-executes the headline policy online, and the recall and cost vectors are **identical** to the trace evaluation on both datasets. The second property holds up to exact distance ties at rank k. On SIFT, a k=10 search and the top 10 of a k=ef search return different sets for 14, 5 and 7 of 10,000 queries at ef = 16, 64 and 128; every one has a tie at the 10th distance, and recall differs for at most 7 (E6b). All fixed baselines use the same semantics as the trace, so comparisons are unaffected.
- **Latency.** Single-thread, one query at a time, on 2,000 queries. QPS is batched with 12 threads.

---

## 6. Experimental setup

| | |
|---|---|
| Hardware | Intel Core i5-12450H (8 cores / 12 threads), 15.7 GiB RAM, Windows 11, no GPU |
| Software | Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1, FAISS-cpu 1.16.0, usearch 2.26.6 |
| Public data | SIFT-1M from ANN-Benchmarks: n = 1,000,000, d = 128, 10,000 queries |
| Synthetic | uniform, Gaussian, clustered (in / between / uniform / far query modes), sparse (p = 0.01, cosine), drifting Gaussian mixture |
| Indexes | FAISS HNSW (M = 8/16/32, efC = 200), usearch HNSW (M = 16), IVF-Flat (nlist = 1024), IVF-PQ (m = 16/32/64, 8 bits; ±exact re-rank ×10), FAISS Flat |
| Experiments | E0 ground truth · E1 trade-off · E2 hardness/OOD · E3 dimension/size · E4 adaptive & certified IVF · E5 updates · E6 resumption, conformal, certification anatomy · E6b exact budget matching · E6c which FAISS option breaks monotonicity |

Configs are in `configs/`; each result directory contains a `manifest.json` with the config, library versions and hardware. A full run takes about 6 hours (`run_full.sh`).

**Timing caveat.** From 00:11 on 2026-12-05, an unrelated job on the same machine ran alongside E1. That affects E1 latency for IVF-Flat seed 2, all IVF-PQ configurations and FAISS Flat. Recall and distance counts are deterministic and unaffected. We compare speed across index families in distance computations; wall-clock numbers below are from the uncontended runs (HNSW, usearch, IVF-Flat seeds 0–1).

---

## 7. Results

### 7.1 Ground truth (E0)

On SIFT-1M, our engine's top-100 sets agree with the ANN-Benchmarks reference on 99.989% of neighbours. The 112 queries whose sets differ are **all** explained by exactly tied distances (maximum relative distance error 0). In addition, 2.18% of queries have a tie between the 100th and 101st neighbour, so id-based recall@100 is ill-defined for them; tie-aware recall handles these. Agreement with FAISS Flat is 100%. Batched exact search takes 27 ms/query (FAISS Flat: 33 ms). Empirically, time grows like n^0.92 and nq^0.87 but only d^0.36. At these sizes, selection and memory traffic over the nq×n distance matrix dominate, and the O(n·d) GEMM term takes over only above d ≈ 256 (fig. 11).

### 7.2 Mean recall hides failures (E1, fig. 1–3, 10)

**Table 1.** SIFT-1M, 10k queries, recall@10. HNSW M=16 values are means over 3 insertion orders; the across-seed s.d. of mean recall is ≤ 0.002 everywhere. "fail" = P(recall < 0.8).

| index | budget | mean | p5 | p1 | min | fail | P(<0.5) | dist. comps | p50 / p99 ms |
|---|---|---|---|---|---|---|---|---|---|
| HNSW M16 | ef=10 | 0.716 | 0.3 | 0.1 | 0.0 | 48.4% | 14.7% | 402 | 0.12 / 0.34 |
| | ef=32 | 0.910 | 0.6 | 0.47 | 0.0 | 11.5% | 0.96% | 795 | 0.23 / 0.67 |
| | ef=64 | 0.967 | 0.8 | 0.7 | 0.0 | 2.39% | 0.08% | 1,320 | 0.35 / 0.90 |
| | ef=128 | 0.991 | 0.9 | 0.8 | 0.0 | 0.28% | 0.01% | 2,290 | 0.65 / 3.38 |
| | ef=256 | 0.998 | 1.0 | 0.9 | 0.7 | 0.02% | 0 | 4,014 | 1.34 / 2.81 |
| IVF-Flat 1024 | nprobe=16 | 0.929 | 0.7 | 0.5 | 0.1 | 8.9% | 0.56% | 18,375 | — |
| | nprobe=32 | 0.978 | 0.9 | 0.7 | 0.3 | 1.38% | 0.03% | 35,144 | — |
| | nprobe=64 | 0.996 | 1.0 | 0.9 | 0.6 | 0.06% | 0 | 67,798 | — |
| IVF-PQ m=16 | nprobe=256 | 0.569 | 0.3 | 0.2 | 0.0 | 88.4% | 21.7% | 255,278 | — |
| IVF-PQ m=64 | nprobe=256 | 0.878 | 0.7 | 0.7 | 0.4 | 6.8% | 0.01% | 255,278 | — |
| IVF-PQ m=16 + re-rank×10 | nprobe=64 | 0.976 | 0.9 | 0.8 | 0.4 | 0.91% | 0.01% | 68,241 | — |

Observations:

- **Tails.** At ef=64, HNSW's mean recall is 0.967, yet 2.4% of queries (about 240 of 10,000) return fewer than 8 true neighbours, and at least one returns none. Even at ef=128 (mean 0.991), 28 queries have recall below 0.8.
- **Mean and p5 move differently.** The mean rises smoothly with ef, while p5 moves in steps of 0.1 because recall@10 is discrete. Fig. 3 shows that failure rates resolve the tail far better than quantiles.
- **Work.** HNSW reaches 0.97 recall with **27× fewer** distance computations than IVF-Flat (1,320 vs 35,144). IVF-Flat's *tail* at matched *mean* is slightly better: p5 = 0.9 at mean 0.978, against HNSW's p5 = 0.8 at 0.967.
- **PQ.** PQ alone plateaus at 0.57–0.88 mean recall depending on m, because its distances are approximate. Exact re-ranking of 10·k candidates recovers 0.98, at the cost of storing raw vectors (512 MiB vs 23.5 MiB).
- **Memory and build time.** HNSW M=16 uses 633 MiB and builds in 326 s on 12 threads. IVF-Flat uses 496 MiB and builds in 22 s. usearch HNSW reaches the same recall as FAISS HNSW (0.964 vs 0.967 at ef=64) but took 465 s to build.
- **Ties at k=10** are negligible: tie-aware recall exceeds id recall by at most 0.0008.

### 7.3 Which queries fail (E2, E3, fig. 4–5)

**Hardness correlates with recall.** On SIFT, per-query recall correlates with LID (Spearman ρ = −0.66 at ef=16, −0.49 at ef=64), with relative contrast (ρ = +0.53 / +0.38) and with expansion (ρ = +0.51 / +0.35). All p < 10⁻²⁸⁰.

**Failures concentrate as the budget grows.** The highest LID decile holds 26% of failures at ef=16 but **65%** at ef=64. Increasing ef fixes the easy queries first; what remains is concentrated in the hardest ones.

**Out-of-distribution queries.** At ef=64, mean recall and failure rate change as follows:

| query set | mean recall | failure rate |
|---|---|---|
| SIFT test queries | 0.963 | 2.7% |
| moment-matched Gaussian | 0.766 | 39.4% |
| real queries + noise at 2× the NN distance | 0.887 | 15.8% |

On clustered d=32 data, HNSW collapses for queries far from all clusters: mean recall 0.41 at ef=64, against 0.99 for in-cluster queries. IVF-Flat stays at 0.976 at nprobe=16, but spends 7× more distance computations.

**Contrast predicts difficulty better than dimension (E3, fig. 5).** With n = 100k:

| dataset | LID | RC | HNSW recall at ef=64 |
|---|---|---|---|
| clustered, d = 512 | 83 | 4.46 | 0.927 |
| Gaussian, d = 64 | 38 | 1.47 | 0.568 |
| uniform, d = 512 | — | 1.12 | 0.196 |

LID alone mis-ranks these datasets: clustered d=512 has the highest LID but by far the best recall. Relative contrast ranks them correctly.

**Size.** Growing SIFT from 10k to 1M points lowers HNSW recall at ef=16 from 0.941 to 0.793, while its cost grows only 1.8× (724 → 1,313 distance computations at ef=64). Per-query LID rises from 17.6 to 22.8 over the same range.

### 7.4 Detecting failures without ground truth (E4, fig. 7)

**Table 2.** AUROC for detecting recall@10 < 0.8 on SIFT at stage-0 ef₀ (test splits).

| signal (cost) | ef₀=16 | ef₀=32 | ef₀=64 |
|---|---|---|---|
| `lid_hat`, from the returned distances (free) | 0.79 | 0.86 | 0.93 |
| `boundary`, r_k / r_ef (free) | 0.75 | 0.85 | 0.93 |
| `contrast`, r₁ / r_k (free) | 0.70 | 0.70 | 0.72 |
| `short_walk`, −log(distance comps.) (free) | 0.31 | 0.25 | 0.18 |
| instability(ef₀, 2ef₀) (a second search) | **0.90** | **0.93** | **0.96** |
| *reference:* ground-truth LID | 0.84 | 0.87 | 0.91 |

- The free LID estimate from the query's own returned distances is about as informative as ground-truth LID (0.93 vs 0.91 at ef₀=64).
- The direction of `short_walk` **depends on the dataset**. On SIFT, failing queries do *more* work (AUROC well below 0.5). On Gaussian d=64 they do less (0.73 at ef₀=16), consistent with early termination in a local minimum. The logistic combination learns the direction from calibration data.
- The best signal, instability, needs a second search at 2ef₀. With resumption (§7.6) that second search costs only the difference.

### 7.5 Restart-based adaptive search loses (E4, fig. 6)

The headline policy searches at ef₀ = 16, escalates the 10% of queries with the highest combined risk to ef₁ = 128 *by restarting*, and is compared with fixed ef = 32 at equal cost:

| | adaptive (restart) | fixed ef=32 | difference, paired 95% CI |
|---|---|---|---|
| mean distance comps. | 765 | 773 | |
| mean recall@10 | 0.848 | 0.910 | **−0.062** [−0.066, −0.058] |
| P(recall < 0.8) | | | **+12.3 pp** [+11.1, +13.5] (worse) |

On Gaussian d=64 the policy also loses on mean recall (−0.046 [−0.051, −0.040]) but slightly reduces the failure rate (−1.1 pp). Across the full sweep (7 ef₀ × 4 multipliers × 7 rates × 5 splits, plus stability doubling), **no signal-driven setting beats fixed search on mean recall on either dataset**. Even the oracle wins in only 15% of settings. This follows the break-even argument: the wasted stage-0 work is structural.

### 7.6 Lossless resumption changes the picture (E6, fig. 12)

**Verification of the proposition.** Our re-implementation of layer-0 search runs on FAISS's own graph.

- **Same ids as FAISS at equal ef:** 100% of SIFT queries at ef=128. At ef=16, 99.6% are identical; the remaining 0.4% are distance ties, which change recall by 0.0002 (0.7766 vs 0.7764). Gaussian: 100%.
- **Resumed vs fresh search:**

  | resume (ef₀ → ef₁) | identical results | identical cost | restart overhead avoided |
  |---|---|---|---|
  | 16 → 128 | 100% | 100% | 22.7% |
  | 32 → 256 | 100% | 100% | 20.0% |
  | 10 → 512 | 100% | 100% | 5.8% |
  | Gaussian 16 → 256 | 100% | 100% | 11.1% |

- **Monotone recall:** along the 27-value ef grid, recall never decreases on Gaussian data. On SIFT it decreases for 6 of 10,000 queries (0.06%) when searching with FAISS. None of these involve a tie at rank k, and tie-aware recall decreases too, so ties at the result boundary are not the cause. E6c explains the drops (every integer ef in [10, 128], all 10,000 queries):

  | FAISS search option | queries with a recall decrease | mean R@10 at ef=10 / 128 |
  |---|---|---|
  | default (`bounded_queue=True`, `check_relative_distance=True`) | 16 (0.16%) | 0.7158 / 0.9909 |
  | `bounded_queue=True`, no relative-distance check | 24 (0.24%) | 0.6374 / 0.9908 |
  | `bounded_queue=False` (either setting of the check) | **1** (0.01%) | 0.7160 / 0.9910 |

  FAISS by default caps its candidate queue at ef, and that cap is what breaks prefix-monotonicity. Removing it leaves one violating query, at equal cost and equal or higher recall. The textbook loop is monotone on 15 of the 16 FAISS violators and on all 100 control queries. Its single exception (query 5607, ef 18 → 19) diverges at the 17th expansion between two candidates with **exactly equal** distances: the case the proposition excludes, which SIFT's integer coordinates make possible.

**Adaptive policies with resumption (E6, re-matched exactly in E6b).** E6b rebuilds the index, measures the fixed-ef baseline at **every integer ef** from 10 to 160 on the same test splits, and matches each policy to it at equal mean cost, so the baseline is exact to within one ef step. A setting counts as a *robust win* only if it gains more than +0.0005 mean recall in **all 5** splits. Share of settings that are robust wins:

| signal | restart: mean recall | resume: mean recall | resume: failure rate (−0.1 pp in all splits) |
|---|---|---|---|
| random (control) | 0% | **0%** | 0% |
| `short_walk` | 0% | 0% | 0% |
| `contrast` | 0% | 0% | 0% |
| stability doubling (τ = 0.7–1.0) | 0% | 0% | 0–18% |
| `boundary` | 0% | 13% | 13% |
| combined (logistic) | 0% | 19% | 18% |
| `lid_hat` | 0% | 21% | 16% |
| oracle (uses ground truth) | 11% | 52% | 58% |

**Head-to-head, one policy, two cost models.** The combined signal at ef₀ = 24, escalating 30% of queries to ef₁ = 48, averaged over 5 test splits:

| | mean dist. comps | mean recall@10 | P(recall < 0.8) |
|---|---|---|---|
| fixed ef at the same cost (dense, ef ≈ 31) | 768 | 0.9100 | 11.5% |
| **policy with resumption** | 768 | **0.9154** (+0.0054; positive in 5/5 splits) | **9.0%** (−2.5 pp, −22% relative) |
| same policy with restart | 982 | −0.029 vs fixed at its cost | +3.5 pp vs fixed at its cost |

So resumption turns a strictly losing strategy into a modest but consistent win. The random control never wins, as the concavity argument predicts. Most of the benefit is in the tail: up to −2.5 points of failure rate, against +0.005–0.008 mean recall. Matching against the dense curve changed almost nothing: grid interpolation was biased by −0.0002 on average (at most 0.001). Earlier "conservative" grid matching had understated the gains.

### 7.7 Guaranteed tail recall with conformal budgets (E6, fig. 13)

**Coverage.** Coverage is guaranteed in expectation over calibration draws. Mean coverage across 20 splits is at or above 1−α in every setting, by +0.012 to +0.048. Individual splits fall below by at most 0.018, as expected for a marginal guarantee.

**Cost at equal guarantee (SIFT).** Mondrian settings vary the score (2), ef₀ ∈ {10, 16, 32} and the number of bins ∈ {1, 2, 3, 4, 6, 8}, giving 36 settings per (r\*, α):

| r\*, α | single conformal ef (cost) | Mondrian, resume: median saving | best saving | share of settings cheaper | Mondrian, restart: share cheaper |
|---|---|---|---|---|---|
| 0.8, 0.05 | ef=49 (1,045) | 0.1% | 5.1% | 50% | 0% |
| 0.8, 0.10 | ef=40 (904) | 7.3% | 9.3% | 56% | 0% |
| 0.9, 0.05 | ef=82 (1,561) | 6.3% | 9.8% | 83% | 0% |
| 0.9, 0.10 | ef=57 (1,177) | 0.1% | 3.0% | 53% | 0% |
| 1.0, 0.05 | ef=181 (2,927) | 3.8% | 9.3% | 83% | 0% |
| 1.0, 0.10 | ef=118 (2,083) | −0.1% | 1.9% | 31% | 0% |

The "best" column is chosen on test data and is optimistic. The unbiased summary is the median, or a setting fixed in advance. With ef₀ = 16 and 4 bins, savings average **4.5%** across the six (r\*, α) cells (range −0.1% to +7.9%), and both scores behave alike. Under restart, all 216 settings cost more than the single conformal ef (median −13% to −40%).

On Gaussian d=64, HNSW is too weak for these targets. Most targets require falling back to exact search for most queries, and binning gains nothing except at r\* = 0.9, α = 0.05 (−7.9%, which comes almost entirely from fallback).

### 7.8 The certification gap (E4, E6, fig. 8, 14)

**Soundness.** Across every certified query in E4 and E6 (SIFT; Gaussian d = 2–64), the certificate had **0 violations**: every certified result had recall 1 against the independent ground truth.

**Cost on SIFT-1M.** Certifying exactness requires scanning far more cells than are needed:

| bound | mean cells scanned (of 1024) | distance comps. |
|---|---|---|
| oracle (cells holding a true neighbour; uses ground truth) | 18.7 (1.8%) | 20.6k |
| bisector, 8 anchors | 660 (64%) | 632k |
| Lagrangian dual, 16 half-spaces | 636 (62%) | 610k |
| PCA bounding box | 641 (63%) | 611k |

A relaxed rule that stops when 0.3·r_k ≤ the lower bound reaches 0.981 recall with 46 cells, but certifies only 0.2% of queries. Per-query certification cost correlates with relative contrast (Spearman ρ = −0.75).

**Dimension.** On Gaussian data with n = 100k and 316 cells, the fraction of cells scanned to certify is:

| d | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| certificate | 0.4% | 1.5% | 18% | 97% | 100% | 100% |
| oracle | 0.4% | 0.8% | 2.6% | 9.8% | 27% | 52% |

**Anatomy.** Fig. 14 uses n = 20k and 128 cells, with exact point-to-cell distances from 60 dual iterations over all centroids. At d = 32, only **8** cells contain a top-10 neighbour, yet **127.5 of 128** remain open under the *exact* cell distance, the best that any cell-geometry certificate can achieve. The median cell comes within **0.42·r₁₀** of the query, while the nearest *data point* in the median cell lies at **1.14·r₁₀**. Cells are geometrically close to the query, but their data are separated from it by only a relative-contrast-sized margin. At d = 4 the two ratios are 4.6 and 5.0, and certification is nearly free. Bounds built from regions or boxes cannot resolve a 14% margin. Certification would need data-dependent bounds of that resolution.

### 7.9 Updates and distribution shift (E5, fig. 9)

| scenario | metric | result |
|---|---|---|
| Growth, SIFT 100k → 1M, incremental HNSW | recall@10 at ef=16 / 64 | 0.877 → 0.787 / 0.991 → 0.961 |
| Growth, IVF-Flat with centroids frozen after 100k | recall at nprobe=16, 1M | 0.921 (rebuilt: 0.925) |
| | largest list / mean | 4.28 (rebuilt: 3.29) |
| Drift (shift 1.0), IVF trained on phase 0 | list-size CV | 1.36 (rebuilt: 0.64) |
| | recall at nprobe=8 | 0.991 (rebuilt: 1.000) |
| | distance comps. | +15% |
| Churn, usearch HNSW, native delete/insert, 200% replaced | recall at ef=16 | 0.826 → 0.716 |
| | failure rate at ef=16 | 28.7% → 50.3% |
| | recall at ef=64 | 0.977 → 0.929 |
| | self-reachability | 99.6% → 95.7% |
| Churn, usearch, explicit rebuild | recall at ef=16 | 0.82–0.83 (stable) |
| Churn, IVF-Flat, native updates | recall at nprobe=16 | 0.949 → 0.948 |
| FAISS HNSW | deletion | unsupported (raises; never silently rebuilt) |

Most of usearch's degradation happens in the first 40% of churn. A rebuild of 200k points (22 s) costs less than the cumulative native inserts (48 s). The 4.3% unreachable after churn is consistent with the 3–4% that Xiao et al. (2024) report on other data.

---

## 8. Discussion

**Mean recall is the wrong headline for reliability.** At the operating points people choose (mean 0.96–0.99), between 0.3% and 2.4% of SIFT queries miss more than two of their ten neighbours. Raising the budget pushes the remaining failures into the high-LID tail, so the last percent of reliability costs disproportionately. Reporting P(recall < τ) beside the mean costs nothing and exposes this.

**The cost model matters as much as signal quality.** The free signals are informative (AUROC up to 0.93; instability up to 0.96). Yet under restart, no signal beats fixed search, because the wasted stage-0 work and the concavity of R(c) cost more than good selection gains. Prefix-monotonicity removes the wasted work exactly, and the same signals then win in every test split in up to a fifth of settings, while random escalation still never does. The gains are modest in the mean (+0.005) and larger in the tail (failure rate 11.5% → 9.0%). We regard the main value as the structural result: escalation on HNSW should *resume*, and evaluations of adaptive HNSW search that restart understate it.

**Guarantees.** Monotone recall makes "required ef" well defined, so a split-conformal quantile yields a finite-sample tail-probability guarantee with no change to the index. Binning by risk makes it cheaper only with resumption. The guarantee is marginal, not per query (contrast PQR-Search), and it fails under query distribution shift, which §7.3 shows is exactly where HNSW degrades most.

**Geometric certificates are bounded by contrast.** Exactness certificates for partition indexes are sound but useless beyond d ≈ 16. The anatomy shows that this is not a matter of better bounds: even exact cell geometry fails, because the distance from the query to a cell's *points* exceeds r_k by only the local relative contrast. That is the same quantity that makes queries hard for HNSW (§7.3).

---

## 9. Limitations

- **One public dataset in this report.** This report covers SIFT-1M only; the GloVe-100 replication is in the paper. SIFT has integer coordinates and many exact ties, and its queries come from the same distribution as the base set. Results on embedding data (cosine, LLM vectors) may differ.
- **Single machine.** Wall-clock latency was measured on a laptop under Windows. Part of E1 overlapped an unrelated job (§6), and those latencies are not used for comparisons. Distance counts are unaffected.
- **Proposition scope.** The proof assumes distinct distances, a fixed entry point and an unbounded candidate heap on layer 0. FAISS's default bounded queue violates it for 0.16% of SIFT queries (§7.6), and exact ties produced one textbook-loop violation. The trace-based resume costs in §7.6–7.7 use FAISS's default search, so they inherit that ~0.2% deviation. Other implementations must be rechecked.
- **Python search loop.** The resumable loop is pure Python (about 3 ms/query at ef=128). We demonstrate *equivalence* and evaluate cost in distance computations; we did not build a production C++ resumable search.
- **Policy family.** Our policies are deliberately simple (two-stage, stability doubling, logistic risk). Learned stoppers (Li et al., 2020; DARTH) were not reimplemented, and we make no claim to beat them.
- **Conformal assumptions.** The guarantee assumes exchangeable queries. The reported "best" Mondrian savings involve selection on test data; we report medians and a fixed setting for that reason.
- **Statistics.** Bootstrap intervals describe uncertainty about the *query distribution* given one index. Construction variance is reported separately and only for E1 (3 seeds) and E5 (2–3 seeds).
- **Not peer-reviewed.** Novelty claims are bounded by our literature search (docs/RELATED_WORK.md).

---

## 10. Future work

1. Implement resumable search inside FAISS or usearch in C++, and measure wall-clock gains rather than distance counts.
2. Combine resumption with *in-traversal* stopping rules (patience, DARTH-style predictors), which can now share a single search state.
3. Conformal guarantees that hold under shift: weighted conformal prediction with a detector for out-of-distribution queries.
4. Certificates at the resolution of relative contrast: per-list distance-quantile sketches or learned lower bounds with verified slack.
5. Repeat on cosine embedding datasets and at 10M–100M scale; study repair strategies for usearch churn (local re-linking vs rebuild).

---

## Figures

| file | content |
|---|---|
| fig1_recall_vs_latency | recall vs single-thread latency, all indexes |
| fig1b_mean_vs_p5_by_work | mean vs p5 recall against distance computations |
| fig2_per_query_recall | per-query recall distributions |
| fig3_mean_vs_failure_rate | mean recall vs P(recall < τ) |
| fig4_hardness_and_ood | recall by LID decile; OOD query sets |
| fig5_dimensionality, fig5b_dataset_size | E3 sweeps |
| fig6_adaptive_* | E4 policy frontiers (restart) |
| fig7_failure_detection_auroc | E4 AUROC |
| fig8_certified_ivf | certificate cost vs dimension |
| fig9_dynamic, fig9b_dynamic_diagnostics | growth, drift, churn |
| fig10_memory_vs_accuracy | memory–accuracy |
| fig11_exact_complexity | exact-engine scaling |
| fig12_resume_vs_restart_* | E6 restart vs resume frontiers |
| fig13_conformal_* | E6 conformal cost at equal guarantee |
| fig14_certification_anatomy | E6 bounds vs exact cell geometry |

---

## References

- L. Amsaleg, O. Chelly, T. Furon, S. Girard, M. E. Houle, K. Kawarabayashi, M. Nett. Estimating local intrinsic dimensionality. KDD 2015.
- M. Aumüller, E. Bernhardsson, A. Faithfull. ANN-Benchmarks: a benchmarking tool for approximate nearest neighbor algorithms. Information Systems 87, 2020.
- M. Aumüller, M. Ceccarello. The role of local intrinsic dimensionality in benchmarking nearest neighbor search. SISAP 2019; extended in Information Systems 101, 2021.
- K. Beyer, J. Goldstein, R. Ramakrishnan, U. Shaft. When is "nearest neighbor" meaningful? ICDT 1999.
- M. Chatzakis, Y. Papakonstantinou, T. Palpanas. DARTH: declarative recall through early termination for approximate nearest neighbor search. PACMMOD 3(4), 2025 (SIGMOD 2026); arXiv:2505.19001.
- H. A. David, H. N. Nagaraja. Order Statistics, 3rd ed. Wiley, 2003.
- M. Douze et al. The Faiss library. arXiv:2401.08281, 2024.
- B. Efron. Bootstrap methods: another look at the jackknife. Annals of Statistics 7(1), 1979.
- J. He, S. Kumar, S.-F. Chang. On the difficulty of nearest neighbor search. ICML 2012.
- P. Indyk, H. Xu. Worst-case performance of popular approximate nearest neighbor search implementations: guarantees and limitations. NeurIPS 2023; arXiv:2310.19126.
- H. Jégou, M. Douze, C. Schmid. Product quantization for nearest neighbor search. IEEE TPAMI 33(1), 2011.
- J. Johnson, M. Douze, H. Jégou. Billion-scale similarity search with GPUs. IEEE Trans. Big Data 7(3), 2021.
- J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, L. Wasserman. Distribution-free predictive inference for regression. JASA 113(523), 2018.
- E. Levina, P. J. Bickel. Maximum likelihood estimation of intrinsic dimension. NIPS 2004.
- C. Li, M. Zhang, D. G. Andersen, Y. He. Improving approximate nearest neighbor search through learned adaptive early termination. SIGMOD 2020.
- M. Li, R. Mittal, S. Rana, S. Shetiya, G. Das, N. Koudas. Graph-based nearest-neighbor search with recall guarantees using graph spanners. arXiv:2607.02338, 2026.
- W.-K. Loh, S. Lee. Per-query recall guarantees for approximate nearest neighbor search in dynamic vector databases. arXiv:2611.07579, 2026.
- Y. A. Malkov, D. A. Yashunin. Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs. IEEE TPAMI 42(4), 2020.
- H. B. Mann, D. R. Whitney. On a test of whether one of two random variables is stochastically larger than the other. Ann. Math. Stat. 18(1), 1947.
- M. Radovanović, A. Nanopoulos, M. Ivanović. Hubs in space: popular nearest neighbors in high-dimensional data. JMLR 11, 2010.
- H. V. Simhadri et al. Results of the NeurIPS'21 challenge on billion-scale approximate nearest neighbor search. PMLR 176, 2022; H. V. Simhadri, M. Aumüller, et al. Results of the Big ANN: NeurIPS'23 competition. arXiv:2409.17424, 2024.
- A. Singh, S. J. Subramanya, R. Krishnaswamy, H. V. Simhadri. FreshDiskANN: a fast and accurate graph-based ANN index for streaming similarity search. arXiv:2105.09613, 2021.
- J. Sivic, A. Zisserman. Video Google: a text retrieval approach to object matching in videos. ICCV 2003.
- T. Teofili, J. Lin. Patience in proximity: a simple early termination strategy for HNSW graph traversal in approximate k-nearest neighbor search. ECIR 2025.
- V. Vovk, A. Gammerman, G. Shafer. Algorithmic Learning in a Random World. Springer, 2005.
- M. Wang, X. Xu, Q. Yue, Y. Wang. A comprehensive survey and experimental comparison of graph-based approximate nearest neighbor search. PVLDB 14(11), 2021.
- R. Weber, H.-J. Schek, S. Blott. A quantitative analysis and performance study for similarity-search methods in high-dimensional spaces. VLDB 1998.
- W. Xiao, Y. Zhan, R. Xi, M. Hou, J. Liao. Enhancing HNSW index for real-time updates: addressing unreachable points and performance degradation. arXiv:2407.07871, 2024.
- C. Zhang, R. J. Miller. Distribution-aware exploration for adaptive HNSW search (Ada-ef). arXiv:2512.06636, 2025.
