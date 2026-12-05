# Research log

A chronological record of decisions, assumptions, failures and open questions.
Entries are dated 2026-11-30 / 12-01 (one extended working session).

---

## 0. Environment inspection

- Machine: Intel Core i5-12450H (8 cores / 12 threads), 15.7 GiB RAM, Windows 11, no GPU used.
- Python 3.14.6 (the only interpreter installed). NumPy 2.5.5, SciPy 1.18.1, FAISS-cpu 1.16.0, usearch 2.26.6.
- **Failed: hnswlib.** `pip install hnswlib` (0.8.0) has no Python 3.14 Windows wheel, and building it from source needs MSVC, which is not installed. `chroma-hnswlib` failed too. **Decision:** use usearch as the second HNSW implementation. It also has the property we needed hnswlib for: native deletion. An `HnswlibHNSW` adapter exists and is registered automatically if hnswlib is importable, but it is untested here and no result depends on it.
- Dataset: SIFT-1M from ANN-Benchmarks (`sift-128-euclidean.hdf5`, 525 MB). GloVe-100 was added later (section on GloVe below); Fashion-MNIST and NYTimes were not used.

## 1. Framing decisions

- **Why this question.** Mean recall@10 is the standard headline in ANN benchmarks. It averages over a heavy-tailed per-query distribution, and a system that returns 0/10 correct neighbours for 1% of queries can still report 0.98. Retrieval-augmented systems and deduplication pipelines care about *individual* queries, so the project is organised around the per-query distribution: tail quantiles, failure rates, and their predictability.
- **Why these indexes.** HNSW (graph) and IVF (partition) are the two dominant families in production systems. PQ adds lossy compression, a third failure mechanism. FAISS Flat serves as a second exact reference.
- **Cost unit.** Wall-clock latency on a laptop is noisy and depends on implementation quality. Distance computations, read from FAISS's own counters, are deterministic and comparable across policies. All adaptive comparisons are matched on *mean distance computations*. Latency is reported alongside.
- **Ground truth independence.** `vectorproof.exact` imports neither FAISS nor usearch. It is validated three ways: against float64 brute force (tests), against the ANN-Benchmarks reference neighbours (E0), and against FAISS IndexFlatL2 (E0).

## 2. Implementation decisions

- **Exact engine: float32 GEMM plus float64 re-rank** of `k + 32` candidates. Pure float32 can mis-order near-ties. Pure float64 GEMM is about 2× slower. E0 found 0 genuine disagreements.
- **Tie-breaking by (distance, id)** gives deterministic output. SIFT has integer coordinates, and 2.2% of queries have an exact tie between the 99th and 100th neighbour (E0). That is why tie-aware recall is reported alongside id recall.
- **Cosine via normalisation plus L2** in every backend. This keeps one code path and keeps the IVF certificate valid.
- **External ids for FAISS HNSW** are kept in a NumPy array, because `IndexHNSWFlat` stores none and `IndexIDMap` cannot delete from HNSW anyway.
- **IVF training** uses a 100k sample and 20 k-means iterations. `max_points_per_centroid` is raised so that FAISS does not silently subsample further.
- **Capabilities are declared, not inferred.** `remove()` on FAISS HNSW raises `UnsupportedOperation`. The workload simulator never rebuilds unless asked, and rebuilt results are labelled "explicit rebuild".
- **Trace-based policy evaluation** (see `adaptive/policies.py`). It relies on two properties, both checked by tests. FAISS HNSW search is deterministic. And the top-k of a search with `k_out = ef` equals the result of a `k`-search at the same `ef`, because FAISS uses `ef = max(efSearch, k)`. The second property makes the full candidate list, and the signals computed from it, free. E4 Part E re-executes the headline policy online and checks that recall *and* cost vectors are identical to the trace evaluation. *Correction (E6b):* the second property holds only up to exact ties at rank k. On full SIFT, 0.05–0.14% of queries return a different but equidistant 10th neighbour (recall differs for ≤ 0.07%). E6b's first run asserted exact equality between k=10 searches and the trace and crashed after 1.5 h. It now uses trace semantics for the baseline and records the discrepancy as a diagnostic.
- **Calibration / test split.** Thresholds and the logistic model are fit on half of the queries and evaluated on the other half, over 5 random splits. Without this the policy would be tuned on its own test data.

## 3. Pilot runs and corrections

- **Pilot E1 aborted.** I started E1 while also running smoke tests, which would have contaminated single-thread latency. I killed it and moved all final experiments into one sequential run (`run_full.sh`) with no concurrent heavy work. Light work (writing documents, occasional small scripts) continued on the machine, so latency figures carry some noise. See Limitations.
- **Smoke tests overwrote result folders.** The quick configs originally wrote to the same `results/<exp>` directories. I added an `output:` key so quick runs go to `results/quick/`.
- **usearch API.** A single query returns a `Matches` object, and a batch returns `BatchMatches` with different attributes. The adapter now handles both. This was found by the per-query mode.
- **IVF certificate: anchors.** I tried 1, 8 and 128 anchor centroids for the bisector bound. 8 is as tight as 128 on Gaussian data at d ∈ {4, 8, 16}, and 1 is noticeably looser at d = 8 (89 vs 64 cells). Default: 8.
- **Certificate schedule.** Doubling nprobe (1, 2, 4, …) over-shoots the stopping point by up to 2×. The final configs use growth factor 1.5. The search is incremental (`search_preassigned` on only the new cells), so a finer schedule adds calls but not distance computations.
- **Quick-config observation, before the full run.** On a small, deliberately weak index (Gaussian d=32, HNSW M=6), two-stage escalation with any single signal lost to fixed-ef search at equal cost. Random escalation was no worse than the heuristic signals, and the stability signal had the best AUROC (≈0.85–0.92) but costs a second search. This prompted the break-even analysis in MATH.md §9 and the decision to add (a) the random control and (b) the oracle to every comparison, rather than tuning signals until they "won".
- **Added signal.** `short_walk` (−log distance computations of the stage-0 search). In the pilot, AUROC of raw `ndis` was well *below* 0.5: failing queries perform *fewer* distance computations, consistent with greedy search terminating early in a local minimum. The orientation was fixed before the full run, and the combined logistic model learns orientation from calibration data in any case.

## 4b. Pivot toward constructive contributions (E6)

After the pilot showed that restart-based escalation is structurally disadvantaged
and that the bisector certificate collapses with dimension, I set out to explain
*why* in each case and to build the constructive counterpart.

1. **Resumable HNSW search.** FAISS does not expose its traversal loop, so I
   re-implemented layer-0 best-first search over FAISS's own graph
   (`adaptive/resumable_hnsw.py`) with persistent state (heap, result set, pool
   of visited-but-discarded points). First check: the loop returns *identical*
   ids to FAISS at equal ef. Its distance count is FAISS's plus 1, because it
   also counts the entry point. Second check, and the surprise: resuming 16→256
   gave bit-identical results **and identical cost** to a fresh 256 search. That
   led to the prefix-monotonicity proposition (MATH.md §10), whose two
   corollaries (lossless resumption, monotone recall) do the real work in E6.
   Practical consequence: escalation can be evaluated *exactly* from FAISS traces,
   with an escalated query costing c(ef1) instead of c(ef0) + c(ef1).
2. **Tighter certificates did not close the gap.** A Lagrangian-dual bound over 16
   half-spaces reduced cells by about 25% at d = 8 but by almost nothing at d ≥ 16.
   Running the dual with *all* centroids as anchors gives the exact distance to
   each Voronoi cell, the best any cell-geometry certificate can do. It still left
   almost every cell open at d = 32. Diagnosis: at d = 32 the median distance from q
   to a cell (2.2) is far below r_10 (5.3), while the nearest *point* in a typical
   cell (6.1) is only about 15% beyond r_10. The data, not the geometry, is
   separable, and only by a margin of the size of local relative contrast. A
   data-aware bound (per-list PCA bounding boxes) was sound but barely helped,
   because boxes of about 150 points in 32-d also extend near q. I record this as a
   negative result with a mechanism. Solving it needs bounds that resolve a
   relative-contrast-sized margin.
3. **Conformal budgets.** The statistical route replaces a geometric proof with a
   distribution-level guarantee. Prior work exists: PQR-Search (per-query
   guarantee via randomised rotation, IVF), Certify-then-Rectify (population
   guarantee, HNSW) and DARTH+. My variant gives a *tail-probability* guarantee
   via Mondrian conformal calibration over risk bins, is enabled by monotonicity
   plus resumption, and is compared at equal guarantee against a single conformal ef.
   Early smoke-test finding: with small calibration sets, binning can *cost more*,
   because per-bin quantiles are conservative and hard bins become unbounded. I
   added (a) an exact-search fallback for unbounded bins, which keeps the
   guarantee, and (b) a second binning score, a direct regression of
   log required-ef on the signals, which did better than the failure-probability score.
4. **Process error.** A patch script wrote a non-ASCII "§" in Windows cp1252 into
   `policies.py`, which would have crashed E4 in the queued run. I caught it with a
   UTF-8 scan of all sources, fixed it before E4 started, and now write every patch
   with explicit `encoding="utf-8"`.
5. **Latency contamination.** My smoke tests overlapped E1's single-thread latency
   measurements (roughly 00:10 to 00:27). Recall and distance counts are
   deterministic and unaffected. E1 is re-run at the end of the queue on an idle
   machine, and only the re-run is reported.

## 4. Mathematical assumptions (and where they can fail)

- Queries are i.i.d. draws from a query distribution. That is needed for the bootstrap and order-statistic intervals. The SIFT test queries are a fixed sample, so all intervals describe uncertainty *about that query distribution*.
- Concavity of the fixed-budget curve R(c) underlies the random-escalation argument. It is empirically true on every curve we measured, but it is not a theorem.
- The IVF certificate requires exact assignment and exact scanned distances. It holds for IVF-Flat with a flat quantiser and fails for PQ, which the code refuses.
- The LID estimator assumes locally power-law distance growth. It is biased for small k and for duplicated points (zero distances are dropped).

## 5. Results-driven notes

Written after the full run of 2026-12-04/05. Numbers are in REPORT.md.

- **Prediction that failed: `short_walk` orientation.** In the Gaussian pilot, failing queries made *fewer* distance computations (early termination in a local minimum), and I expected the same on SIFT. On SIFT the opposite holds (AUROC 0.18–0.31). Failing SIFT queries walk longer, plausibly because they sit in dense high-LID regions where many candidates tie closely. Lesson: never fix a signal's direction from one dataset. The logistic combination fits the direction on calibration data, and the report states the reversal.
- **Expected the LID estimate from returned distances to be much worse than ground-truth LID.** It is not: 0.93 vs 0.91 AUROC at ef₀=64. With enough candidates, the candidate list samples the local neighbourhood well.
- **Expected IVF with frozen centroids to lose recall under growth and drift.** It mostly did not (0.921 vs 0.925 rebuilt). The damage shows up as list imbalance and +15% cost instead. I changed the report's framing from "IVF degrades" to "IVF cost degrades".
- **LID does not rank datasets; relative contrast does.** Clustered d=512 has the highest LID (83) but is easy, because its contrast is high (4.5). I had planned to present LID as the main hardness axis. The dimension sweep made contrast the better summary, and the certificate anatomy pointed to the same quantity.
- **Restart vs resume was the decisive variable.** The same signals go from 0% to up to 21% of robustly winning settings (positive in all 5 splits against the dense baseline, E6b). The random control stays at 0% in both cases, which is the check I trust most.
- **Selection bias caught in the conformal analysis.** My first summary reported the best Mondrian configuration per cell (up to −9.8%). That configuration is chosen on test data, so the report uses medians plus a configuration fixed in advance (ef₀=16, 4 bins, ≈4.5%).
- **Grid matching was ambiguous.** Resume-mode gains against interpolated fixed search were positive (+0.007), but slightly negative against the conservative grid point. Rather than choose the convenient one, I added E6b, which measures the fixed curve at every integer ef on the same index and splits. Result: interpolation was accurate (bias −0.0002 on average, at most 0.001); the conservative grid point was simply too harsh. The resume-mode wins hold up.
- **Monotonicity violations on SIFT (0.06%): my first explanation was wrong.** I assumed ties at rank k. E6b found no tie at rank k for any of the 6 queries, and tie-aware recall dropped too. I then tested FAISS's two layer-0 switches (E6c). The default `bounded_queue` (candidate heap capped at ef) causes 15 of 16 violations on a dense grid. Removing it leaves 1 violation at equal cost. That query also violates in the textbook loop, where the two runs diverge at an exactly tied distance, the case the proposition excludes. Lesson: test the explanation before writing it down. MATH §10 had claimed "zero violations" before the data existed, and it was corrected.
- **Certification anatomy.** The exact-cell experiment was meant as an upper bound on what better bounds could achieve. It turned out to be the main negative result: even perfect cell geometry cannot certify at d ≥ 32.
- **Exact-engine scaling.** Time grows like d^0.36, not d¹, over d = 16–1024. At n = 100k, selection and memory traffic over the distance matrix dominate until d ≈ 256. The complexity argument in MATH §1 is asymptotic; the report states the measured constants.
- **Bug found by the full run.** `fig_dynamic` used `d.shift`, which is pandas' `DataFrame.shift` method, not the column. Fixed to `d["shift"]`. Smoke data had not triggered it because the quick E5 config wrote no drift results.
- **Operational.** The first full run was killed when the terminal session that launched it closed. The relaunch used a detached process and a resumable runner. E6's SIFT policy sweep took 76 minutes in pure Python, which is slow but correct.

### Run interruption and CPU contention (2026-12-04/05)

- The first full run stopped at 00:48 on 12-01, during E1, when the terminal that started it was closed. Only E0 had been saved. `run_full.sh` was rewritten to be resumable (it skips experiments with a manifest) and relaunched at 22:47 on 12-04 as a detached process.
- From 00:11 on 12-05, an unrelated job in another project on this machine (`research-1/exp4_precision.py`) ran alongside E1. It roughly quartered single-thread QPS for the IVF-Flat seed 2 and the IVF-PQ configurations (e.g. IVF-PQ m=32 at nprobe=256: 977 QPS in the interrupted run vs 225 here). Recall and distance counts are deterministic and unaffected. Latency numbers for E1 configurations measured after 00:11 are marked as contended in the report and are not used for cross-index speed comparisons.

### GloVe-100 replication (2026-12-05)

- Ran e0, e1, e2, e4, e6, e6b and e6c on GloVe-100 (angular, L2-normalised; configs in `configs/glove/`). Total about 9 h.
- Ground truth matches the ANN-Benchmarks reference on 100% of top-100 sets.
- Held up: resumption is lossless (100% identical results and cost), restart-based escalation loses by the same −0.062 mean recall as on SIFT, and resumed escalation still wins in 9–12% of settings while the random control never does. The certificate never failed.
- Did not carry over: failure concentration in the top LID decile is much weaker (17–28% vs 26–65%), and FAISS's bounded queue produced no monotonicity violations at all, so that finding is SIFT-specific. HNSW is much weaker on GloVe (0.83 mean recall at ef=128), so most conformal targets can only be met by falling back to exact search.
- The paper and README now state which findings are SIFT-only.
