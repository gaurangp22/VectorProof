# VectorProof

Experiments on the *per-query* reliability of approximate nearest-neighbour (ANN) search.

ANN indexes like HNSW and IVF are normally compared by mean recall. This project
looks at recall per query instead: how many queries fail, which ones, whether a
search can tell that it is failing, and whether spending extra work on those
queries is better than raising the budget for everyone.

Write-up: [What mean recall hides](https://gaurangp22.github.io/VectorProof/) (blog post,
with a link to the [interactive results explorer](https://gaurangp22.github.io/VectorProof/explorer/)).

Everything in this README, the paper and [REPORT.md](REPORT.md) is computed from
the files in [`results/`](results/), which the code here produces. None of it has
been peer-reviewed.

## Main results

Datasets: SIFT-1M, GloVe-100 and synthetic data. Details are in the paper (`paper/main.pdf`).

1. **Tails.** HNSW (M=16) at a mean recall@10 of 0.967 still returns fewer than 8 of
   10 true neighbours for 2.4% of SIFT queries, and a few queries get none. As ef
   grows, the remaining failures pile up in the queries with the highest local
   intrinsic dimensionality: at ef=64, 65% of them are in the top LID decile on
   SIFT (28% on GloVe, where 26% of queries still fail at ef=128).
2. **Difficulty.** Relative contrast explains difficulty better than dimension does.
   Clustered data in d=512 (contrast 4.5) is easy (0.93 recall at ef=64), while
   Gaussian data in d=64 (contrast 1.5) is hard (0.57). Queries from outside the
   data distribution drop HNSW recall from 0.99 to 0.41 on clustered data.
3. **Restarting loses.** Re-searching risky queries from scratch at a larger ef
   costs 0.062 mean recall against fixed ef at the same cost (95% CI
   [0.058, 0.066]) on both SIFT and GloVe. No signal-driven setting won anywhere
   in the sweep. A short concavity argument (Proposition 1 in the paper) explains why.
4. **Resuming is free.** Layer-0 HNSW search at ef₀ expands a prefix of the nodes
   expanded at any larger ef₁ (Theorem 1). So a search can be continued to a larger
   ef with the same result and the same number of distance computations as a fresh
   search, and recall never decreases as ef grows. On FAISS's own graphs this held
   for 100% of checked queries on both datasets. FAISS's bounded candidate queue
   breaks monotonicity for 0.16% of SIFT queries and for none on GloVe. With
   resumption, the same two-stage policy that lost under restart lowers the SIFT
   failure rate from 11.5% to 9.0% at equal cost, in all 5 test splits. A random
   escalation control never wins.
5. **Conformal budgets.** Because recall is monotone in ef, the ef a query needs is
   well defined, and split-conformal calibration gives P(recall ≥ r\*) ≥ 1−α.
   Per-risk-bin (Mondrian) budgets save about 4% over a single budget with
   resumption and cost 13–40% more with restart. On GloVe, HNSW cannot reach most
   targets within ef ≤ 1024, so the guarantee is only met by falling back to exact
   search.
6. **Certificates.** A Voronoi-bisector certificate for IVF-Flat never certified a
   wrong result, but it scans 64% of SIFT's cells (99% of GloVe's) where 1.8%
   (10%) would do. Tighter bounds, even the exact point-to-cell distance, barely
   help. At d=32 cells come within 0.42·r₁₀ of the query while their nearest point
   is at 1.14·r₁₀, so the bound is limited by the data's relative contrast.
7. **Updates.** After 200% delete/insert churn, usearch HNSW falls from 0.83 to 0.72
   recall at ef=16 and 4.3% of points can no longer be found by searching for
   themselves. Rebuilding avoids this, and IVF's exact deletion shows no loss.
   FAISS HNSW does not support deletion, and the framework raises an error rather
   than rebuilding behind your back.

## Prior work and what this adds

| Prior work used here | Added in this project |
|---|---|
| HNSW, IVF-Flat, IVF-PQ via FAISS and usearch | Per-query evaluation: p1/p5, failure rates, distribution-free quantile CIs, paired bootstrap, construction-seed variance |
| LID and relative contrast predict hard queries (Aumüller & Ceccarello) | How well signals available at query time, without ground truth, detect failing queries (AUROC) |
| Adaptive early termination (Li et al. 2020; Teofili & Lin 2025; DARTH; Ada-ef) | Budget-matched comparison of restart-based escalation against a random control and an oracle, plus the break-even argument |
| HNSW best-first search; distance reuse in Certify-then-Rectify (2026) | Prefix property: lossless resumption and monotone recall, proved and checked on FAISS graphs |
| Split / Mondrian conformal prediction (Vovk et al.; Lei et al.) | Conformal ef budgets with a tail-probability recall guarantee |
| Voronoi bisector bound, Lagrangian duality, bounding boxes | IVF exactness certificates and a breakdown of why they stay expensive |
| Unreachable points after HNSW updates (Xiao et al. 2024) | Self-reachability under native churn vs. rebuild |

References are listed in [docs/RELATED_WORK.md](docs/RELATED_WORK.md).

## Layout

```
src/vectorproof/
  exact.py              brute-force k-NN in NumPy (ground truth, no ANN library)
  indexes/              common interface and declared update capabilities
    base.py             ANNIndex, Capabilities, SearchResult
    faiss_backends.py   FAISS Flat / HNSW / IVF-Flat / IVF-PQ (+ optional exact re-rank)
    usearch_backend.py  usearch HNSW (native delete); hnswlib adapter if installed
  datasets/             synthetic generators, drifting mixture, ANN-Benchmarks HDF5 loader
  metrics/              recall (id and tie-aware), tail summaries, bootstrap, LID/RC/expansion
  adaptive/             query signals, two-stage and stability policies, certified IVF probing,
                        resumable_hnsw.py, conformal.py
  workloads/            insert/delete/rebuild simulator with an exact mirror of the live set
  plotting.py           figures for results/
  cli.py                `vectorproof ...`
experiments/            e0 ground truth ... e6 resumption/conformal/certificates, e6b/e6c checks
configs/                YAML per experiment; configs/quick/ for short smoke runs, configs/glove/ for GloVe
benchmarks/             scaling of the exact engine
tests/                  pytest suite
paper/                  LaTeX source, figure script, PDF
frontend/               static results explorer
```

Update support per backend (`vectorproof capabilities`):

| backend | insert | native delete | needs training | exact distances |
|---|---|---|---|---|
| faiss-flat | yes | yes | no | yes |
| faiss-hnsw | yes | no (raises `UnsupportedOperation`) | no | yes |
| faiss-ivfflat | yes | yes | yes (centroids frozen after) | yes |
| faiss-ivfpq | yes | yes (not with re-rank) | yes | no |
| usearch-hnsw | yes | yes | no | yes |

## Running it

```bash
python -m venv .venv && .venv/Scripts/activate     # Python 3.11+, developed on 3.14
pip install -e ".[dev]"
pytest -q
vectorproof run-all --quick                         # small synthetic run -> results/quick/
# SIFT-1M: put http://ann-benchmarks.com/sift-128-euclidean.hdf5 (525 MB) in data/
./run_full.sh                                       # all experiments + figures, several hours, resumable
# GloVe-100: put glove-100-angular.hdf5 in data/
./run_glove.sh
```

Seeds are fixed in the configs. Ground truth is cached in `results/cache/`, keyed by
a hash of the data. Each experiment writes a `manifest.json` with its config,
library versions and hardware.

Paper: `python paper/fill_glove.py && python paper/make_figures.py`, then
`tectonic paper/main.tex`.

Results explorer: `python frontend/build_data.py`, then
`python -m http.server 8765 --directory frontend` and open http://localhost:8765.

## Other documents

- [REPORT.md](REPORT.md): longer technical report
- [docs/MATH.md](docs/MATH.md): algorithms, metrics, statistics and proofs
- [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md): decisions, failed attempts, open questions

## License

MIT. Gaurang Pant.
