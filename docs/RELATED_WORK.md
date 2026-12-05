# Related work

Every reference below was checked against its publisher page, arXiv listing or
author PDF on 2026-11-30. Where only an arXiv version was confirmed, we say so.
Each entry says what we take from the work and how it relates to VectorProof.

## 1. ANN algorithms used in this project (established methods)

- **Y. A. Malkov, D. A. Yashunin.** *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* IEEE TPAMI 42(4), 2020; arXiv:1603.09320 (2016). HNSW, the graph index we study. We use the FAISS and usearch implementations unchanged.
- **H. Jégou, M. Douze, C. Schmid.** *Product quantization for nearest neighbor search.* IEEE TPAMI 33(1), 2011. IVF-ADC and product quantisation. Also the origin of the SIFT1M (ANN_SIFT1M) benchmark set.
- **J. Sivic, A. Zisserman.** *Video Google: a text retrieval approach to object matching in videos.* ICCV 2003. The inverted-file idea applied to visual descriptors, which IVF indexing descends from.
- **J. Johnson, M. Douze, H. Jégou.** *Billion-scale similarity search with GPUs.* IEEE Trans. Big Data 7(3), 2021; arXiv:1702.08734. The original FAISS paper.
- **M. Douze, A. Guzhva, C. Deng, J. Johnson, G. Szilvasy, P.-E. Mazaré, M. Lomeli, L. Hosseini, H. Jégou.** *The Faiss library.* arXiv:2401.08281, 2024. Library documentation of the indexes, search parameters and statistics counters (`hnsw_stats`, `indexIVF_stats`) we use to count distance computations.
- **A. Vardanian.** *USearch* (software), unum-cloud/usearch, version 2.26.6 used here. The second HNSW implementation, chosen because it supports native deletion. Cited as software, not as a paper.

## 2. Benchmarking methodology and query difficulty

- **M. Aumüller, E. Bernhardsson, A. Faithfull.** *ANN-Benchmarks: A benchmarking tool for approximate nearest neighbor algorithms.* Information Systems 87, 2020 (SISAP 2017). The standard benchmark suite. Source of our SIFT-128 HDF5 file and its reference neighbours, and of the distance-based ("tie-aware") recall definition. ANN-Benchmarks reports *mean* recall. Our work concentrates on the per-query distribution.
- **M. Aumüller, M. Ceccarello.** *The role of local intrinsic dimensionality in benchmarking nearest neighbor search.* SISAP 2019, LNCS 11807, pp. 113–127; extended as *The role of local dimensionality measures in benchmarking nearest neighbor search*, Information Systems 101, 2021, 101807. Shows that LID, relative contrast and expansion vary across queries and predict difficulty. We use the same three measures as *ground-truth* references and ask a different question: whether difficulty can be detected *at query time without ground truth*.
- **J. He, S. Kumar, S.-F. Chang.** *On the difficulty of nearest neighbor search.* ICML 2012. Defines relative contrast.
- **E. Levina, P. J. Bickel.** *Maximum likelihood estimation of intrinsic dimension.* NIPS 2004. The MLE for intrinsic dimension.
- **L. Amsaleg, O. Chelly, T. Furon, S. Girard, M. E. Houle, K. Kawarabayashi, M. Nett.** *Estimating local intrinsic dimensionality.* KDD 2015. The LID estimator form we implement.
- **K. Beyer, J. Goldstein, R. Ramakrishnan, U. Shaft.** *When is "nearest neighbor" meaningful?* ICDT 1999. Distance concentration in high dimension, which motivates the dimensionality sweep.
- **R. Weber, H.-J. Schek, S. Blott.** *A quantitative analysis and performance study for similarity-search methods in high-dimensional spaces.* VLDB 1998. Explains why exact sub-linear methods degrade to linear scans, which justifies brute force as ground truth.
- **M. Radovanović, A. Nanopoulos, M. Ivanović.** *Hubs in space: popular nearest neighbors in high-dimensional data.* JMLR 11, 2010. Background on high-dimensional neighbourhood structure.
- **H. V. Simhadri et al.** *Results of the NeurIPS'21 Challenge on Billion-Scale Approximate Nearest Neighbor Search.* PMLR 176, 2022; and **H. V. Simhadri, M. Aumüller, A. Ingber, M. Douze, et al.** *Results of the Big ANN: NeurIPS'23 competition.* arXiv:2409.17424 (NeurIPS 2025 Datasets & Benchmarks track). Includes streaming (insert/delete) and out-of-distribution tracks, the large-scale counterparts of our E5 and E2.
- **M. Wang, X. Xu, Q. Yue, Y. Wang.** *A comprehensive survey and experimental comparison of graph-based approximate nearest neighbor search.* PVLDB 14(11), 2021. A survey of graph indexes.

## 3. Worst-case behaviour of graph indexes

- **P. Indyk, H. Xu.** *Worst-case performance of popular approximate nearest neighbor search implementations: guarantees and limitations.* NeurIPS 2023; arXiv:2310.19126. Constructs instances on which HNSW, NSG and fast-preprocessing DiskANN need time linear in $n$ to reach reasonable accuracy. This is why we never call an HNSW signal a guarantee.

## 4. Query-adaptive search and early termination (closest prior work)

- **C. Li, M. Zhang, D. G. Andersen, Y. He.** *Improving approximate nearest neighbor search through learned adaptive early termination.* SIGMOD 2020. Gradient-boosted models predict, per query, when to stop an IVF or HNSW search, using static and runtime features. Our two-stage policy is a much simpler, training-light relative. We do not claim to improve on it.
- **T. Teofili, J. Lin.** *Patience in proximity: a simple early termination strategy for HNSW graph traversal in approximate k-nearest neighbor search.* ECIR 2025. Stops traversal once the candidate set has stopped improving, a "saturation" rule. Related to our stability signal, but applied *inside* one traversal. We can only compare restarts, because FAISS does not expose its traversal loop.
- **M. Chatzakis, Y. Papakonstantinou, T. Palpanas.** *DARTH: Declarative recall through early termination for approximate nearest neighbor search.* PACMMOD 3(4) (SIGMOD 2026); arXiv:2505.19001. A learned recall predictor invoked during HNSW/IVF search, to meet a user-declared recall target.
- **C. Zhang, R. J. Miller.** *Distribution-aware exploration for adaptive HNSW search* (Ada-ef). arXiv:2512.06636, accepted to SIGMOD 2026. Chooses ef per query from a statistical model of the query-to-data distance distribution.

**How VectorProof differs, and what we do not claim.** The methods above
optimise *mean* recall per unit of work, mostly with learned models and
modified search loops. VectorProof (i) evaluates adaptivity against the **tail**
(5th-percentile recall and failure rate) as well as the mean; (ii) compares
policies at **matched mean distance computations**, with a **random-escalation
control** and an **oracle** upper bound, and shows analytically (MATH.md §9)
why restart-based escalation is disadvantaged; (iii) contrasts heuristic
signals with a **provable certificate** for IVF-Flat and measures how fast that
certificate degrades with dimension. The bisector lower bound itself is
classical Voronoi geometry, and pruning by cell bounds is old in exact
nearest-neighbour search. We claim only to have measured its usefulness as an
early-termination certificate for IVF on modern benchmark data. We found no
prior work reporting this "certification gap", but our search was limited and
we do not claim priority.

## 4b. Recall *guarantees* for ANN search (closest prior work to E6)

- **W.-K. Loh, S. Lee.** *Per-query recall guarantees for approximate nearest neighbor search in dynamic vector databases* (PQR-Search). arXiv:2611.07579, Nov 2026 (extended version of an ICDE 2027 submission). An IVF operator with rotated 1-bit residual codes that guarantees Pr[Recall(q) < τ] ≤ δ **for every query**. The probability is over a random rotation inside the index, and the guarantee holds through insertions and deletions. Our conformal guarantee is weaker: it is marginal over the query distribution and assumes exchangeability. In return it needs no change to the index and applies to HNSW.
- **M. Li, R. Mittal, S. Rana, S. Shetiya, G. Das, N. Koudas.** *Graph-based nearest-neighbor search with recall guarantees using graph spanners* (Certify-then-Rectify). arXiv:2607.02338, 2026. An HNSW result is certified by a calibrated test, or a recovery search *reuses the distances already evaluated*, with an end-to-end population recall guarantee. This is the closest work to our resumable escalation. Our prefix-monotonicity proposition (MATH.md §10) gives a simple proof that resuming standard HNSW search is lossless, identical to a fresh larger-ef search in result *and* cost. We do not know whether CTR states this property.
- **M. Chatzakis, Y. Papakonstantinou, T. Palpanas.** *DARTH+: Approximate nearest neighbor search with declarative recall and quality guarantees* (author manuscript, 2026; extends DARTH). Adds optional probabilistic guarantees to learned early termination. We did not read the full method.
- Conformal prediction background: **V. Vovk, A. Gammerman, G. Shafer.** *Algorithmic Learning in a Random World*, Springer 2005 (split, inductive and Mondrian conformal prediction); **J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, L. Wasserman.** *Distribution-free predictive inference for regression*, JASA 113(523), 2018 (the finite-sample split-conformal quantile).

**Positioning of E6.** (i) Prefix-monotonicity: a short proof and an empirical check, on SIFT-1M, that resumption is lossless, plus the corollary that per-query recall is monotone in ef. We found no explicit statement of either in the works above, but we may have missed one. (ii) Mondrian-conformal budget selection uses only textbook conformal machinery. The contribution is the combination: monotonicity makes the "required ef" score well defined, resumption makes the adaptive budget cheap, and a **tail-probability** guarantee P(recall ≥ r*) ≥ 1−α is evaluated at matched guarantee against a single conformal ef. (iii) The certification-gap anatomy, including the exact distance-to-cell limit, is a measurement study. We claim no new bound beyond applying weak duality and per-list bounding boxes.

## 5. Dynamic / streaming indexes

- **A. Singh, S. J. Subramanya, R. Krishnaswamy, H. V. Simhadri.** *FreshDiskANN: A fast and accurate graph-based ANN index for streaming similarity search.* arXiv:2105.09613, 2021. Deletions in graph indexes and the cost of periodic rebuilding.
- **W. Xiao, Y. Zhan, R. Xi, M. Hou, J. Liao.** *Enhancing HNSW index for real-time updates: addressing unreachable points and performance degradation.* arXiv:2407.07871, 2024. Names the *unreachable points* phenomenon after HNSW delete/insert cycles, reporting roughly 3–4% unreachable after 200 update iterations on GIST. Our self-reachability metric in E5 is a simple version of their measurement, applied to usearch.

## 6. Statistics

- **B. Efron.** *Bootstrap methods: another look at the jackknife.* Annals of Statistics 7(1), 1979.
- **H. A. David, H. N. Nagaraja.** *Order Statistics*, 3rd ed., Wiley, 2003. Distribution-free confidence intervals for quantiles (Ch. 7).
- **H. B. Mann, D. R. Whitney.** *On a test of whether one of two random variables is stochastically larger than the other.* Annals of Mathematical Statistics 18(1), 1947. The basis of the AUROC computation.
