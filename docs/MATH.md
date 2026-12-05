# Mathematical background

Notation. Base set $X = \{x_1,\dots,x_n\} \subset \mathbb{R}^d$, query $q \in \mathbb{R}^d$,
distance $\delta(q,x)$. $N_k(q)$ is the exact set of the $k$ nearest base points
(ties broken by the smaller id), $r_i(q)$ the Euclidean distance to the $i$-th
nearest neighbour, and $A_k(q)$ the $k$ ids an approximate index returns.

---

## 1. Exact search (the ground truth)

**Squared Euclidean distance.** $\delta(q,x) = \lVert q-x\rVert^2 = \lVert q\rVert^2 - 2\langle q,x\rangle + \lVert x\rVert^2$.
For a batch $Q\in\mathbb{R}^{b\times d}$ the whole distance matrix is
$\lVert q\rVert^2\mathbf 1^\top - 2QX^\top + \mathbf 1\lVert x\rVert^{2\top}$, so one GEMM does
the $O(bnd)$ work. Ranking for a fixed query does not depend on $\lVert q\rVert^2$, so
the engine ranks by $\lVert x\rVert^2 - 2\langle q,x\rangle$.

**Cosine.** With unit vectors $\hat q,\hat x$: $\lVert\hat q-\hat x\rVert^2 = 2 - 2\cos(q,x)$. That is a
strictly decreasing function of cosine similarity, so cosine k-NN equals L2 k-NN on
normalised vectors, and $1-\cos = \lVert\hat q - \hat x\rVert^2/2$.

**Numerical precision.** The expansion subtracts two large numbers. In float32
the absolute error is about $\epsilon_{32}(\lVert q\rVert^2 + \lVert x\rVert^2)$ with $\epsilon_{32}\approx 6\cdot 10^{-8}$,
which can reorder near-ties. The engine therefore keeps the best $k+s$ float32
candidates ($s=32$ by default) and re-ranks them with directly computed float64
$\lVert q-x\rVert^2$. A true neighbour can only be lost if float32 error exceeds the gap
between the $k$-th and the $(k+s)$-th candidate, which on SIFT never happened:
all 112 queries whose top-100 differed from the ANN-Benchmarks reference set
differed only by equidistant points (E0).

**Complexity.** Time $\Theta(|Q|\,n\,d)$ for the products, $\Theta(|Q|\,n)$ for
`argpartition` selection, and $O(|Q|(k+s)(d+\log(k+s)))$ for the re-rank. Memory
is $O(bn)$ for one batch, with $b$ chosen so a batch fits a fixed budget
(512 MiB by default). No sub-linear exact method is competitive in high $d$:
tree-based pruning degrades to a linear scan once $d \gtrsim 10$–20 (Weber et al., 1998).

---

## 2. HNSW (Malkov & Yashunin, 2016/2020)

A hierarchy of proximity graphs. Each inserted point draws a top level
$\ell = \lfloor -\ln(U)\, m_L \rfloor$, $U\sim\mathcal U(0,1)$, with $m_L = 1/\ln M$, so level
populations shrink geometrically by a factor of about $M$. Each point is linked to
about $M$ neighbours per layer ($2M$ on layer 0 in FAISS). Neighbours are chosen
by a diversity heuristic: candidate $c$ is kept only if it is closer to the new
point than to any already-kept neighbour. That approximates a relative
neighbourhood graph and preserves long-range links.

**Search.** Greedy descent from the top layer to layer 1 with beam width 1,
then a best-first search on layer 0 with a candidate list of size
$ef = \max(ef_{search}, k)$. Search stops when the closest unexpanded candidate is
farther than the worst of the $ef$ best found. Cost is the number of distance
computations, roughly $ef \times$ (out-degree) $\times$ (expansion rounds).

**Guarantees.** None for worst-case recall. Empirically the cost grows close to
logarithmically with $n$ on low-intrinsic-dimension data. Indyk & Xu (2023)
construct instances where HNSW needs $\Omega(n)$ work to return any true neighbour.
That is why this project treats every HNSW difficulty signal as a heuristic.

**Deletion.** FAISS's `IndexHNSWFlat` has no `remove_ids`. usearch removes nodes
natively. Removing nodes from a proximity graph can disconnect regions, and
re-insertions are linked through the damaged graph. Xiao et al. (2024) call the
result *unreachable points*. We measure it as **self-reachability**: the fraction
of live points returned at rank 1 when queried with their own vector.

---

## 3. IVF (inverted file; Sivic & Zisserman 2003, Jégou et al. 2011)

Train $L$ = `nlist` centroids $c_1..c_L$ with k-means. Each base vector is stored in
the list of its nearest centroid, so the lists partition space into Voronoi
cells. A query compares itself with all $L$ centroids, then scans the `nprobe`
nearest cells exhaustively. With balanced lists the cost is
$L + \text{nprobe}\cdot n/L$ distance computations, minimised at $L\approx\sqrt{\text{nprobe}\cdot n}$,
hence the usual $L\propto\sqrt n$ rule.

**Failure mode.** A true neighbour is missed exactly when it lies in a cell
ranked below `nprobe` by centroid distance. That happens when $q$ sits near a
cell boundary, which is common in high dimension, where most of a cell's mass
lies near its boundary. Centroids are frozen after training. Under
distribution shift, new points pile into the few cells nearest the new region
(list imbalance), so the per-query cost and its variance grow.

**Deletion** is exact: an id is removed from its list, and nothing else depends on it.

---

## 4. Product quantisation (Jégou, Douze & Schmid, 2011)

Split $x$ into $m$ sub-vectors of dimension $d/m$ and quantise each with its own
$2^{b}$-word codebook (k-means). A code takes $m\,b/8$ bytes; with $b=8$ and $m=16$
that is 16 bytes, against 512 bytes of raw float32 for SIFT. Asymmetric distance
computation (ADC) estimates
$\lVert q-x\rVert^2 \approx \sum_{j=1}^m \lVert q^{(j)} - c^{(j)}_{i_j(x)}\rVert^2$ with per-query lookup tables.
The estimate is biased by the quantisation error, so **reported distances are
not exact** and the ranking itself is approximate even with `nprobe = nlist`.
Recall then plateaus below 1. Exact re-ranking of the top $k\cdot\rho$ PQ candidates
using stored raw vectors (`IndexRefineFlat`) restores accuracy at the price of
memory.

---

## 5. A certificate for IVF-Flat (bisector bound)

**Lemma.** Let $x$ belong to cell $j$, i.e. $\lVert x-c_j\rVert \le \lVert x-c_a\rVert$ for every $a$. Then
for any query $q$ and any $a$ with $\lVert q-c_j\rVert > \lVert q-c_a\rVert$,

$$\lVert q-x\rVert \;\ge\; LB_{j,a}(q) := \frac{\lVert q-c_j\rVert^2 - \lVert q-c_a\rVert^2}{2\,\lVert c_j-c_a\rVert}.$$

*Proof.* The condition $\lVert x-c_j\rVert^2 \le \lVert x-c_a\rVert^2$ expands to the linear inequality
$\langle x, c_a-c_j\rangle \le (\lVert c_a\rVert^2-\lVert c_j\rVert^2)/2$, a half-space $H_{j,a}$ bounded by the
perpendicular bisector of $c_j c_a$. The signed distance of $q$ to that hyperplane, in
the direction of $u = (c_a-c_j)/\lVert c_a-c_j\rVert$, is
$\big(\langle q, c_a-c_j\rangle - (\lVert c_a\rVert^2-\lVert c_j\rVert^2)/2\big)/\lVert c_a-c_j\rVert = (\lVert q-c_j\rVert^2-\lVert q-c_a\rVert^2)/(2\lVert c_a-c_j\rVert)$.
When it is positive, $q\notin H_{j,a}$ and every point of $H_{j,a}$, $x$ included, is at
least that far from $q$. ∎

Let $LB_j(q) = \max_{a\in A} LB_{j,a}(q)$ for any anchor set $A$; we use the 8 centroids
nearest to $q$.

**Theorem (early-termination certificate).** Suppose the cells in a set $P$ have
been scanned exactly and the $k$-th best distance found is $r_k$. If
$r_k \le \min_{j\notin P} LB_j(q)$, the current top-$k$ is the exact top-$k$, up to ties at
distance exactly $r_k$.

*Proof.* Every unscanned point lies in some cell $j\notin P$ and so, by the lemma, at
distance $\ge LB_j(q) \ge r_k$. No unscanned point can displace a current result. ∎

**Preconditions.** Assignment used the same centroids with exact distances.
FAISS assigns with an exact flat quantiser. The scanned distances must be
exact too, which holds for IVF-Flat but not IVF-PQ. The test suite checks the
theorem empirically: across all experiments, every certified query had recall 1
against the independent ground truth (0 violations).

**Relaxation.** Stopping when $\alpha\, r_k \le \min_{j\notin P}LB_j$ with $\alpha<1$ is a
heuristic with no guarantee. It trades the certificate for cost.

**Why it fails in high dimension.** $LB_{j,a}$ is a distance to a single hyperplane,
while a Voronoi cell is an intersection of many half-spaces. In high dimension
the cell's nearest point can be much farther than any single bisector
suggests, so the bound becomes loose. Meanwhile $r_k$ approaches the typical
inter-point distance (concentration of measure). E4 measures the resulting
*certification gap*, which grows with dimension.

---

## 6. Retrieval metrics

**Recall@k (id-based):** $R_k(q) = |A_k(q)\cap N_k(q)|/k$.

**Tie-aware recall@k:** $\tilde R_k(q) = \frac1k\,|\{a\in A_k(q): \delta(q,a) \le r_k(q)^2(1+\varepsilon)\}|$,
counting each distinct id once. Here $\delta(q,a)$ is **recomputed exactly** from the
vectors and not taken from the index. It credits equally-near alternatives,
which matter on SIFT: integer coordinates create many exact ties.

**Aggregates.** Mean, quantiles (p1/p5/p10 with the "lower" order-statistic
definition), minimum, and failure rates $\Pr[R_k<\tau]$. Per-query recall is
discrete ($\{0, 0.1, \dots, 1\}$ for $k=10$), so quantiles move in steps of 0.1. That is
why failure rates are reported alongside them.

---

## 7. Uncertainty

**Bootstrap** (Efron, 1979). Resample queries with replacement and use
percentile intervals. For differences between two methods on the *same* queries
we use the **paired** bootstrap: resample query indices once and apply them to
both.

**Distribution-free quantile interval.** For i.i.d. $X_1..X_n$ with order statistics
$X_{(i)}$ and population $p$-quantile $\xi_p$, let $B\sim\text{Bin}(n,p)$ count samples
$\le \xi_p$. Then $\{X_{(l)} \le \xi_p\} = \{B\ge l\}$ and $\{X_{(u)}\ge\xi_p\} \supseteq \{B\le u-1\}$, so

$$\Pr\big(X_{(l)}\le\xi_p\le X_{(u)}\big) \;\ge\; \Pr(l\le B\le u-1).$$

We pick the largest $l$ and the smallest $u$ with tail probabilities $\le (1-\gamma)/2$.
The guarantee holds for any continuous distribution and is conservative for
discrete ones. `test_quantile_ci_coverage_by_simulation` verifies the coverage.
The one-sided version gives a *minimum sample size*: no lower confidence bound
for $\xi_p$ exists unless $(1-p)^n \le 1-\gamma$. For $p=0.05$ and $\gamma = 0.95$ that means
$n\ge 59$ queries. Below that, no number of perfect results can certify the 5th
percentile.

**Construction variance** is reported as the across-seed standard deviation. It
is a different source of variance from query sampling, and the two are never
pooled.

---

## 8. Hardness measures

**LID (maximum-likelihood estimator).** Model the distance distribution near $q$ as
$F(r)\propto r^{m}$. The MLE from the $k$ nearest distances
(Levina & Bickel 2004; Amsaleg et al. 2015) is

$$\widehat{\mathrm{LID}}(q) = -\Big(\frac1k\sum_{i=1}^{k}\ln\frac{r_i}{r_k}\Big)^{-1}.$$

The test suite checks that it recovers $m$ for uniform data in $\mathbb R^m$. The
default is $k=100$.

**Relative contrast** (He, Kumar & Chang, 2012): $RC(q) = \mathbb E_x[\lVert q-x\rVert]/r_1(q)$. As
$RC\to 1$ the nearest neighbour is barely nearer than an average point, which
Beyer et al. (1999) showed happens for many distributions as $d\to\infty$.

**Expansion:** $r_{2k}/r_k$.

---

## 9. Adaptive search: cost accounting and a break-even argument

Let $R(c)$ be the fixed-budget curve: the mean recall attained at mean cost $c$
when sweeping $ef$. Empirically it is increasing and concave. A two-stage
policy searches every query at $ef_0$ (cost $c_0$, recall $R_0$) and re-searches a
fraction $f$ at $ef_1$ (cost $c_1$, recall $R_1$). FAISS cannot resume a search, so
stage 0 is wasted for escalated queries:

$$C(f) = c_0 + f\,c_1,\qquad \bar R(f) = R_0 + f\,\bar g_{\text{sel}},$$

where $\bar g_{\text{sel}}$ is the mean recall gain $R_1(q)-R_0(q)$ over the selected queries.

**Random escalation** has $\bar g_{\text{sel}} = R_1 - R_0$. Its $(C,\bar R)$ points then lie on the
chord from $(c_0,R_0)$ to $(c_0+c_1, R_1)$. Because $R$ is concave and
$R(c_0+c_1)\ge R(c_1) = R_1$, that chord lies on or below the fixed curve. **Random
escalation cannot beat fixed search on mean recall**, in expectation. This is our main control.
The argument is about the *mean*. Tail metrics (p5, failure rate) are not
linear in $f$, so for them the comparison is empirical. An
informative signal must raise $\bar g_{\text{sel}}$ by enough to overcome (i) the concavity
gap and (ii) the restart penalty $f c_0$. The oracle, which selects by true gain,
is the upper limit for any signal. Because the restart penalty is structural,
a resumable search such as Teofili & Lin (2025) or DARTH (Chatzakis et al.,
2025) removes term (ii) entirely. See Discussion in the report.

**AUROC** is the Mann–Whitney probability that a random failing query scores
higher than a random non-failing one. It is invariant to monotone transforms
of the score, so it measures ranking quality independently of any threshold.
Thresholds are fixed on a calibration split and evaluated on a disjoint test
split.

---

## 10. Prefix-monotonicity of HNSW search (this project)

Consider layer-0 best-first search from a fixed entry point, with candidate
heap $C$, result set $W$ (at most $ef$ elements) and the standard rule. Pop the
closest unexpanded candidate $c$. Stop if $|W|=ef$ and $\delta(c) > \max_W\delta$. Otherwise
expand $c$: compute distances to its unvisited neighbours, and admit a neighbour $u$
to $C$ and $W$ if $|W|<ef$ or $\delta(u)<\max_W\delta$, evicting the worst of $W$ when it
overflows. Let $S_0$ and $S_1$ be the runs with $ef_0 < ef_1$, and let $\beta_t$ be $S_0$'s
admission bound ($\max_W\delta$ when $W$ is full, else $+\infty$) after its $t$-th expansion.

**Proposition (prefix property).** Assume distances are distinct. Then
$S_1$'s sequence of expansions begins with $S_0$'s whole sequence of expansions.

*Proof sketch (induction on expansions).* Suppose both runs have made the same first
$t$ expansions, so they have visited the same nodes.

1. $S_1$ has admitted a superset of what $S_0$ admitted. Every point $S_1$ admitted
   but $S_0$ rejected had distance $\ge \beta$ at the time it was visited, and $\beta_t$
   only decreases, so those extra points all lie above the current bound $\beta_t$.
   The points of either run with distance $<\beta_t$ are therefore the same set,
   which has fewer than $ef_0 \le ef_1$ elements. So $S_1$'s bound is $\ge \beta_t$, and
   anything $S_0$ admits next, $S_1$ admits too.
2. Suppose $S_0$ does not stop. Its next candidate $c$ has $\delta(c)\le\beta_t$. It is also
   the minimum of $S_1$'s heap, because $S_1$'s extra candidates all exceed $\beta_t$.
   So $S_1$ expands $c$ next.

When $S_0$ stops, $S_1$ simply continues. ∎

**Corollary 1 (lossless resumption).** Take $S_0$'s final state. Enlarge $W$ to
the best $ef_1$ of all visited points and push its unexpanded members back into
$C$. The result is equivalent to $S_1$'s state at the same point: any visited
point outside that enlarged $W$, or left in $C$, lies above $S_1$'s bound and
will never be expanded. Continuing therefore reproduces $S_1$ exactly. **The
results are identical and the total distance computations are identical**, so
escalating from $ef_0$ to $ef_1$ by resumption costs exactly $c(ef_1)$. Restarting
costs $c(ef_0)+c(ef_1)$.

**Corollary 2 (monotone recall).** $S_1$ visits a superset of $S_0$'s points and
returns the $k$ best visited. A true top-$k$ neighbour that $S_0$ returns can only
be displaced by a strictly closer point, which would itself be a true top-$k$
neighbour. So recall@$k$ is non-decreasing in $ef$ for every query.

**Verification.** `adaptive/resumable_hnsw.py` re-implements the textbook loop
on FAISS's graph, so the proposition can be tested on real data.

- *Resumption* (E6 Part A). Resumed and fresh searches gave identical results
  and identical cost on 100% of checked queries: 500 SIFT queries at
  (16→128), (32→256) and (10→512), and 300 Gaussian queries at (16→256).
- *Monotone recall* (E6c, all 10,000 SIFT queries, every integer
  $ef\in[10,128]$). The textbook loop was monotone on all 100 control queries
  and on 15 of 16 queries that FAISS gets wrong. The single exception (query
  5607, $ef$ 18→19) diverges at its 17th expansion between two candidates with
  **exactly equal** float32 distances. That is the excluded case: SIFT has
  integer coordinates, so exact ties occur.
- *FAISS is not the textbook loop.* By default FAISS caps its candidate queue at
  $ef$ (`bounded_queue`), and that breaks the prefix property. Recall decreased
  somewhere on the grid for 16 queries (0.16%, 39 steps). With
  `bounded_queue=False` only the tie case remains (1 query), mean recall is equal
  or marginally higher (0.7160 vs 0.7158 at $ef=10$), and cost is unchanged.
  `check_relative_distance` has no effect once the queue is unbounded. Our loop
  matches FAISS's ids for 100% of control queries at $ef\in\{16,64\}$.

*Scope:* layer-0 search with a fixed entry point (the upper layers are
$ef$-independent greedy descent), distinct distances, and an unbounded candidate
heap. Trace-based resumption costs in E6 use FAISS's default search, which
deviates on about 0.2% of queries. Implementations with other heuristics must be
rechecked.

**Consequence for §9.** With resumption the restart penalty disappears:
$C(f) = (1-f)c_0 + f c_1$. Random escalation then lies on the chord between two
points *on* the fixed curve, which concavity still keeps at or below the curve
for mean recall. So a policy beats fixed search exactly when its signal
selects queries whose gain exceeds the chord's.

---

## 11. Conformal budget selection (application of standard conformal prediction)

Write $ef^*(q) = \min\{ef \in \mathcal G : R_k(q,ef)\ge r^*\}$. By Corollary 2,
$R_k(q,ef)\ge r^* \iff ef\ge ef^*(q)$. Assume calibration queries $q_1..q_n$ and a test
query are exchangeable. Then the split-conformal quantile
$\widehat{ef} = ef^*_{(\lceil (n+1)(1-\alpha)\rceil)}$ satisfies
$\Pr(ef^*(q_{\text{new}})\le\widehat{ef}) \ge 1-\alpha$ (Vovk et al. 2005; Lei et al. 2018), i.e.
$\Pr(R_k(q_{\text{new}},\widehat{ef})\ge r^*)\ge 1-\alpha$.

**Mondrian version.** Let $b(q)$ be a bin computed from observable stage-0 signals
by a function fitted on a *separate* split. Calibrating within each bin gives
$\Pr(R_k\ge r^*\mid b)\ge 1-\alpha$ for every bin, and hence marginally. A bin whose
quantile index exceeds its sample size gets $+\infty$. Those queries fall back to
exact search, recall 1 at cost $n$, which keeps the guarantee. The guarantee is
about the query *distribution*. It is not a per-query certificate (contrast
PQR-Search, which randomises the index), and it is void under query
distribution shift.

---

## 12. Why geometric certificates fail: an anatomy

E6 Part D compares, per query, the cells a certificate leaves open with the cells
that actually contain a top-$k$ neighbour, for increasingly strong bounds:
single bisector ⊂ Lagrangian dual over 16 half-spaces ⊂ exact distance to
the Voronoi cell (all $L-1$ half-spaces; the best any cell-geometry certificate
can do), and separately a *data-aware* bound (a per-list bounding box in a PCA
basis).

**Dual bound.** $\tfrac12\operatorname{dist}(q,P_j)^2 = \min\{\tfrac12\lVert x-q\rVert^2: G_jx\le h_j\}$ has
dual $\max_{\lambda\ge0}\lambda^\top b_j - \tfrac12\lambda^\top G_jG_j^\top\lambda$. By weak duality every
$\lambda\ge0$ gives a valid lower bound, so the certificate stays sound after any
number of coordinate-ascent steps.

**Data-aware bound.** $U$ is orthogonal, so $\lVert q-x\rVert^2 = \lVert U^\top(q-x)\rVert^2 \ge \sum_t \operatorname{dist}(u_t^\top q,[lo_{jt},hi_{jt}])^2$.

The mechanism the measurements point to: in high intrinsic dimension the
distance from $q$ to the nearest point of a cell that holds no neighbour exceeds
$r_k$ only by a small factor. That factor is local relative contrast. Any bound
derived from a cell's *region* or *bounding volume* must resolve that small
margin, and regions and boxes extend far closer to $q$ than the data they
contain.

---

## References

See [RELATED_WORK.md](RELATED_WORK.md) for full references.
