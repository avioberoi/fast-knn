# Adaptation/Implementation of Randomized Approximate Nearest Neighbors Algorithm
## by Peter Jones, Andrei Osipov & Vladimir Rokhlin

## Overview

Given a collection $\{x_i\}_{i=1}^{N}$ of points in $\mathbb{R}^d$, find the $k$ approximate nearest neighbors for **every** point. This is an all-pairs $k$-NN graph construction method, not a single-query index.

### Total Cost:

$$C_{\text{RANN}} = O\Big(T \cdot N \cdot \big(d \cdot \log d + k \cdot (d + \log k) \cdot \log N\big)\Big) + O\Big(N \cdot k^2 \cdot (d + \log k)\Big)$$

For fixed $d$ and $k$: $O(T \cdot N \cdot \log N)$ vs $O(N^2)$ for brute force.

---

## Fit: All-Pairs $k$-NN Graph Construction

### Step 1: Centering `rann.py:_adapt()`

Subtract the center of mass from each point:

$$x_i \leftarrow x_i - \frac{1}{N}\sum_{j=1}^{N} x_j$$

Cost: $O(N \cdot d)$. Translation-invariant for Euclidean distance.

**Some extensions**:
- **Euclidean**: center as above
- **Cosine**: $L_2$-normalize each row (NO centering, cosine is not translation-invariant)
- **Mahalanobis**: center, estimate covariance via Ledoit-Wolf shrinkage, whiten: $x \mapsto Wx$ where $W^TW = V^{-1}$

### Step 2: Random Orthogonal Transform `transform.py:PseudoRandomTransform`

Choose a random orthogonal $\Theta: \mathbb{R}^d \to \mathbb{R}^d$ and replace $x_i$ with $\Theta(x_i)$.

Jones et al. defines $\Theta$ as a structured composition:

$$\Theta = \left(\prod_{j=1}^{M_1} Q_j^{(d)} P_j^{(d)}\right) \cdot F^{(d)} \cdot \left(\prod_{j=M_1+1}^{M_1+M_2} Q_j^{(d)} P_j^{(d)}\right)$$

where:

- $P_j^{(d)}$: random coordinate permutation — $O(d)$
- $Q_j^{(d)} = Q_{j,d-1} \cdot Q_{j,d-2} \cdots Q_{j,1}$: sweep of $d-1$ adjacent Givens rotations — $O(d)$

$$\begin{pmatrix} Q_{j,k}(x) \end{pmatrix}\_{k,k+1} = \begin{pmatrix} \cos\theta_j(k) & \sin\theta_j(k) \\\\ -\sin\theta_j(k) & \cos\theta_j(k) \end{pmatrix} \begin{pmatrix} x(k) \\\\ x(k+1) \end{pmatrix}$$

- $F^{(d)} = Z^{-1} \cdot T \cdot Z$: FFT block — $O(d \log d)$

$$T(k,l) = \frac{1}{\sqrt{d/2}} \exp\left(\frac{-2\pi i (k-1)(l-1)}{d/2}\right), \quad Z(x) = \begin{pmatrix} x(1)+ix(2) \\\\ x(3)+ix(4) \\\\ \vdots \end{pmatrix}$$

Total cost per vector: $O(d(M_1 + M_2 + \log d))$. With $M_1 + M_2 \sim \log_2 d$, the distribution of $\Theta$ is close to uniform on $O(d, \mathbb{R})$.

> **Implementation note**: The Givens sweep is sequential over $d-1$ pairs. Our Numba JIT implementation parallelizes across $N$ rows but not across pairs. For large $d$, the structured transform is ~5-8× slower than a dense orthogonal GEMM in Python. `DenseOrthogonal` is also implemented as a faster fallback.

### Step 3: Median-Split Tree `tree.py:build_tree()`

Construct $2^L$ boxes $\{B_\sigma\}$ via recursive coordinate-median splits:
1. Split on coordinate 1 at its median: 2 boxes
2. Split each box on coordinate 2: 4 boxes
3. Continue until each box has $\approx k$ points

Tree depth: $L$ defined by $k \cdot 2^L \leq N < k \cdot 2^{L+1}$

Leaf labels $\sigma = \sigma_1 \ldots \sigma_L$ with $\sigma_i \in \{+, -\}$ are stored as integer bitmasks.

Cost: $O(N \cdot L)$ using `argpartition` (selection, not full sort).

### Step 4: Candidate Set $V_i$ `tree.py:contact1()`

**Degree of contact** between boxes $B_\sigma$ and $B_\mu$:

$$\text{Con}(\sigma, \mu) = |\{i : 1 \leq i \leq L,\ \sigma_i \neq \mu_i\}|$$

This is the Hamming distance on the leaf label bitmasks.

For each $x_i \in B_\sigma$, define:

$$V_i = \{x \in B_\mu : \text{Con}(\sigma, \mu) \leq 1\}$$

i.e., the union of the home leaf and all $L$ leaves at Hamming distance 1. Total: $\approx k(L+1)$ points.

Contact-1 neighbors are computed by single bit flips: $\sigma \oplus 2^0, \sigma \oplus 2^1, \ldots, \sigma \oplus 2^{L-1}$.

### Step 5: Local Search `search.py:leaf_local_search()`

For each $x_i$, compute distances to all $\approx k(L+1)$ points in $V_i$ and find the $k$ nearest.

**Key optimization**: $V_i$ depends only on the leaf label $\sigma$, not on the individual point. All points in the same leaf share the same candidate set. Process by leaf block with a single GEMM, not per-point.

Block distance: $\|q - c\|^2 = \|q\|^2 + \|c\|^2 - 2q^\top c$

Cost: $O(N \cdot L \cdot k \cdot (d + \log k))$

### Step 6: Iteration `rann.py:fit()` loop + `merge.py:merge_suspects()`

Steps 2-5 are repeated $T$ times with fresh random rotations. After each iteration, merge new suspects with running table:
- Concatenate old and new $(N, k)$ tables $(N, 2k)$
- Deduplicate per row (column-scan for small $W$, set-based for large $W$)
- Select best $k$ unique candidates by distance

### Step 7: Supercharging `supercharging.py:supercharge()`

Depth-one search on the directed $k$-NN graph:

> For each $x_i$, denote by $A_i$ the list of suspects of all $x_{s(i,1)}, \ldots, x_{s(i,k)}$. $A_i$ contains roughly $k^2$ points. Find the $k$ nearest neighbors of $x_i$ in $A_i$.

This is a single hop on the suspect graph. Dramatically improves recall, especially at larger $k$.

Cost: $O(N \cdot k^2 \cdot (d + \log k))$

---

## Query: Finding $k$-NN for a New Point `rann.py:query()`

Given a new point $y \in \mathbb{R}^d$:

### For each iteration $j = 1, \ldots, T$:

1. **Transform**: Apply the stored $\Theta^{(j)}$ to get $y^{(j)} = \Theta^{(j)}(y_{\text{base}})$

   > Paper writes this compositionally: $y^{(2)} = \Theta^{(2)}(\Theta^{(1)}(y))$. Our implementation applies each iteration's transform independently to the base metric space, which is mathematically equivalent and avoids cumulative floating-point drift.

2. **Route through tree**: Walk the stored tree using median thresholds to find leaf $B_{\sigma(j)}^{(j)}$

   Implemented via `tree.py:find_leaves()`: vectorized level-by-level descent using stored thresholds.

3. **Gather candidates**: $V_{\sigma(j)}^{(j)}$ = contact-0 and contact-1 leaves, $\approx (L+1) \cdot k$ points

4. **Compute distances and find $k$ nearest** in $V_{\sigma(j)}^{(j)}$

### After all $T$ iterations:

5. **Union**: $A = \bigcup_{j=1}^{T} V_{\sigma(j)}^{(j)}$, containing $\approx T \cdot k \cdot (L+1)$ points

6. **Supercharge**: Expand using database's suspect table — for each of $y$'s $k$ suspects, look up their suspects. $\approx k^2$ candidates.

Query cost: $O(T \cdot (d \cdot \log d + k \cdot (d + \log k) \cdot \log N)) + O(k^2 \cdot (d + \log k))$

---

## Figures

### Approximate Nearest Neighbors on Artwork Embeddings
![Nearest Neighbors](plots/viz_neighbors.png)

### Recall vs Time Tradeoff
![All-Pairs Tradeoff](plots/bench_allpairs_tradeoff.png)

All plots are in `plots/` — see `plot_benchmarks.py` and `plot_experiments.py`.

---

## Performance Results

### All-Pairs k-NN Graph Construction (RANN's primary use case)

**Dataset**: 173,337 artwork style embeddings, $d = 768$, $k = 15$

RANN builds the full $k$-NN graph for **all** $N$ points in $O(TN \log N)$. Brute force requires $O(N^2 d)$.

| Method | recall@15 | dist_ratio | time (s) | speedup |
|--------|-----------|------------|----------|---------|
| brute-force (exact) | 1.0000 | 1.0000 | ~478 (est.) | 1.0x |
| RANN T=10, SC | 0.8090 | 1.0136 | 217.0 | **2.2x** |
| RANN T=10, no SC | 0.4599 | 1.0703 | 132.4 | **3.6x** |
| RANN T=1, SC | 0.1741 | 1.2251 | 95.0 | **5.0x** |
| RANN T=1, no SC | 0.0713 | 1.4005 | 13.9 | **34.4x** |

> Brute-force estimate extrapolated from exact k-NN on 2,000 probes (5.5s) × $N/2000$.
> At $d=768$, the curse of dimensionality limits single-iteration recall (~7%). With $T=10$ iterations, recall jumps to 46%. Supercharging pushes it to 81% at the cost of the $O(Nk^2 d)$ graph expansion step (~84s).
> The recall/speed tradeoff is tunable: $T=1$ gives 34x speedup at low recall; $T=10$+SC gives 2.2x at 81% recall.

### Metric Comparison (N=173K, d=768, k=15, T=10, SC)

The paper's algorithm is Euclidean, but we extend it to cosine and Mahalanobis by transforming the data before running RANN:
- **Cosine**: $L_2$-normalize each row; Euclidean ranking on the unit sphere equals cosine ranking ($\|x-y\|^2 = 2 - 2\cos(x,y)$ when $\|x\|=\|y\|=1$)
- **Mahalanobis**: Ledoit-Wolf shrinkage covariance; whiten $x \mapsto Wx$ where $W^TW = V^{-1}$; Euclidean in whitened space = Mahalanobis in original space

| Metric | recall@15 | dist_ratio | fit time (s) | notes |
|--------|-----------|------------|-------------|-------|
| Euclidean | 0.7915 | 1.0149 | 195.2 | baseline |
| Cosine | 0.7931 | 1.0146 | 190.0 | nearly identical to Euclidean |
| Mahalanobis | 0.3244 | 1.0461 | 177.7 | whitening hurts recall |

> **Cosine ≈ Euclidean**: The artwork embeddings have similar norms (mean ~15.1, std ~0.8), so normalizing barely changes the neighbor ranking. This is expected for embeddings from the same model.
>
> **Mahalanobis underperforms**: Whitening decorrelates and rescales all 768 dimensions equally by eigenvalue. This amplifies noise in low-variance directions, making the median splits less effective The supercharging step is also faster (37s vs 67s) because the whitened suspects are more spread out, leading to fewer unique candidates per expansion. At $d=768$, Mahalanobis is likely counterproductive unless the covariance structure is strongly non-spherical with a clear low-rank signal.

### Query Benchmark (N=173K, d=768, k=15, 500 queries)

RANN's query mode routes new points through the stored trees. For few-query scenarios, dedicated ANN indices (HNSW) are faster because brute-force GEMM at $N=173K$ is already fast.

| Method | recall@15 | dist_ratio | build (s) | query (s) |
|--------|-----------|------------|-----------|-----------|
| sklearn brute (exact) | 1.0000 | 1.0000 | 0.16 | 0.83 |
| HNSW (ef=200) | 0.9979 | 1.0003 | 32.49 | 0.16 |
| HNSW (ef=50) | 0.9767 | 1.0013 | 32.57 | 0.04 |
| RANN (T=10, SC) | 0.8325 | 1.0113 | 211.66 | 8.78 |

> RANN query is not designed to compete with HNSW on single queries. Its value is building the **complete** $k$-NN graph for all $N$ points simultaneously.

### Timing Table — Gaussian Experiment (N=30,720, T=10)

| d | k=15 iter / SC | k=30 iter / SC | k=60 iter / SC |
|---|----------------|----------------|----------------|
| 15 | 4.40 / 3.52 | 5.65 / 9.16 | 10.04 / 30.96 |
| 50 | 4.85 / 3.12 | 6.08 / 8.17 | 10.20 / 27.60 |
| 100 | 5.58 / 2.92 | 6.77 / 8.07 | 10.68 / 26.71 |
| 200 | 7.35 / 2.81 | 8.23 / 7.98 | 12.06 / 26.64 |

> Iteration time grows roughly linearly with $d$ (dominated by transform + GEMM). Supercharging grows quadratically with $k$ as expected from $O(Nk^2(d + \log k))$.

### Paper Reproduction (Experiment 2, N=122,880, 20 Gaussian trials)

*Figures saved to `plots/fig_k15.png`, `plots/fig_k60.png`, `plots/fig_timing.png`.*

Paper Experiment 2 timing (N=122,880, T=10):

| d | k=15 iter / SC | k=30 iter / SC | k=60 iter / SC |
|---|----------------|----------------|----------------|
| 15 | 21.09 / 7.28 | 26.53 / 24.78 | 46.86 / 62.16 |
| 50 | 22.49 / 6.62 | 27.22 / 22.74 | 48.12 / 61.39 |
| 100 | 25.05 / 7.09 | 29.79 / 24.51 | 48.47 / 61.29 |
| 200 | 43.44 / 24.71 | 46.81 / 61.29 | 63.27 / 152.48 |

## References

1. Jones P, Osipov A, Rokhlin V (2011) Randomized approximate nearest neighbors algorithm. *PNAS* 108:15679-15686.
2. Rokhlin V, Tygert M (2008) A fast randomized algorithm for overdetermined linear least-squares regression. *PNAS* 105:13212–13217.
3. Liberty E, Woolfe F, Martinsson PG, Rokhlin V, Tygert M (2007) Randomized algorithms for the low-rank approximation of matrices. *PNAS* 104:20167–20172.