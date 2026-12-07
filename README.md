# Decentralized consensus ADMM: one model, no shared data

A project for the course Distributed Optimization with Applications at the Faculty of Sciences, University of Novi
Sad, by Jovana Ilin, Sonja Rabrenović and Dunja Tomašević.

Several parties each hold a private dataset: hospitals, regional agencies, sensors. They want the model they would
get by pooling the data, but no party may send its data to anyone. They are connected by a communication graph and
may only exchange model parameters with their neighbours.

The project studies one family of algorithms for this, consensus ADMM, and in particular the weighted hybrid variant
**WHADMM** of Ma and Giannakis [1], which chooses edge weights of the network to speed up convergence. It contains:

- a NumPy package, `consensus_admm`, with five ADMM variants, two gradient baselines and centralized reference
  solvers, over any communication graph,
- three distributed learning problems: ridge regression, logistic regression and the lasso,
- two public datasets, split across nodes in IID and non-IID ways,
- experiments on convergence, the penalty parameter, topology, heterogeneity, network size, failures and predictive
  quality, and a check of the theoretical convergence rate against the measured one,
- 201 tests.

For a guided tour, open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb). The theory is written up in
[docs/theory.md](docs/theory.md), all result tables are in [reports/results.md](reports/results.md).

| Method | Idea | Communication per iteration |
| --- | --- | --- |
| Centralized | all data in one place: normal equations, Newton, FISTA | (not allowed, the reference) |
| DGD | average with the neighbours, then a local gradient step | 1 round |
| EXTRA [6] | DGD with a correction that removes its bias | 1 round |
| CADMM | consensus ADMM with one global average | 2 rounds, needs a server |
| DADMM [5] | ADMM with one consensus constraint per link | 1 round |
| HADMM | ADMM where every node averages with its whole neighbourhood | 2 rounds |
| WDADMM, WHADMM [1] | the two above with optimised edge weights | 1 and 2 rounds |

A round is one broadcast of a vector of model size by every node to its neighbours.

## The data

**California housing** [7]: 20,640 census block groups from the 1990 census, 8 numeric features (median income,
house age, rooms, bedrooms, population, occupancy, latitude, longitude). The target is the median house value in
units of $100,000. scikit-learn downloads it on first use. 80% of the rows (16,512) are for training and 20% (4,128)
for testing.

**Breast cancer Wisconsin (diagnostic)** [8]: 569 tumours, 30 features computed from an image of a cell sample,
labelled malignant (212) or benign (357). It ships with scikit-learn. A stratified 70/30 split gives 398 training and
171 test rows.

Features are standardised with the training mean and standard deviation. The regression target is centred, the
classification data get a constant column for the intercept.

**The scenarios**

- *Housing agencies.* k-means on latitude and longitude cuts California into 10 regions. Each region is a node that
  holds only its own block groups (375 to 5,710 rows) and is linked to the 3 nearest regional centres (18 links).
  The nodes fit one ridge regression, and, with 44 quadratic features, one lasso.
- *Hospitals.* 8 hospitals in two groups of 4, fully connected inside a group, with one link between the groups (13
  links). The training rows are dealt out with a Dirichlet(0.3) label skew, so the case mix differs: two hospitals
  have no malignant case at all, one has 30 malignant and 1 benign. The nodes fit one logistic regression.

![The two scenarios](reports/figures/scenarios.png)

Besides these splits the experiments use an IID split, a split sorted by the target, and Dirichlet splits with other
concentrations.

## The maths

### Problem

Node $i$ of $N$ holds a private convex function $f_i$. The network solves

```math
\min_{w \in \mathbb{R}^p} \; F(w) = \sum_{i=1}^{N} f_i(w).
```

The three problems, with $n$ the total number of training rows and $(X_i, y_i)$ the rows of node $i$:

```math
\begin{aligned}
\text{ridge:} \quad & f_i(w) = \tfrac{1}{2n} \lVert X_i w - y_i \rVert^2 + \tfrac{\mu}{2N} \lVert w \rVert^2 \\
\text{logistic:} \quad & f_i(w) = \tfrac{1}{n} \textstyle\sum_{j \in i} \log\left(1 + e^{-y_j x_j^\top w}\right) + \tfrac{\mu}{2N} \lVert w \rVert^2 \\
\text{lasso:} \quad & f_i(w) = \tfrac{1}{2n} \lVert X_i w - y_i \rVert^2 + \tfrac{\lambda}{N} \lVert w \rVert_1
\end{aligned}
```

The scaling makes $F$ exactly the objective of the pooled data, whatever the sizes of the nodes, so the centralized
solution $w^\star$ is the target every distributed method is measured against.

### Consensus over hyperedges

Every node gets its own copy $x_i$. Agreement is imposed through hyperedges: a hyperedge $E_t$ is a group of nodes
with an auxiliary variable $z_t$, and the constraints are $x_i = z_t$ for every $i \in E_t$, in matrix form
$Ax = Bz$. The choice of hyperedges gives the algorithm: all nodes in one hyperedge (CADMM), one hyperedge per link
(DADMM), or one hyperedge per closed neighbourhood $\{i\} \cup \mathcal{N}_i$ (HADMM).

WHADMM gives every constraint a positive weight, $SAx = SBz$ with $S^2 = \mathrm{diag}(w_{it})$. The solutions do
not change, the speed does. The weights enter through the degrees $d_i = \sum_t w_{it}$ and the hyperedge sizes
$e_t = \sum_i w_{it}$.

### Augmented Lagrangian and the updates

```math
L_\rho(x, z, \nu) = \sum_i f_i(x_i) + \nu^\top (SAx - SBz) + \frac{\rho}{2} \lVert SAx - SBz \rVert^2
```

ADMM minimises $L_\rho$ over $x$, then over $z$, then takes a gradient ascent step in $\nu$. The $z$-step turns out
to be a weighted average over each hyperedge, and $z$ and $\nu$ can be eliminated (derivation in
[docs/theory.md](docs/theory.md)). What remains per node is a model $x_i$ and a dual vector $y_i$:

```math
\begin{aligned}
z_t &= \frac{1}{e_t} \sum_{i \in E_t} w_{it} \, x_i, \qquad v_i = \sum_{t \ni i} w_{it} \, z_t
  && \text{(communication)} \\
y_i &\leftarrow y_i + \rho \, (d_i x_i - v_i) && \text{(dual ascent)} \\
x_i &\leftarrow \arg\min_{w} \; f_i(w) + \frac{\rho \, d_i}{2} \lVert w \rVert^2 + w^\top (y_i - \rho \, v_i)
  && \text{(local solve)}
\end{aligned}
```

In matrix form the dual step is $y \leftarrow y + \rho \hat{L} x$ with the hypergraph Laplacian
$\hat{L} = \hat{D} - \hat{C} \hat{E}^{-1} \hat{C}^\top$, where $\hat{C}$ is the weighted incidence matrix. The local
solve is

- ridge: one linear system with the matrix $\tfrac1n X_i^\top X_i + (\tfrac{\mu}{N} + \rho d_i) I$,
- logistic: a few Newton steps, warm-started at the previous model,
- lasso: a small $\ell_1$ problem solved by accelerated proximal gradient with the soft-thresholding operator
  $S_t(u) = \mathrm{sign}(u) \max(|u| - t, 0)$, finished by an exact solve once the signs have settled.

At a fixed point all $x_i$ are equal and $\nabla f_i(x_i) + y_i = 0$. Since $\sum_i y_i$ never changes and starts at
zero, the common point satisfies $\sum_i \nabla f_i = 0$: it is $w^\star$.

### The weights

WHADMM picks the weights that minimise the condition number (over nonzero eigenvalues) of $SGS$ with
$G = AA^\top + BB^\top$. The eigenvalues of $G$ interlace those of the Laplacian, so this bounds the Laplacian's
condition number from above [1]. The package solves it by subgradient descent on the log-weights. It also offers a
second objective, the condition number of $\hat{L}$ itself.

### Convergence

Assume every $f_i$ is $\alpha$-strongly convex with a $\beta$-Lipschitz gradient and the hypergraph is connected.
Then ADMM with penalty $\rho$ converges linearly, with a factor per iteration of at most [2, Theorems 1 and 2]

```math
\delta(\rho) = \frac{1 + c}{2}, \qquad
c = \max\left\{ \frac{\rho \hat\beta - 1}{\rho \hat\beta + 1}, \; \frac{1 - \rho \hat\alpha}{1 + \rho \hat\alpha} \right\}, \qquad
\hat\beta = \frac{\max_i d_i}{\alpha}, \qquad
\hat\alpha = \frac{\lambda_{\min>0}(\hat L)^2}{\beta \, \lambda_{\max}(\hat L)} .
```

The best penalty for the bound is $\rho^\star = 1 / \sqrt{\hat\alpha \hat\beta}$, which gives

```math
\delta(\rho^\star) = \frac{\sqrt{\kappa_d}}{\sqrt{\kappa_d} + 1}, \qquad
\kappa_d = \frac{\beta}{\alpha} \cdot \frac{\max_i d_i \; \lambda_{\max}(\hat L)}{\lambda_{\min>0}(\hat L)^2} .
```

The bound is tight when the whole network is one hyperedge. For quadratic $f_i$ the iteration is linear and its
exact factor is a spectral radius, which `theory.exact_factor` computes.

## How the methods are compared

- **Error**: the root mean square over the nodes of $\lVert x_i - w^\star \rVert$, divided by
  $\lVert w^\star \rVert$: the distance of the local models to the centralized solution. **Consensus error**: the
  same with the network average in place of $w^\star$.
- "Rounds to 1e-6" is the first round after which the error stays below $10^{-6}$ ($10^{-4}$ for the lasso).
- Every method runs with its best parameter from a logarithmic grid: $\rho$ for ADMM, the step size for DGD and
  EXTRA. Comparing methods at one shared $\rho$ mostly measures how well that $\rho$ suits each of them.
- All methods start from zero. Regularisation: $\mu = 0.01$ for ridge and logistic, $\lambda = 0.01$ for the lasso.
- The test sets are used only for the final predictive metrics.

## Results

### The method reaches the centralized model

**Ridge regression, 10 housing agencies** (centralized test RMSE 0.7071, R² 0.635)

| Method | Iterations to 1e-6 | Rounds to 1e-6 | Factor per iteration | Error after 600 iterations |
| --- | --- | --- | --- | --- |
| DGD | not reached | not reached | | 4.0e-02 |
| EXTRA | 2,086 | 2,086 | 0.994 | 7.7e-03 |
| CADMM (needs a server) | 106 | 212 | 0.895 | 2.0e-15 |
| DADMM | 367 | 367 | 0.967 | 2.3e-09 |
| HADMM | 215 | 430 | 0.951 | 2.2e-14 |
| WHADMM | 152 | 304 | 0.929 | 2.6e-13 |

![Convergence on the housing ridge problem](reports/figures/convergence_ridge.png)

**Logistic regression, 8 hospitals** (centralized test accuracy 0.977, AUC 0.988)

| Method | Iterations to 1e-6 | Rounds to 1e-6 | Error after 400 iterations |
| --- | --- | --- | --- |
| DGD | not reached | not reached | 7.9e-02 |
| EXTRA | 4,022 | 4,022 | 6.5e-02 |
| CADMM (needs a server) | 70 | 140 | 5.6e-10 |
| DADMM | 207 | 207 | 5.3e-10 |
| HADMM | 127 | 254 | 2.0e-10 |
| WHADMM | 99 | 198 | 3.2e-10 |

![Convergence on the hospital logistic problem](reports/figures/convergence_logistic.png)

**Lasso, 10 housing agencies, 44 features** (centralized test RMSE 0.698, 24 nonzero coefficients)

| Method | Iterations to 1e-4 | Rounds to 1e-4 | Error after 800 iterations | Nodes end with the centralized support |
| --- | --- | --- | --- | --- |
| Proximal DGD | not reached | not reached | 4.0e-01 | no |
| CADMM (needs a server) | 190 | 380 | 1.6e-12 | yes |
| DADMM | 373 | 373 | 3.3e-07 | yes |
| HADMM | 247 | 494 | 1.8e-09 | yes |
| WHADMM | 216 | 432 | 1.3e-10 | yes |

![Convergence on the lasso problem](reports/figures/convergence_lasso.png)

- All ADMM variants converge linearly to the centralized solution on all three problems, on non-IID data.
- DGD with a constant step stops at a relative error of 4% to 40%. EXTRA is exact but needs 6 to 20 times more
  rounds than ADMM: both problems are badly conditioned, and a local gradient step does nothing about that, while
  the local solve of ADMM does.
- **Iterations and rounds rank the ADMM variants differently.** WHADMM needs 2.1 to 2.4 times fewer iterations than
  DADMM on ridge and logistic regression. But an iteration of HADMM or WHADMM costs two rounds: a node first collects
  its neighbours' models, then sends its neighbourhood average back. In rounds, plain HADMM is slower than DADMM on
  all three problems. WHADMM is 17% cheaper than DADMM on ridge, 4% cheaper on logistic regression, and 16% more
  expensive on the lasso.

### Predictive quality

Test metric of the **worst node's model** after a communication budget:

| Problem, metric | Each node alone, mean (worst) | Method | 10 rounds | 50 rounds | 200 rounds | Centralized |
| --- | --- | --- | --- | --- | --- | --- |
| Housing ridge, RMSE | 0.881 (1.209) | DGD | 0.927 | 0.763 | 0.721 | 0.7071 |
| | | EXTRA | 0.854 | 0.750 | 0.713 | |
| | | DADMM | 0.755 | 0.710 | 0.7071 | |
| | | WHADMM | 0.779 | 0.710 | 0.7071 | |
| Hospitals logistic, accuracy | 0.936 (0.906) | DGD | 0.942 | 0.965 | 0.977 | 0.977 |
| | | EXTRA | 0.953 | 0.982 | 0.977 | |
| | | DADMM | 0.971 | 0.977 | 0.977 | |
| | | WHADMM | 0.971 | 0.977 | 0.977 | |
| Housing lasso, RMSE | 1.293 (1.751) | Proximal DGD | 1.081 | 0.939 | 0.788 | 0.698 |
| | | DADMM | 0.862 | 0.702 | 0.698 | |
| | | WHADMM | 0.840 | 0.704 | 0.698 | |

![Test metric of the worst node against communication](reports/figures/predictive.png)

After 50 rounds every node of the ADMM runs predicts within 0.006 RMSE of the centralized model, and after 200
rounds the difference is in the fourth decimal or beyond. Predictive quality saturates long before the parameters
reach 1e-6.

### IID against non-IID data

| Problem | Split | DGD error | DADMM rounds | WHADMM rounds | Node alone, mean (worst) | Shared model |
| --- | --- | --- | --- | --- | --- | --- |
| Housing ridge (RMSE) | IID | 0.039 | 405 | 360 | 0.699 (0.716) | 0.707 |
| | by region | 0.040 | 367 | 304 | 0.881 (1.209) | 0.707 |
| | sorted by house value | 0.048 | 363 | 322 | 0.942 (1.377) | 0.707 |
| Hospitals logistic (accuracy) | IID | 0.078 | 200 | 178 | 0.944 (0.889) | 0.977 |
| | Dirichlet 1.0 | 0.091 | 197 | 174 | 0.937 (0.877) | 0.977 |
| | Dirichlet 0.3 | 0.107 | 207 | 198 | 0.936 (0.906) | 0.977 |
| | Dirichlet 0.1 | 0.182 | 203 | 244 | 0.853 (0.655) | 0.977 |

![IID against non-IID splits](reports/figures/heterogeneity.png)

- ADMM reaches the centralized model on every split. DADMM needs about the same number of rounds on all of them
  (363 to 405 for housing, 197 to 207 for the hospitals). WHADMM varies more (174 to 244 for the hospitals). The
  bias of DGD grows with the skew.
- Collaboration pays exactly where the data are heterogeneous. With an IID split of the housing data, 1,651 rows are
  enough for 8 coefficients and a node alone is as good as the shared model (0.699 against 0.707). Split by region, a
  node alone has a test RMSE of 0.881 on average and 1.209 in the worst case. With the most skewed hospital split,
  one hospital alone reaches 65.5% accuracy against 97.7% for the shared model.

### The penalty parameter

![Rounds to converge against the penalty](reports/figures/rho_sweep.png)

The number of rounds is V-shaped in $\rho$ and grows roughly in proportion to the distance from the best value on
either side. Being off by a factor of 10 costs about 10 times more communication, which is far more than the
difference between any two ADMM variants. The best $\rho$ differs by method (0.046 for DADMM, 0.015 for WHADMM on
housing) and by problem (0.002 to 0.006 for the hospitals).

### Topology

Ridge on an IID split of the housing data over eight graphs with 16 nodes, rounds to 1e-6 with the best $\rho$:

| Graph | Links | Spectral gap | cond(L), DADMM | cond(L), WHADMM | EXTRA | DADMM | HADMM | WHADMM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| path | 15 | 0.013 | 103 | 25.8 | 1,668 | 684 | 848 | 734 |
| ring | 16 | 0.051 | 26.3 | 7.1 | 2,010 | 434 | 574 | 520 |
| two clusters | 57 | 0.023 | 48.0 | 9.0 | 2,009 | 600 | 664 | 368 |
| grid 4x4 | 24 | 0.131 | 11.7 | 3.2 | 1,674 | 272 | 352 | 356 |
| random geometric | 38 | 0.093 | 17.0 | 3.7 | 2,011 | 479 | 592 | 434 |
| Erdős–Rényi, p = 0.3 | 37 | 0.115 | 13.2 | 2.9 | 2,011 | 452 | 546 | 382 |
| star | 15 | 0.062 | 16.0 | 5.1 | 1,427 | 262 | 378 | 374 |
| complete | 120 | 1.000 | 1.0 | 1.0 | 2,011 | 182 | 270 | 270 |

![Topology](reports/figures/topology.png)

- For ADMM, better connected graphs need fewer rounds: 684 on a path, 182 on a complete graph for DADMM.
- The weights help where the graph is irregular or has a bottleneck. On two clusters joined by one link WHADMM needs
  368 rounds against 600 for DADMM, and it also wins on the random geometric and the Erdős–Rényi graph. On regular
  graphs (ring, grid, complete) and on the star there is little for the weights to repair, the second round per
  iteration is not paid back, and DADMM is cheapest.
- EXTRA needs 1,400 to 2,000 rounds whatever the graph. Its speed here is limited by the conditioning of the loss,
  not by the network.

On four small graphs with a synthetic averaging problem (each node holds a vector, the network computes a weighted
mean), the same pattern shows per iteration: with the best $\rho$ for each method, WHADMM needs 25, 39, 43 and 60
iterations on a star, a lollipop and two clusters with a bridge of 2 and of 4 nodes, against 31, 84, 121 and 141 for
DADMM. On the last graph the optimised weights cut the condition number of the Laplacian from 27.3 to 12.6.

![Weighted averaging on four graphs](reports/figures/synthetic_graphs.png)

### Number of nodes

| Graph | 4 nodes | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- |
| ring, DADMM | 130 | 250 | 490 | 974 | 1,993 |
| ring, WHADMM | 192 | 310 | 520 | 958 | 1,900 |
| random geometric, DADMM | 183 | 149 | 363 | 552 | 592 |
| random geometric, WHADMM | 210 | 246 | 368 | 502 | 594 |

![Rounds against the number of nodes](reports/figures/scaling_nodes.png)

On a ring the rounds double when the nodes double: information has to travel around the ring. On random geometric
graphs, whose diameter grows slowly, going from 16 to 64 nodes costs 1.6 times more rounds.

### Lost links and noisy messages

![Robustness](reports/figures/robustness.png)

- **A link fails for good.** Removing the most important link of the housing network (algebraic connectivity 0.253
  to 0.190) at iteration 60 slows the methods down (DADMM 367 to 480 rounds, WHADMM 304 to 316) and does not change
  the limit.
- **Links fail at random.** With every link down with probability $p$ in every iteration, DADMM and HADMM still
  converge to the centralized solution for all $p$ up to 0.5 (DADMM: 367 rounds at $p = 0$, 708 at $p = 0.5$), given
  one rule: a node that is cut off completely in an iteration keeps its model. Without that rule DADMM diverges.
  WHADMM converges up to $p = 0.3$ and **diverges in all 10 runs at $p = 0.4$ and $0.5$**: its weights were
  optimised for the intact graph, and when the heavy links are missing the remaining penalty on a node is too weak.
- **Noisy messages.** With Gaussian noise on every received vector, ADMM first converges and then drifts away: with
  $\sigma = 10^{-3}$ the error of DADMM bottoms out at 0.010 and is back at 0.100 after 2,000 rounds. The noise
  enters the dual update, $\sum_i y_i$ performs a random walk, and the fixed point moves with it. DGD has no such
  memory and stays at its usual error of 0.034.

### The convergence rate: bound, exact value, measurement

| Problem | Method | $\kappa_d$ | Bound | Exact factor at the $\rho$ of the bound | Best $\rho$: exact | Best $\rho$: measured |
| --- | --- | --- | --- | --- | --- | --- |
| Averaging on a star, 8 nodes | CADMM | 1.69 | 0.5655 | 0.5642 | 0.5192 | 0.5176 |
| ($\alpha$ = 1.77, $\beta$ = 2.99) | DADMM | 190 | 0.9323 | 0.6888 | 0.5840 | 0.5841 |
| | WHADMM | 19.1 | 0.8138 | 0.6564 | 0.5556 | 0.5489 |
| Housing ridge, 10 regions | CADMM | 1,128 | 0.9711 | 0.9369 | 0.8992 | 0.8876 |
| ($\alpha$ = 0.0010, $\beta$ = 1.16) | DADMM | 1.1e+06 | 0.9990 | 0.9929 | 0.9710 | 0.9709 |
| | WHADMM | 45,778 | 0.9953 | 0.9530 | 0.9327 | 0.9344 |

![Bound, exact factor and measured factor against the penalty](reports/figures/rate_theory.png)

- The exact factor never exceeds the bound, for any method and any $\rho$ on the grid.
- The measured slope of the error curve agrees with the spectral radius of the iteration matrix to within about
  0.01.
- The bound is nearly attained by CADMM on the averaging problem (0.5642 against 0.5655), the single-hyperedge case
  in which it is known to be tight. For the decentralized variants it is loose: on the housing problem it promises
  0.9990 per iteration for DADMM, the method achieves 0.9710. In iterations to gain one digit that is 2,300 promised
  against 78 achieved.
- The bound ranks the methods correctly (CADMM, then WHADMM, then DADMM), and the $\rho$ that minimises it is within
  a factor of about 4 of the best $\rho$ in every case. As a recipe for choosing $\rho$ it is usable, as a
  prediction of speed it is not.

## Limitations

- Everything is simulated in one process. Rounds are counted, not measured: there is no latency, no asynchrony, and
  all nodes update in lockstep.
- The weights of WHADMM are computed before the run by someone who knows the whole topology, and the weight
  optimisation is a subgradient method without a guarantee of reaching the optimum. $\rho$ is tuned on a grid using
  the centralized solution, which a real deployment would not have.
- Features are standardised with pooled means and standard deviations. In a real network the nodes would have to
  agree on these first, for example by one run of average consensus.
- The local problems are solved (almost) exactly in every iteration. Cheaper inexact solves are not studied.
- The convergence theory needs strong convexity. The lasso results are empirical.
- Exchanging model parameters instead of data is not a privacy guarantee. Parameters and dual variables can leak
  information about the local data, and nothing here uses differential privacy or secure aggregation.
- The models are linear. Each dataset is used with one seed and one train/test split, and the hospital data have 569
  rows, so differences of a few rounds between two methods should not be read closely.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                                   # 201 tests, under a minute
python -m consensus_admm.experiments     # all experiments, about 5 minutes; rewrites reports/
python -m consensus_admm.experiments --only topology rate
jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
```

A minimal example:

```python
from consensus_admm import graphs, partition, ridge_problem, run_admm
from consensus_admm.data import load_california

data = load_california()
parts = partition.iid(data.n_train, 8)                      # which rows each node holds
problem = ridge_problem(data.X_train, data.y_train, parts, l2=1e-2)
run = run_admm("WHADMM", problem, graphs.ring(8), rho=0.03, n_iter=300)

print(run.error[-1])            # 1.4e-11: distance of the local models to the centralized solution
print(run.rounds_to(1e-6))      # 334 communication rounds
```

## Layout

```
src/consensus_admm/
    graphs.py         ring, grid, star, random geometric, Erdős–Rényi, ...; Metropolis weights, spectral gap
    hypergraph.py     hyperedges, the matrices A, B, C, the hypergraph Laplacian
    precondition.py   edge weights that minimise a condition number
    problems.py       local objectives and their ADMM primal steps
    centralized.py    normal equations, Newton, FISTA, gradient descent on the pooled problem
    admm.py           CADMM, DADMM, WDADMM, HADMM, WHADMM; link failures and noise
    gradient.py       DGD and EXTRA
    theory.py         the convergence bound and the exact factor for quadratics
    data.py           the two datasets
    partition.py      IID, Dirichlet, sorted, geographic and quantity-skew splits
    scenarios.py      the housing, hospital and lasso scenarios; parameter tuning
    experiments.py    every experiment; writes reports/
    report.py         results.json -> results.md
    history.py, metrics.py, plots.py
tests/                201 tests
notebooks/            walkthrough.ipynb, executed
reports/              results.md, results.json, figures/
docs/theory.md        the theory behind the code
```

## Authors

Jovana Ilin, Sonja Rabrenović and Dunja Tomašević, Department of Mathematics and Informatics, Faculty of Sciences,
University of Novi Sad, 2026. Supervised by Dušan Jakovetić and Davor Kumozec.

## References

1. M. Ma and G. B. Giannakis, "Preconditioning ADMM for fast decentralized optimization," *Proc. IEEE ICASSP*,
   pp. 3142-3146, 2020.
2. M. Ma, B. Li and G. B. Giannakis, "Tight linear convergence rate of ADMM for decentralized optimization,"
   [arXiv:1905.10456](https://arxiv.org/abs/1905.10456), 2019.
3. D. Jakovetić and A. Armacki, *Distributed Optimization with Applications*, University of Novi Sad, Faculty of
   Sciences, 2020.
4. S. Boyd, N. Parikh, E. Chu, B. Peleato and J. Eckstein, "Distributed optimization and statistical learning via
   the alternating direction method of multipliers," *Foundations and Trends in Machine Learning*, 3(1), pp. 1-122,
   2011.
5. W. Shi, Q. Ling, K. Yuan, G. Wu and W. Yin, "On the linear convergence of the ADMM in decentralized consensus
   optimization," *IEEE Transactions on Signal Processing*, 62(7), pp. 1750-1761, 2014.
6. W. Shi, Q. Ling, G. Wu and W. Yin, "EXTRA: an exact first-order algorithm for decentralized consensus
   optimization," *SIAM Journal on Optimization*, 25(2), pp. 944-966, 2015.
7. R. K. Pace and R. Barry, "Sparse spatial autoregressions," *Statistics & Probability Letters*, 33(3),
   pp. 291-297, 1997. Data from the StatLib repository, loaded with `sklearn.datasets.fetch_california_housing`.
8. W. Wolberg, O. Mangasarian, N. Street and W. Street, "Breast Cancer Wisconsin (Diagnostic)," UCI Machine Learning
   Repository, 1993, [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B), CC BY 4.0. Loaded with
   `sklearn.datasets.load_breast_cancer`.
