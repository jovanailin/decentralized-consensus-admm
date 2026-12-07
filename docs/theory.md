# Theory notes: preconditioned ADMM for decentralized optimization

These notes summarise the theory behind the code: the consensus problem, hybrid ADMM over a hypergraph, its weighted
(preconditioned) version WHADMM, the linear convergence rate and the choice of the weights. They follow Ma and
Giannakis [1], Ma, Li and Giannakis [2] and the lecture notes of Jakovetić and Armacki [3]. The notation matches the
code in `src/consensus_admm`.

## 1. The problem

$N$ nodes are connected by a communication graph. Node $i$ holds a private convex function $f_i$, for example the
loss on its own data. The network wants

$$
\min_{x \in \mathbb{R}^{\ell}} \; f(x) = \sum_{i=1}^{N} f_i(x),
$$

but no node may send its data, or its $f_i$, to anyone. Nodes can only exchange vectors of length $\ell$ with their
neighbours.

**Consensus reformulation.** Give every node its own copy $x_i$ and force the copies to agree. The agreement is
written through *hyperedges*. A hyperedge $E_t \subseteq \{1, \dots, N\}$ is a group of nodes that can average their
copies, and it gets an auxiliary variable $z_t$:

$$
\min_{x_1, \dots, x_N,\; z_1, \dots, z_M} \; \sum_{i=1}^{N} f_i(x_i)
\qquad \text{s.t.} \qquad x_i = z_t \quad \text{for every } t \text{ and every } i \in E_t .
$$

If the hypergraph is connected, the constraints hold exactly when all $x_i$ are equal, so this problem has the same
solution as the original one. Three choices of hyperedges are used in the code:

| Hyperedges | Method | Who averages |
| --- | --- | --- |
| one hyperedge with all nodes | CADMM (centralized) | a server |
| one hyperedge per graph edge $\{i, j\}$ | DADMM (decentralized) | pairs of neighbours |
| one hyperedge per closed neighbourhood $\{i\} \cup \mathcal{N}_i$ | HADMM (hybrid) | every node with its neighbours |

**Matrix form.** Let $T = \sum_t |E_t|$ be the number of constraints. Stack them as $A x = B z$ with
$A \in \mathbb{R}^{T \times N}$ and $B \in \mathbb{R}^{T \times M}$ (times $I_\ell$, omitted here): the row of the
constraint $x_i = z_t$ has a 1 in column $i$ of $A$ and a 1 in column $t$ of $B$. Then

$$
A^\top A = D, \qquad B^\top B = E, \qquad A^\top B = C,
$$

where $D = \mathrm{diag}(d_i)$ counts the hyperedges of each node, $E = \mathrm{diag}(e_t)$ the nodes of each
hyperedge, and $C$ is the $N \times M$ incidence matrix. For $N = 5$ and the hyperedges $\{1, 2\}$, $\{2, 3, 4, 5\}$:

$$
A=\begin{bmatrix}1&0&0&0&0\\0&1&0&0&0\\0&1&0&0&0\\0&0&1&0&0\\0&0&0&1&0\\0&0&0&0&1\end{bmatrix},\quad
B=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\\0&1\\0&1\end{bmatrix},\quad
C=\begin{bmatrix}1&0\\1&1\\0&1\\0&1\\0&1\end{bmatrix}.
$$

## 2. Weights as a preconditioner

Give every constraint a weight $w_{it} > 0$ and collect the weights in a diagonal matrix $S$ with
$S^2 = \mathrm{diag}(w)$. The system $S A x = S B z$ has the same solutions as $A x = B z$, so the optimum does not
move. What changes is the geometry in which ADMM works, and with it the speed. With $\hat A = SA$, $\hat B = SB$,

$$
\hat D = \hat A^\top \hat A, \qquad \hat E = \hat B^\top \hat B, \qquad \hat C = \hat A^\top \hat B,
$$

$\hat C$ is the weighted incidence matrix ($\hat C_{it} = w_{it}$), $\hat D$ holds the weighted degrees
$d_i = \sum_t w_{it}$ and $\hat E$ the weighted hyperedge sizes $e_t = \sum_i w_{it}$.

## 3. The algorithm

The augmented Lagrangian of the scaled problem, with multipliers $\nu$ and penalty $\rho > 0$, is

$$
L_\rho(x, z, \nu) = f(x) + \nu^\top (\hat A x - \hat B z) + \frac{\rho}{2} \lVert \hat A x - \hat B z \rVert^2 .
$$

ADMM minimises it over $x$, then over $z$, then takes an ascent step in $\nu$:

$$
\begin{aligned}
x^{k+1} &= \arg\min_x \; f(x) + (\nu^k)^\top \hat A x + \tfrac{\rho}{2} \lVert \hat A x - \hat B z^k \rVert^2, \\
z^{k+1} &= \arg\min_z \; -(\nu^k)^\top \hat B z + \tfrac{\rho}{2} \lVert \hat A x^{k+1} - \hat B z \rVert^2
         = \hat E^{-1} \big( \hat C^\top x^{k+1} + \tfrac{1}{\rho} \hat B^\top \nu^k \big), \\
\nu^{k+1} &= \nu^k + \rho \, (\hat A x^{k+1} - \hat B z^{k+1}).
\end{aligned}
$$

**Eliminating $z$.** Multiply the last line by $\hat B^\top$ and insert the $z$-update:
$\hat B^\top \nu^{k+1} = \hat B^\top \nu^k + \rho\, \hat C^\top x^{k+1} - \rho\, \hat E z^{k+1} = 0$. So after the
first iteration (or from the start, if $\hat B^\top \nu^0 = 0$) the multipliers satisfy $\hat B^\top \nu^k = 0$ and
the $z$-update is a plain weighted average over each hyperedge,

$$
z^{k} = \hat E^{-1} \hat C^\top x^{k}, \qquad z_t^k = \frac{1}{e_t} \sum_{i \in E_t} w_{it} \, x_i^k .
$$

With the change of variable $y = \hat A^\top \nu$ (one vector per node) the iteration becomes

$$
\begin{aligned}
x^{k+1} &= \arg\min_x \; f(x) + \tfrac{\rho}{2}\, x^\top \hat D x
           + x^\top \big( y^k - \rho\, \hat C \hat E^{-1} \hat C^\top x^k \big), \\
y^{k+1} &= y^k + \rho \, \hat L \, x^{k+1},
\qquad \hat L = \hat D - \hat C \hat E^{-1} \hat C^\top .
\end{aligned}
$$

$\hat L$ is the (weighted) hypergraph Laplacian. It is symmetric, positive semidefinite, and $\hat L \mathbf 1 = 0$:
it measures disagreement. For pairwise hyperedges with unit weights it is half the usual graph Laplacian.

**What a node does.** With $v = \hat C \hat E^{-1} \hat C^\top x$, i.e. $v_i = \sum_{t \ni i} w_{it} z_t$,

$$
\begin{aligned}
x_i^{k+1} &= \arg\min_{w} \; f_i(w) + \tfrac{\rho\, d_i}{2} \lVert w \rVert^2 + w^\top ( y_i^k - \rho\, v_i^k ), \\
y_i^{k+1} &= y_i^k + \rho \, ( d_i \, x_i^{k+1} - v_i^{k+1} ).
\end{aligned}
$$

A node stores its model $x_i$ and one dual vector $y_i$. Communication is needed only to form $v_i$. For pairwise
hyperedges $v_i$ uses the neighbours' models: one round of messages. For closed neighbourhoods a node first collects
its neighbours' models to compute its own hyperedge average, then sends that average back: two rounds.

**Fixed point.** At a fixed point $\hat L x = 0$, so all $x_i$ equal some $w$, and the $x$-update gives
$\nabla f_i(w) + y_i = 0$. The dual update adds vectors in the range of $\hat L$, whose columns sum to zero, so
$\sum_i y_i = \sum_i y_i^0$. Starting from $y^0 = 0$ this gives $\sum_i \nabla f_i(w) = 0$: the common point is the
minimiser of $f$. This argument does not use a fixed $\hat L$, which is why the method tolerates links that come and
go, and it breaks when noise enters the dual update, because then $\sum_i y_i$ drifts.

## 4. Linear convergence

**Assumption.** There are positive definite matrices $M$ and $H$ such that $f - \tfrac12 \lVert \cdot \rVert_M^2$ and
$\tfrac12 \lVert \cdot \rVert_H^2 - f$ are convex. For twice differentiable $f$ this is $M \preceq \nabla^2 f(x)
\preceq H$. Write $\alpha = \lambda_{\min}(M)$ and $\beta = \lambda_{\max}(H)$: $f$ is $\alpha$-strongly convex with
a $\beta$-Lipschitz gradient. Here $f(x_1, \dots, x_N) = \sum_i f_i(x_i)$, so $\alpha$ is the smallest strong
convexity constant and $\beta$ the largest smoothness constant over the nodes.

**Full row rank.** If $A$ has full row rank (every node is in exactly one hyperedge, as in CADMM), the multipliers
converge linearly, $\lVert \nu^k - \nu^\star \rVert \le C \, r(\kappa)^k$, with

$$
r(\kappa) = \frac{\sqrt{\kappa}}{\sqrt{\kappa} + 1}, \qquad
\kappa = \frac{\lambda_{\max}(S A H^{-1} A^\top S^\top)}{\lambda_{\min}(S A M^{-1} A^\top S^\top)},
$$

for the best penalty. The rate is tight: some functions satisfying the assumption attain it [2].

**Rank deficient.** For rings, grids, trees and most other graphs $A$ does not have full row rank, the denominator
above is zero and $\kappa$ is undefined. The way out [2] is that the multipliers never leave the subspace
$\{\nu : \hat B^\top \nu = 0\}$, and on that subspace the dual function is still strongly convex. With a connected
hypergraph, the dual function is $\hat\beta$-smooth and $\hat\alpha$-strongly convex with

$$
\hat\beta = \frac{\lVert \hat A \rVert^2}{\alpha}, \qquad
\hat\alpha = \frac{\lambda_{\min>0}(\hat L)^2}{\beta \, \lambda_{\max}(\hat L)},
$$

where $\lambda_{\min>0}$ is the smallest nonzero eigenvalue and $\lVert \hat A \rVert^2 = \max_i d_i$. ADMM with
penalty $\rho$ then converges linearly with factor at most

$$
\delta(\rho) = \frac{1 + c(\rho)}{2}, \qquad
c(\rho) = \max\left\{ \frac{\rho \hat\beta - 1}{\rho \hat\beta + 1}, \; \frac{1 - \rho \hat\alpha}{1 + \rho \hat\alpha} \right\}.
$$

The bound is smallest at $\rho^\star = 1 / \sqrt{\hat\alpha \hat\beta}$, where

$$
\delta(\rho^\star) = \frac{\sqrt{\kappa_d}}{\sqrt{\kappa_d} + 1}, \qquad
\kappa_d = \frac{\hat\beta}{\hat\alpha}
= \frac{\beta}{\alpha} \cdot \frac{\lVert \hat A \rVert^2 \, \lambda_{\max}(\hat L)}{\lambda_{\min>0}(\hat L)^2} .
$$

Two things multiply in $\kappa_d$: the conditioning of the functions, $\beta / \alpha$, which the network cannot
change, and a factor that depends only on the weighted hypergraph. The smallest nonzero eigenvalue of $\hat L$ enters
squared, so a bottleneck in the network hurts twice.

**What the theorem does not say.** It is an upper bound on the factor, tight only when the whole network is one
hyperedge. It needs $\alpha > 0$, so it says nothing about the lasso or about logistic regression without an $\ell_2$
term. It assumes exact local minimisations, fixed links and noise-free messages.

**Exact factor for quadratics.** If $f_i(w) = \tfrac12 w^\top P_i w - q_i^\top w$, the iteration is linear in
$(x, y)$:

$$
\begin{bmatrix} x^{k+1} \\ y^{k+1} \end{bmatrix}
= \begin{bmatrix} K \rho (\hat D - 2 \hat L) & -K \\ \rho \hat L & I \end{bmatrix}
\begin{bmatrix} x^{k} \\ y^{k} \end{bmatrix} + \text{const},
\qquad K = (P + \rho \hat D)^{-1},
$$

written here with the dual step first, as in the code. Its eigenvalue 1 belongs to directions that change
$\sum_i y_i$ and are never excited. The largest modulus of the other eigenvalues is the exact asymptotic factor.
`theory.exact_factor` computes it, and the experiments compare it with the bound and with the slope measured on the
error curve.

## 5. Choosing the weights

The rate depends on $S$, and $S$ is free. Choosing it well is diagonal preconditioning of the constraint system.

**Case I, full row rank.** Minimise $\kappa$ over positive diagonal $S$. With $M = \alpha I$, $H = \beta I$ this is
the condition number of $S A A^\top S$.

**Case II, rank deficient.** Minimising $\kappa_d$ directly is awkward: it is neither convex nor smooth in the
weights. Two surrogates:

- *Approach I.* Replace $\lambda_{\min}$ by $\lambda_{\min>0}$ in $\kappa$. A heuristic without a rate guarantee.
- *Approach II.* Let $G = A A^\top + B B^\top$. It is positive semidefinite with rank $M + N - 1$, and its
  eigenvalues interlace those of the Laplacian $L = D - C E^{-1} C^\top$:

$$
\lambda_i(G) \ge \lambda_i(L) \ge \lambda_{i+M}(G), \qquad i = 1, \dots, N - 1 .
$$

  Hence $\lambda_{\max}(G) \ge \lambda_{\max}(L)$ and $\lambda_{\min>0}(L) \ge \lambda_{\min>0}(G)$, so the condition
  number of $G$ bounds that of $L$ from above. Since $S G S = \hat A \hat A^\top + \hat B \hat B^\top$, one minimises

$$
\min_{S} \; \frac{\lambda_{\max}(S G S)}{\lambda_{\min>0}(S G S)} .
$$

**How the code solves it.** `precondition.optimise_weights` runs subgradient descent on $\theta = \log w$. For a
simple eigenvalue $\lambda$ of $S G S$ with unit eigenvector $u$, $\partial \lambda / \partial \theta_t = \lambda
u_t^2$, so a subgradient of $\log \lambda_{\max} - \log \lambda_{\min>0}$ is $u_{\max}^2 - u_{\min}^2$ (entrywise).
The code also offers a second objective, the condition number of $\hat L$ itself, using
$\partial \lambda / \partial w_{it} = (u_i - z_t)^2$ with $z = \hat E^{-1} \hat C^\top u$. The weights are computed
once, before the iterations start, by someone who knows the whole topology.

## References

1. M. Ma and G. B. Giannakis, "Preconditioning ADMM for fast decentralized optimization," *Proc. IEEE ICASSP*,
   pp. 3142-3146, 2020.
2. M. Ma, B. Li and G. B. Giannakis, "Tight linear convergence rate of ADMM for decentralized optimization,"
   arXiv:1905.10456, 2019.
3. D. Jakovetić and A. Armacki, *Distributed Optimization with Applications*, University of Novi Sad, Faculty of
   Sciences, 2020.
4. S. Boyd, N. Parikh, E. Chu, B. Peleato and J. Eckstein, "Distributed optimization and statistical learning via
   the alternating direction method of multipliers," *Foundations and Trends in Machine Learning*, 3(1), 1-122, 2011.
