"""Decentralized consensus ADMM in NumPy.

Modules
-------
graphs        communication graphs, mixing matrices, spectral quantities
hypergraph    hyperedges, constraint matrices, the hypergraph Laplacian
precondition  edge weights that minimise a condition number (WHADMM)
problems      local objectives: ridge, lasso, logistic regression, averaging
centralized   reference solvers on the pooled data
admm          CADMM, DADMM, HADMM, WDADMM and WHADMM
gradient      DGD and EXTRA
theory        convergence bound and exact linear factor
data          California housing and breast cancer Wisconsin
partition     IID and non-IID splits across nodes
scenarios     the learning scenarios and parameter tuning
experiments   every experiment in the report
"""

from .admm import hypergraph_admm, run_admm
from .gradient import dgd, extra
from .history import Run, empirical_rate
from .problems import ConsensusProblem, averaging_problem, lasso_problem, logistic_problem, ridge_problem

__all__ = [
    "ConsensusProblem", "Run", "averaging_problem", "dgd", "empirical_rate", "extra", "hypergraph_admm",
    "lasso_problem", "logistic_problem", "ridge_problem", "run_admm",
]
__version__ = "1.0.0"
