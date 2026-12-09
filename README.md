# Decentralized consensus ADMM: one model, no shared data

By Jovana Ilin, Sonja Rabrenović and Dunja Tomašević. Thanks to Dušan Jakovetić and Davor Kumozec, who supervised the work.

Several parties each hold a private dataset and want the model they would get by pooling the data, but they may
only exchange model parameters with their neighbours in a communication graph. We study consensus ADMM for this, in
particular the weighted hybrid variant WHADMM of Ma and Giannakis, and compare it with DGD and EXTRA on distributed
ridge, logistic and lasso regression. Everything is in the NumPy package `consensus_admm`.

- Blog post: [Decentralized ADMM: train one model without sharing data](https://jovanailin.github.io/posts/research/04-distributed-admm/)
- Guided tour: [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb)
- Theory: [`docs/theory.md`](docs/theory.md). All result tables: [`reports/results.md`](reports/results.md)

## Main findings

- All ADMM variants converge linearly to the centralized solution on all three problems, on non-IID data. DGD with
  a constant step stops at a relative error of 4% to 40%. EXTRA is exact but needs 6 to 20 times more rounds
  than ADMM.
- Iterations and rounds rank the ADMM variants differently. WHADMM needs 2.1 to 2.4 times fewer iterations than
  DADMM on ridge and logistic regression, but each iteration costs two rounds. In rounds it is 17% cheaper than
  DADMM on ridge, 4% cheaper on logistic regression and 16% more expensive on the lasso.
- The penalty parameter matters more than the variant: being off by a factor of 10 costs about 10 times more
  communication.
- Collaboration pays where the data are heterogeneous. With the most skewed hospital split, one hospital alone
  reaches 65.5% accuracy against 97.7% for the shared model.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                                   # 201 tests, under a minute
python -m consensus_admm.experiments     # all experiments, about 5 minutes; rewrites reports/
python -m consensus_admm.experiments --only topology rate
jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
```

## Layout

```
src/consensus_admm/   graphs, ADMM variants, DGD and EXTRA, problems, experiments
tests/                pytest suite
notebooks/            walkthrough.ipynb, executed
reports/              results.md, results.json, figures/
docs/theory.md        the theory behind the code
pyproject.toml
```

## Data and references

- California housing: R. K. Pace and R. Barry, "Sparse spatial autoregressions," *Statistics & Probability
  Letters*, 33(3), pp. 291-297, 1997. Data from the StatLib repository, loaded with
  `sklearn.datasets.fetch_california_housing`.
- Breast cancer: W. Wolberg, O. Mangasarian, N. Street and W. Street, "Breast Cancer Wisconsin (Diagnostic)," UCI
  Machine Learning Repository, 1993, [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B), CC BY 4.0. Loaded with
  `sklearn.datasets.load_breast_cancer`.
- M. Ma and G. B. Giannakis, "Preconditioning ADMM for fast decentralized optimization," *Proc. IEEE ICASSP*,
  pp. 3142-3146, 2020.
- M. Ma, B. Li and G. B. Giannakis, "Tight linear convergence rate of ADMM for decentralized optimization,"
  [arXiv:1905.10456](https://arxiv.org/abs/1905.10456), 2019.
