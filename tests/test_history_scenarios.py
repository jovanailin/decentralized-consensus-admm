import numpy as np
import pytest

from consensus_admm import scenarios
from consensus_admm.history import Recorder, Run, empirical_rate


def make_run(error, rounds_per_iteration=1):
    error = np.asarray(error, dtype=float)
    return Run("test", np.zeros((2, 1)), error, error, error, rounds_per_iteration)


def test_iterations_to_needs_the_error_to_stay_below():
    run = make_run([1.0, 0.1, 0.5, 0.05, 0.01], rounds_per_iteration=2)
    assert run.iterations_to(0.2) == 3   # the dip at iteration 1 does not count
    assert run.iterations_to(0.02) == 4
    assert run.iterations_to(1e-3) is None
    assert run.rounds_to(0.2) == 6 and run.rounds_to(1e-3) is None
    assert run.rounds.tolist() == [0, 2, 4, 6, 8]


def test_iterations_to_treats_nan_as_not_converged():
    assert make_run([1.0, np.nan, np.nan]).iterations_to(0.5) is None


def test_empirical_rate_of_a_geometric_sequence():
    errors = 3.0 * 0.9 ** np.arange(200)
    assert empirical_rate(errors) == pytest.approx(0.9, abs=1e-10)


def test_empirical_rate_ignores_the_transient_and_the_floor():
    k = np.arange(400)
    errors = np.maximum(0.5 ** k + 1e-3 * 0.95 ** k, 1e-14)
    assert empirical_rate(errors) == pytest.approx(0.95, abs=5e-3)


def test_recorder_measures_error_and_consensus(ridge):
    w = ridge.solution()
    rec = Recorder(ridge)
    rec(np.tile(w, (6, 1)))
    shifted = np.tile(w, (6, 1))
    shifted[0] += 1.0
    rec(shifted)
    assert rec.error[0] == pytest.approx(0) and rec.consensus[0] == pytest.approx(0)
    assert rec.gap[0] == pytest.approx(0, abs=1e-12)
    assert rec.error[1] > 0 and rec.consensus[1] > 0 and rec.gap[1] > 0
    assert rec.consensus[1] <= rec.error[1]


@pytest.fixture(scope="module")
def hospital_scenario():
    return scenarios.hospitals(n_nodes=4, alpha=0.5)


def test_hospital_scenario(hospital_scenario):
    sc = hospital_scenario
    assert sc.n_nodes == 4 and sc.adj.shape == (4, 4) and sc.positions.shape == (4, 2)
    assert sum(len(p) for p in sc.parts) == sc.dataset.n_train
    assert sc.task == "classification" and sc.main_metric == "accuracy"
    score = sc.score(sc.problem.solution())
    assert set(score) == {"accuracy", "auc", "log_loss"} and score["accuracy"] > 0.9
    with pytest.raises(ValueError):
        scenarios.hospitals(n_nodes=5)


def test_local_only_models_are_worse_on_the_training_objective(hospital_scenario):
    sc = hospital_scenario
    local = sc.local_only_models()
    assert local.shape == (4, sc.problem.dim)
    best = sc.problem.objective(sc.problem.solution())
    assert all(sc.problem.objective(w) > best for w in local)


def test_tuning_picks_the_best_candidate(ridge, graph):
    grid = np.array([1e-3, 0.2, 20.0])
    rho, run, w = scenarios.tune_admm("DADMM", ridge, graph, n_iter=300, grid=grid, refine=False)
    assert rho == pytest.approx(0.2)
    assert run.iterations_to(1e-6) is not None and w.shape[0] == 6
    refined, better, _ = scenarios.tune_admm("DADMM", ridge, graph, n_iter=300, grid=grid)
    assert better.iterations_to(1e-6) <= run.iterations_to(1e-6)


def test_gradient_tuning(ridge, graph):
    step, run = scenarios.tune_gradient("EXTRA", ridge, graph, n_iter=1500)
    assert step > 0 and run.iterations_to(1e-6) is not None
    step, run = scenarios.tune_gradient("DGD", ridge, graph, n_iter=300)
    assert np.isfinite(run.error[-1])
