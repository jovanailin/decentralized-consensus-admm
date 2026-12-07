"""All experiments. ``python -m consensus_admm.experiments`` reruns them and rewrites ``reports/``.

Every experiment returns a plain dictionary of numbers (collected in
``reports/results.json``) and saves its figure in ``reports/figures``.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from . import admm, gradient, graphs, hypergraph, partition, precondition, scenarios, theory
from .history import Recorder, empirical_rate
from .plots import BLUE, GREY, ORANGE, bare, circle_layout, draw_graph, plt, style, use_style
from .problems import averaging_problem

ADMM_METHODS = ("DADMM", "HADMM", "WHADMM")


def _none(v):
    return None if v is None or not np.isfinite(v) else int(v)


def _plain_ticks(axis, values) -> None:
    """Plain numbers at the given positions of a log axis."""
    axis.set_ticks(list(values))
    axis.set_ticklabels([f"{v:g}" for v in values])
    axis.set_minor_formatter(plt.NullFormatter())


def _fmt_axis(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")


# ----------------------------------------------------------------------
# 0. The scenarios: who holds what, who talks to whom
# ----------------------------------------------------------------------
def scenario_figure(fig_dir: Path) -> dict:
    house = scenarios.housing()
    hosp = scenarios.hospitals()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})

    ax = axes[0]
    coords = house.dataset.extra["coords"]
    shades = [BLUE, GREY, ORANGE]
    for i, p in enumerate(house.parts):
        ax.scatter(coords[p, 1], coords[p, 0], s=1.5, color=shades[i % 3], alpha=0.35, linewidths=0, zorder=0)
    draw_graph(ax, house.adj, house.positions, node_color="#2b2b2b", node_size=170, labels=range(house.n_nodes))
    ax.set_aspect(1.25)
    _fmt_axis(ax, "longitude", "latitude", "Housing: 10 regional agencies, 3 nearest neighbours")
    ax.grid(False)

    ax = axes[1]
    pos = np.array(hosp.positions)
    draw_graph(ax, hosp.adj, pos, node_color="#2b2b2b", node_size=60)
    y = hosp.dataset.y_train
    for i, p in enumerate(hosp.parts):
        n_pos, n_neg = int((y[p] > 0).sum()), int((y[p] < 0).sum())
        total = max(len(q) for q in hosp.parts)
        x0, y0 = pos[i]
        up = 0.16 if y0 >= 0 else -0.24
        width = 0.5
        ax.barh(y0 + up, width * n_pos / total, height=0.07, left=x0 - width / 2, color=ORANGE, zorder=3)
        ax.barh(y0 + up, width * n_neg / total, height=0.07, left=x0 - width / 2 + width * n_pos / total,
                color=BLUE, zorder=3)
        ax.annotate(f"{n_pos} / {n_neg}", (x0, y0 + up + (0.07 if up > 0 else -0.13)), ha="center", fontsize=8)
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    bare(ax)
    ax.set_title("Hospitals: two groups of 4, one link; malignant / benign cases per hospital", loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "scenarios.png")
    plt.close(fig)

    return {
        "housing": {
            "n_train": house.dataset.n_train, "n_test": len(house.dataset.y_test), "dim": house.problem.dim,
            "sizes": [len(p) for p in house.parts], "edges": graphs.edge_list(house.adj),
            "algebraic_connectivity": graphs.algebraic_connectivity(house.adj),
            "diameter": graphs.diameter(house.adj),
        },
        "hospitals": {
            "n_train": hosp.dataset.n_train, "n_test": len(hosp.dataset.y_test), "dim": hosp.problem.dim,
            "sizes": [len(p) for p in hosp.parts],
            "malignant": [int((y[p] > 0).sum()) for p in hosp.parts],
            "edges": graphs.edge_list(hosp.adj),
            "algebraic_connectivity": graphs.algebraic_connectivity(hosp.adj),
            "diameter": graphs.diameter(hosp.adj),
        },
    }


def toy_example(fig_dir: Path) -> dict:
    """Four nodes on a path agree on the mean of their numbers."""
    b = np.array([[1.0], [5.0], [2.0], [8.0]])
    problem = averaging_problem(b, np.ones(4))
    adj = graphs.path(4)
    w = admm.incidence_for("DADMM", adj)
    snapshots = _all_iterates(lambda rec: admm.hypergraph_admm(problem, w, 1.0, 30, recorder=rec), problem)
    paths = np.array([x[:, 0] for x in snapshots])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), gridspec_kw={"width_ratios": [1, 2.2]})
    pos = np.column_stack([np.zeros(4), -np.arange(4.0)])
    shades = [BLUE, ORANGE, GREY, "#2b2b2b"]
    draw_graph(axes[0], adj, pos, node_color=shades, node_size=420)
    for i in range(4):
        axes[0].annotate(f"node {i} holds {b[i, 0]:g}", (0.25, -i), va="center", fontsize=9)
    axes[0].set_xlim(-0.4, 2.2)
    axes[0].set_ylim(-3.6, 0.6)
    bare(axes[0])
    for i in range(4):
        axes[1].plot(paths[:, i], color=shades[i], linewidth=1.8)
    axes[1].axhline(4.0, color="#2b2b2b", linewidth=0.7, linestyle=":")
    axes[1].annotate("mean = 4", (30, 4.0), ha="right", va="bottom", fontsize=8.5)
    _fmt_axis(axes[1], "iteration", "local copy $x_i$", "Each node only talks to its neighbours on the path")
    fig.tight_layout()
    fig.savefig(fig_dir / "four_nodes.png")
    plt.close(fig)
    return {"values": b[:, 0].tolist(), "after_30_iterations": paths[-1].tolist()}


def _all_iterates(run, problem):
    """Run a solver with a recorder that keeps every iterate."""

    class Keep(Recorder):
        def __init__(self):
            super().__init__(problem, with_gap=False)
            self.snapshots = []

        def __call__(self, x):
            super().__call__(x)
            self.snapshots.append(x.copy())

    rec = Keep()
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        run(rec)
    return rec.snapshots


# ----------------------------------------------------------------------
# 1. Weighted network averaging on four small graphs
# ----------------------------------------------------------------------
def synthetic_averaging(fig_dir: Path, n_iter: int = 400, seed: int = 0) -> dict:
    cases = [("Star, N = 8", graphs.star(8)), ("Lollipop, N = 8", graphs.lollipop(5, 3)),
             ("Two clusters, bridge of 2", graphs.two_clusters(4, 2)),
             ("Two clusters, bridge of 4", graphs.two_clusters(4, 4))]
    variants = ("DADMM", "WDADMM", "HADMM", "WHADMM")
    out = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for ax, (name, adj) in zip(axes.ravel(), cases):
        rng = np.random.default_rng(seed)
        n = len(adj)
        problem = averaging_problem(rng.normal(size=(n, 3)), rng.uniform(1.0, 3.0, n))
        row = {"full_row_rank": {}}
        for variant in variants:
            w = admm.incidence_for(variant, adj)
            fixed = admm.hypergraph_admm(problem, w, 0.5, n_iter)
            rho, factor = theory.best_penalty(problem, w)
            tuned = admm.hypergraph_admm(problem, w, rho, n_iter, name=variant)
            rounds = hypergraph.rounds_per_iteration(admm.VARIANTS[variant][0])
            row[variant] = {
                "iterations_fixed_rho": _none(fixed.iterations_to(1e-6)),
                "best_rho": rho, "exact_factor": factor,
                "iterations_tuned": _none(tuned.iterations_to(1e-6)),
                "rounds_tuned": _none(tuned.iterations_to(1e-6) * rounds) if tuned.iterations_to(1e-6) else None,
                "laplacian_condition": precondition.condition_number(hypergraph.laplacian(w)),
            }
            ax.semilogy(tuned.error, **style(variant))
        direct = admm.incidence_for("WHADMM", adj, objective="laplacian")
        rho, factor = theory.best_penalty(problem, direct)
        run = admm.hypergraph_admm(problem, direct, rho, n_iter)
        row["WHADMM_direct"] = {"best_rho": rho, "exact_factor": factor,
                                "iterations_tuned": _none(run.iterations_to(1e-6)),
                                "laplacian_condition": precondition.condition_number(hypergraph.laplacian(direct))}
        out[name] = row
        ax.set_ylim(1e-10, 3)
        ax.set_xlim(0, 150)
        _fmt_axis(ax, "iteration", "relative error", name)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "synthetic_graphs.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# 2. Convergence on the three scenarios
# ----------------------------------------------------------------------
def _tuned_runs(sc: scenarios.Scenario, n_iter: int, methods, grid=None, refine=True) -> dict:
    runs, params = {}, {}
    for method in methods:
        if method in ("DGD", "EXTRA"):
            if method == "EXTRA" and sc.problem.l1 > 0:
                continue
            params[method], runs[method] = scenarios.tune_gradient(method, sc.problem, sc.adj, n_iter, sc.tol)
        else:
            params[method], runs[method], _ = scenarios.tune_admm(method, sc.problem, sc.adj, n_iter, sc.tol,
                                                                  grid=grid, refine=refine)
    return {"runs": runs, "params": params}


def convergence(fig_dir: Path, sc: scenarios.Scenario, tag: str, n_iter: int, title: str, grid=None,
                refine=True) -> dict:
    methods = ("DGD", "EXTRA", "CADMM", "DADMM", "HADMM", "WHADMM")
    tuned = _tuned_runs(sc, n_iter, methods, grid, refine)
    runs, params = tuned["runs"], tuned["params"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for name, run in runs.items():
        axes[0].semilogy(np.arange(len(run.error)), run.error, **style(name))
        axes[1].semilogy(run.rounds, run.error, **style(name))
        axes[2].semilogy(run.rounds, np.maximum(run.consensus, 1e-17), **style(name))
    limit = n_iter
    floor = max(1e-12, sc.tol * 1e-5)
    for ax in axes[:2]:
        ax.axhline(sc.tol, color="#2b2b2b", linewidth=0.6, linestyle=":")
        ax.set_ylim(floor, 5)
    axes[2].set_ylim(floor, 5)
    axes[0].set_xlim(0, limit)
    axes[1].set_xlim(0, limit)
    axes[2].set_xlim(0, limit)
    _fmt_axis(axes[0], "iteration (local solves per node)", r"error  $\|x_i - w^\star\|$ / $\|w^\star\|$", title)
    _fmt_axis(axes[1], "communication rounds", "error", "Same runs against communication")
    _fmt_axis(axes[2], "communication rounds", "consensus error", "Disagreement between nodes")
    axes[0].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / f"convergence_{tag}.png")
    plt.close(fig)

    out = {"tol": sc.tol, "n_iter": n_iter, "methods": {}}
    for name, run in runs.items():
        out["methods"][name] = {
            "parameter": float(params[name]),
            "iterations_to_1e-3": _none(run.iterations_to(1e-3)),
            "rounds_to_1e-3": _none(run.rounds_to(1e-3)),
            "iterations_to_tol": _none(run.iterations_to(sc.tol)),
            "rounds_to_tol": _none(run.rounds_to(sc.tol)),
            "final_error": float(run.error[-1]),
            "final_consensus": float(run.consensus[-1]),
            "factor_per_iteration": empirical_rate(run.error) if name != "DGD" else None,
        }
    if "EXTRA" in runs and out["methods"]["EXTRA"]["rounds_to_tol"] is None:
        # EXTRA is too slow for the plotted horizon; run it on to see where it gets there
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            long = gradient.extra(sc.problem, sc.adj, 30000, step=params["EXTRA"],
                                  recorder=Recorder(sc.problem, with_gap=False))
        out["methods"]["EXTRA"].update({
            "iterations_to_1e-3": _none(long.iterations_to(1e-3)), "rounds_to_1e-3": _none(long.rounds_to(1e-3)),
            "iterations_to_tol": _none(long.iterations_to(sc.tol)), "rounds_to_tol": _none(long.rounds_to(sc.tol)),
            "factor_per_iteration": empirical_rate(long.error)})
    out["_runs"] = runs
    out["_params"] = params
    return out


# ----------------------------------------------------------------------
# 3. The penalty parameter
# ----------------------------------------------------------------------
def rho_sweep(fig_dir: Path, n_iter: int = 4000) -> dict:
    cases = [("Housing, ridge", scenarios.housing(), np.logspace(-3, 0.5, 22)),
             ("Hospitals, logistic", scenarios.hospitals(), np.logspace(-4, -0.5, 15))]
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, (name, sc, grid) in zip(axes, cases):
        horizon = n_iter if sc.problem.name == "ridge" else 1500
        out[name] = {"rho": grid.tolist(), "horizon": horizon}
        for variant in ADMM_METHODS:
            w = admm.incidence_for(variant, sc.adj)
            rounds = hypergraph.rounds_per_iteration(admm.VARIANTS[variant][0])
            needed = []
            for rho in grid:
                run = admm.hypergraph_admm(sc.problem, w, rho, horizon, stop_below=sc.tol / 10,
                                           recorder=Recorder(sc.problem, with_gap=False))
                k = run.iterations_to(sc.tol)
                needed.append(np.nan if k is None else k * rounds)
            out[name][variant] = [None if np.isnan(v) else int(v) for v in needed]
            ax.loglog(grid, needed, marker="o", markersize=3.5, **style(variant))
        _plain_ticks(ax.yaxis, [200, 500, 1000, 2000, 5000])
        _fmt_axis(ax, r"penalty $\rho$", "rounds to error 1e-6", name)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "rho_sweep.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# 4. Topology
# ----------------------------------------------------------------------
def topology(fig_dir: Path, n_iter: int = 1500) -> dict:
    n = 16
    base = scenarios.housing(n_nodes=n, split="iid")
    geo_adj, geo_pos = graphs.random_geometric(n, 0.4, seed=3, return_positions=True)
    cases = [
        ("path", graphs.path(n), np.column_stack([np.linspace(-1, 1, n), np.zeros(n)])),
        ("ring", graphs.ring(n), circle_layout(n)),
        ("two clusters", graphs.two_clusters(8, 0), None),
        ("grid 4x4", graphs.grid(4, 4), np.array([[c, -r] for r in range(4) for c in range(4)], dtype=float)),
        ("random geometric", geo_adj, geo_pos),
        ("Erdos-Renyi p=0.3", graphs.erdos_renyi(n, 0.3, seed=1), circle_layout(n)),
        ("star", graphs.star(n), np.vstack([[0, 0], circle_layout(n - 1)])),
        ("complete", graphs.complete(n), circle_layout(n)),
    ]
    turn = 2 * np.pi * np.arange(8) / 8
    left = np.column_stack([np.cos(turn - turn[7]), np.sin(turn - turn[7])])
    right = np.column_stack([np.cos(turn + np.pi), np.sin(turn + np.pi)])
    cases[2] = (cases[2][0], cases[2][1], np.vstack([0.6 * left + [-1, 0], 0.6 * right + [1, 0]]))

    out = {}
    for name, adj, _ in cases:
        row = {
            "edges": len(graphs.edge_list(adj)),
            "diameter": graphs.diameter(adj),
            "algebraic_connectivity": graphs.algebraic_connectivity(adj),
            "spectral_gap": graphs.spectral_gap(graphs.metropolis_weights(adj)),
        }
        for method in ("EXTRA",) + ADMM_METHODS:
            if method == "EXTRA":
                step, _ = scenarios.tune_gradient(method, base.problem, adj, n_iter, base.tol)
                run = gradient.extra(base.problem, adj, 60000, step=step, stop_below=base.tol / 10,
                                     recorder=Recorder(base.problem, with_gap=False))
            else:
                grid = np.logspace(-3, 0.5, 15)
                rho, run, w = scenarios.tune_admm(method, base.problem, adj, n_iter, base.tol, grid=grid,
                                                  full_run=False)
                row[f"{method}_condition"] = precondition.condition_number(hypergraph.laplacian(w))
                row[f"{method}_rho"] = rho
            row[method] = _none(run.rounds_to(base.tol))
        out[name] = row

    fig = plt.figure(figsize=(12.5, 6.6))
    grid_spec = fig.add_gridspec(2, 8, height_ratios=[1, 2.3])
    for k, (name, adj, pos) in enumerate(cases):
        ax = fig.add_subplot(grid_spec[0, k])
        draw_graph(ax, adj, pos, node_size=22)
        ax.set_title(f"{k + 1}  {name}", fontsize=8.5)
        ax.set_aspect("equal", adjustable="datalim")
        bare(ax)
    ax = fig.add_subplot(grid_spec[1, :4])
    gaps = [out[c[0]]["spectral_gap"] for c in cases]
    for method in ("EXTRA", "DADMM", "WHADMM"):
        vals = [out[c[0]][method] or np.nan for c in cases]
        st = style(method)
        ax.loglog(gaps, vals, marker="o", linestyle="", color=st["color"], label=method, markersize=6)
    for k, c in enumerate(cases):
        ys = [out[c[0]][m] for m in ("EXTRA",) + ADMM_METHODS if out[c[0]][m]]
        ax.annotate(str(k + 1), (out[c[0]]["spectral_gap"], max(ys)), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8)
    _plain_ticks(ax.yaxis, [200, 300, 500, 1000, 2000])
    _fmt_axis(ax, "spectral gap of the Metropolis matrix", "rounds to error 1e-6",
              "Rounds against connectivity (numbers: graphs above)")
    ax.legend()
    ax = fig.add_subplot(grid_spec[1, 4:])
    names = [c[0] for c in cases]
    x = np.arange(len(names))
    width = 0.27
    for k, method in enumerate(ADMM_METHODS):
        vals = [out[nm][method] or 0 for nm in names]
        st = style(method)
        ax.bar(x + (k - 1) * width, vals, width, color=st["color"], label=method,
               alpha=0.55 if method == "HADMM" else 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_yscale("log")
    _plain_ticks(ax.yaxis, [200, 300, 500, 800])
    _fmt_axis(ax, "", "rounds to error 1e-6", "ADMM variants by topology (best rho each)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "topology.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# 5. IID against non-IID data
# ----------------------------------------------------------------------
def heterogeneity(fig_dir: Path) -> dict:
    cases = [
        ("Housing, ridge", 600, [("IID", scenarios.housing(split="iid")),
                                 ("by region", scenarios.housing(split="geographic")),
                                 ("sorted by value", scenarios.housing(split="sorted"))]),
        ("Hospitals, logistic", 300, [("IID", scenarios.hospitals(alpha=None)),
                                      ("Dirichlet 1.0", scenarios.hospitals(alpha=1.0)),
                                      ("Dirichlet 0.3", scenarios.hospitals(alpha=0.3)),
                                      ("Dirichlet 0.1", scenarios.hospitals(alpha=0.1))]),
    ]
    out = {}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8))
    for r, (title, n_iter, splits) in enumerate(cases):
        out[title] = {}
        labels = [s[0] for s in splits]
        for label, sc in splits:
            runs = _tuned_runs(sc, n_iter, ("DGD", "DADMM", "WHADMM"),
                               grid=np.logspace(-3.5, 0, 8) if sc.task == "classification" else None)["runs"]
            local = sc.local_only_models()
            local_scores = [sc.score(w)[sc.main_metric] for w in local]
            central = sc.score(sc.problem.solution())[sc.main_metric]
            out[title][label] = {
                "sizes": [len(p) for p in sc.parts],
                "gradient_dissimilarity": partition.gradient_dissimilarity(sc.problem),
                "dgd_error": float(runs["DGD"].error[-1]),
                "dgd_rounds": n_iter,
                "rounds": {m: _none(runs[m].rounds_to(sc.tol)) for m in ("DADMM", "WHADMM")},
                "metric": sc.main_metric,
                "centralized": central,
                "local_mean": float(np.mean(local_scores)),
                "local_worst": float(np.max(local_scores) if sc.task == "regression" else np.min(local_scores)),
                "local_best": float(np.min(local_scores) if sc.task == "regression" else np.max(local_scores)),
            }
        x = np.arange(len(labels))
        row = out[title]
        ax = axes[r, 0]
        ax.bar(x, [row[lb]["dgd_error"] for lb in labels], 0.5, color=GREY)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        _fmt_axis(ax, "", f"DGD error after {n_iter} rounds", f"{title}: DGD is biased")
        ax = axes[r, 1]
        for k, method in enumerate(("DADMM", "WHADMM")):
            vals = [row[lb]["rounds"][method] or 0 for lb in labels]
            ax.bar(x + (k - 0.5) * 0.36, vals, 0.36, color=style(method)["color"], label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 1.3 * max(max(row[lb]["rounds"][m] or 0 for m in ("DADMM", "WHADMM")) for lb in labels))
        _fmt_axis(ax, "", "rounds to error 1e-6", "ADMM is exact: rounds to converge")
        ax.legend(ncol=2, loc="upper left")
        ax = axes[r, 2]
        metric = row[labels[0]]["metric"]
        ax.bar(x - 0.2, [row[lb]["local_mean"] for lb in labels], 0.4, color=GREY, label="each node alone (mean)")
        ax.bar(x + 0.2, [row[lb]["centralized"] for lb in labels], 0.4, color=BLUE, label="one shared model")
        worst = [row[lb]["local_worst"] for lb in labels]
        ax.scatter(x - 0.2, worst, color=ORANGE, zorder=3, s=28, label="worst node alone")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        if metric == "accuracy":
            ax.set_ylim(min(0.5, min(worst) - 0.05), 1.12)
            ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        else:
            ax.set_ylim(0, 1.45 * max(worst))
        _fmt_axis(ax, "", f"test {metric.upper() if metric == 'rmse' else metric}", "Why collaborate")
        ax.legend(loc="upper left", ncol=2 if metric == "accuracy" else 1, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "heterogeneity.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# 6. Number of nodes
# ----------------------------------------------------------------------
def scaling(fig_dir: Path, sizes=(4, 8, 16, 32, 64), n_iter: int = 3000) -> dict:
    out = {"sizes": list(sizes), "ring": {}, "random geometric": {}}
    for n in sizes:
        base = scenarios.housing(n_nodes=n, split="iid")
        radius = 1.6 * np.sqrt(np.log(n) / (np.pi * n))
        for family, adj in (("ring", graphs.ring(n) if n > 2 else graphs.path(n)),
                            ("random geometric", graphs.random_geometric(n, radius, seed=1))):
            row = {"algebraic_connectivity": graphs.algebraic_connectivity(adj),
                   "diameter": graphs.diameter(adj), "edges": len(graphs.edge_list(adj))}
            for method in ADMM_METHODS:
                options = {"n_steps": 600} if n >= 32 else None
                _, run, _ = scenarios.tune_admm(method, base.problem, adj, n_iter, base.tol,
                                                grid=np.logspace(-3, 0.5, 8), full_run=False,
                                                weight_options=options if method == "WHADMM" else None)
                row[method] = _none(run.rounds_to(base.tol))
            out[family][str(n)] = row
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, family in zip(axes, ("ring", "random geometric")):
        for method in ADMM_METHODS:
            vals = [out[family][str(n)][method] or np.nan for n in sizes]
            ax.loglog(sizes, vals, marker="o", markersize=4, **style(method))
        ax.set_xticks(list(sizes))
        ax.set_xticklabels([str(n) for n in sizes])
        ax.minorticks_off()
        _plain_ticks(ax.yaxis, [200, 500, 1000, 2000])
        ax.tick_params(labelleft=True)
        _fmt_axis(ax, "number of nodes", "rounds to error 1e-6", f"{family.capitalize()} graph")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "scaling_nodes.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# 7. Robustness: lost links and noisy messages
# ----------------------------------------------------------------------
def robustness(fig_dir: Path, tuned: dict, n_iter: int = 600) -> dict:
    sc = scenarios.housing()
    params = tuned["_params"]
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    # (a) one link fails for good at iteration 60
    edge = _most_important_link(sc.adj)
    cut = graphs.drop_edge(sc.adj, *edge)
    when = 60
    out["dropped_link"] = {"edge": list(edge), "at_iteration": when,
                           "connectivity_before": graphs.algebraic_connectivity(sc.adj),
                           "connectivity_after": graphs.algebraic_connectivity(cut)}
    ax = axes[0]
    for variant in ("DADMM", "WHADMM"):
        kind = admm.VARIANTS[variant][0]
        w_before = admm.incidence_for(variant, sc.adj)
        w_after = _remove_edge(w_before, sc.adj, edge, kind)
        run = admm.hypergraph_admm(sc.problem, w_before, params[variant], n_iter, name=variant,
                                   rounds_per_iteration=hypergraph.rounds_per_iteration(kind),
                                   incidence_at=lambda k, a=w_before, b=w_after: a if k < when else b)
        intact = tuned["_runs"][variant]
        ax.semilogy(run.rounds, run.error, **style(variant))
        ax.semilogy(intact.rounds, intact.error, color=style(variant)["color"], linewidth=0.9, linestyle=":")
        out["dropped_link"][variant] = {"rounds_intact": _none(intact.rounds_to(sc.tol)),
                                        "rounds_with_failure": _none(run.rounds_to(sc.tol)),
                                        "final_error": float(run.error[-1])}
    ax.set_ylim(1e-12, 5)
    ax.set_xlim(0, n_iter)
    _fmt_axis(ax, "communication rounds", "error", f"Link {edge[0]}-{edge[1]} fails for good (dotted: intact)")
    ax.legend()

    # (b) every link is down with probability p in every iteration
    probs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    n_seeds = 10
    out["random_failures"] = {"prob": probs, "seeds": n_seeds}
    ax = axes[1]
    for variant in ("DADMM", "HADMM", "WHADMM"):
        kind = admm.VARIANTS[variant][0]
        w = admm.incidence_for(variant, sc.adj)
        rounds = hypergraph.rounds_per_iteration(kind)
        med, diverged = [], []
        for p in probs:
            needed, blown = [], 0
            for seed in range(n_seeds):
                at = admm.failing_links(w, sc.adj, kind, p, seed=seed) if p > 0 else None
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    run = admm.hypergraph_admm(sc.problem, w, params[variant], 1500, incidence_at=at,
                                               recorder=Recorder(sc.problem, with_gap=False),
                                               stop_below=sc.tol / 100)
                k = run.iterations_to(sc.tol)
                needed.append(np.inf if k is None else k * rounds)
                blown += int(not run.error[-1] < 1.0)
            med.append(float(np.median(needed)))
            diverged.append(blown)
        out["random_failures"][variant] = [None if not np.isfinite(v) else int(v) for v in med]
        out["random_failures"][f"{variant}_diverged"] = diverged
        ax.plot(probs, med, marker="o", markersize=4, **style(variant))
        first = next((p for p, blown in zip(probs, diverged) if blown), None)
        if first is not None:
            ax.annotate(f"{variant} diverges\nfrom p = {first:g}", (first, 120), ha="center", fontsize=8,
                        color=style(variant)["color"])
    ax.set_ylim(0, None)
    _fmt_axis(ax, "probability that a link is down", f"rounds to error 1e-6 (median of {n_seeds})",
              "Links fail at random in every iteration")
    ax.legend()

    # (c) additive noise on every received message
    ax = axes[2]
    sigmas = [1e-4, 1e-3, 1e-2]
    out["noise"] = {"sigma": sigmas, "horizon": 2000}
    shades = {1e-4: 0.45, 1e-3: 0.7, 1e-2: 1.0}
    for method in ("DGD", "DADMM", "WHADMM"):
        finals, at_200 = [], []
        for sigma in sigmas:
            if method == "DGD":
                run = gradient.dgd(sc.problem, sc.adj, 2000, step=params["DGD"], noise_std=sigma, seed=1)
            else:
                run = admm.run_admm(method, sc.problem, sc.adj, params[method], 2000 // (2 if method == "WHADMM" else 1),
                                    noise_std=sigma, seed=1)
            finals.append(float(np.median(run.error[-50:])))
            at_200.append(float(np.min(run.error)))
            st = style(method)
            ax.loglog(np.maximum(run.rounds, 1), run.error, color=st["color"], linestyle=st["linestyle"],
                      alpha=shades[sigma], linewidth=1.3, label=method if sigma == 1e-2 else None)
        out["noise"][method] = {"error_after_2000_rounds": finals, "best_error": at_200}
    ax.set_xlim(1, 2000)
    _fmt_axis(ax, "communication rounds", "error",
              r"Noisy messages, $\sigma$ = 1e-4, 1e-3, 1e-2 (light to dark)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "robustness.png")
    plt.close(fig)
    return out


def _most_important_link(adj):
    """The link whose loss lowers the algebraic connectivity the most without disconnecting the graph."""
    best, lowest = None, np.inf
    for edge in graphs.edge_list(adj):
        cut = graphs.drop_edge(adj, *edge)
        if graphs.is_connected(cut) and graphs.algebraic_connectivity(cut) < lowest:
            best, lowest = edge, graphs.algebraic_connectivity(cut)
    return best


def _remove_edge(w, adj, edge, kind):
    out = w.copy()
    i, j = edge
    if kind == "closed":
        out[i, j] = out[j, i] = 0.0
    else:
        out[:, graphs.edge_list(adj).index(tuple(edge))] = 0.0
    return out


# ----------------------------------------------------------------------
# 8. Predictive quality for a communication budget
# ----------------------------------------------------------------------
def predictive(fig_dir: Path, cases: dict) -> dict:
    """Test metrics of the node models after a given number of communication rounds."""
    budgets = (10, 50, 200)
    out = {}
    fig, axes = plt.subplots(1, len(cases), figsize=(4.5 * len(cases), 3.9))
    for ax, (tag, (sc, tuned)) in zip(np.atleast_1d(axes), cases.items()):
        params = tuned["_params"]
        central = sc.score(sc.problem.solution())
        local = [sc.score(w) for w in sc.local_only_models()]
        metric = sc.main_metric
        worse = max if sc.task == "regression" else min
        row = {"metric": metric, "centralized": central,
               "local_only": {"mean": float(np.mean([s[metric] for s in local])),
                              "worst": float(worse(s[metric] for s in local))},
               "budgets": list(budgets), "methods": {}}
        for method in ("DGD", "EXTRA", "DADMM", "WHADMM"):
            if method not in params:
                continue
            per_round = 2 if method == "WHADMM" else 1
            snapshots = _snapshots(sc, method, params[method], max(budgets) // per_round)
            curve = [worse(sc.score(w)[metric] for w in x) for x in snapshots]
            ax.plot(np.arange(len(curve)) * per_round, curve, **style(method))
            row["methods"][method] = {
                str(b): {"worst_node": float(worse(sc.score(w)[metric] for w in snapshots[b // per_round])),
                         "mean_model": sc.score(snapshots[b // per_round].mean(axis=0))[metric]}
                for b in budgets}
        ax.axhline(central[metric], color="#2b2b2b", linewidth=0.9, linestyle=":")
        ax.annotate("centralized", (max(budgets), central[metric]), ha="right", va="bottom", fontsize=8)
        ax.axhline(row["local_only"]["mean"], color=GREY, linewidth=0.9, linestyle="-.")
        ax.annotate("each node alone (mean)", (max(budgets), row["local_only"]["mean"]), ha="right",
                    va="bottom", fontsize=8, color="#6b7480")
        lo, hi = sorted([central[metric], row["local_only"]["mean"]])
        pad = 0.6 * (hi - lo)
        ax.set_ylim(lo - 0.25 * pad, hi + pad)
        ax.set_xlim(0, max(budgets))
        _fmt_axis(ax, "communication rounds", f"test {metric.upper() if metric == 'rmse' else metric}, worst node",
                  tag)
        out[tag] = row
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "predictive.png")
    plt.close(fig)
    return out


def _snapshots(sc, method, param, n_iter):
    """Local models after every iteration."""
    if method == "DGD":
        return _all_iterates(lambda rec: gradient.dgd(sc.problem, sc.adj, n_iter, step=param, recorder=rec), sc.problem)
    if method == "EXTRA":
        return _all_iterates(lambda rec: gradient.extra(sc.problem, sc.adj, n_iter, step=param, recorder=rec),
                             sc.problem)
    return _all_iterates(lambda rec: admm.run_admm(method, sc.problem, sc.adj, param, n_iter, recorder=rec),
                         sc.problem)


# ----------------------------------------------------------------------
# 9. The rate: bound, exact value, measurement
# ----------------------------------------------------------------------
def rate_check(fig_dir: Path) -> dict:
    sc = scenarios.housing()
    rng = np.random.default_rng(0)
    star = graphs.star(8)
    avg = averaging_problem(rng.normal(size=(8, 3)), rng.uniform(1.0, 3.0, 8))
    cases = [("Network averaging on a star, N = 8", avg, star, np.logspace(-2, 2, 41)),
             ("Housing ridge, 10 regions", sc.problem, sc.adj, np.logspace(-3.5, 1, 41))]
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    for ax, (title, problem, adj, grid) in zip(axes, cases):
        alpha, beta = problem.curvature()
        out[title] = {"alpha": alpha, "beta": beta, "variants": {}}
        for variant in ("CADMM", "DADMM", "WHADMM"):
            w = admm.incidence_for(variant, adj)
            st = style(variant)
            colour = "#2b2b2b" if variant == "CADMM" else st["color"]
            bound = [theory.bound_factor(alpha, beta, w, r) for r in grid]
            exact = [theory.exact_factor(problem, w, r) for r in grid]
            ax.semilogx(grid, exact, color=colour, linewidth=1.8, label=f"{variant}, exact")
            ax.semilogx(grid, bound, color=colour, linewidth=1.1, linestyle="--", label=f"{variant}, bound")
            picks = grid[::8]
            measured = [empirical_rate(admm.hypergraph_admm(problem, w, r, 3000,
                                                            recorder=Recorder(problem, with_gap=False)).error)
                        for r in picks]
            ax.plot(picks, measured, linestyle="", marker="o", markersize=5, markerfacecolor="white", color=colour)
            best_rho, best_exact = theory.best_penalty(problem, w, grid=np.logspace(np.log10(grid[0]),
                                                                                    np.log10(grid[-1]), 181))
            rho_star = theory.prescribed_penalty(alpha, beta, w)
            run = admm.hypergraph_admm(problem, w, best_rho, 3000, recorder=Recorder(problem, with_gap=False))
            out[title]["variants"][variant] = {
                "kappa_d": theory.kappa_d(alpha, beta, w),
                "bound": theory.bound_factor(alpha, beta, w),
                "rho_bound": rho_star,
                "exact_at_rho_bound": theory.exact_factor(problem, w, rho_star),
                "rho_best": best_rho,
                "exact_best": best_exact,
                "measured_best": empirical_rate(run.error),
                "max_exact_minus_bound": float(np.max(np.array(exact) - np.array(bound))),
                "max_abs_measured_minus_exact": float(np.nanmax(np.abs(
                    np.array(measured) - np.array([theory.exact_factor(problem, w, r) for r in picks])))),
            }
        lowest = min(v["exact_best"] for v in out[title]["variants"].values())
        ax.set_ylim(lowest - 0.15 * (1 - lowest), 1.0 + 0.03 * (1 - lowest))
        _fmt_axis(ax, r"penalty $\rho$", "linear factor per iteration", title)
    axes[0].legend(ncol=1, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "rate_theory.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------
def _clean(obj):
    """Drop private entries (keys starting with "_") and convert NumPy scalars."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def run_all(report_dir: Path, only=None) -> dict:
    use_style()
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_path = report_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() and only else {}

    def wanted(name):
        return only is None or name in only

    def timed(name, fn, *args, **kwargs):
        start = time.time()
        value = fn(*args, **kwargs)
        print(f"{name:<22} {time.time() - start:6.1f} s", flush=True)
        results[name] = _clean(value)
        results_path.write_text(json.dumps(results, indent=1))
        return value

    if wanted("toy"):
        timed("toy", toy_example, fig_dir)
    if wanted("scenarios"):
        timed("scenarios", scenario_figure, fig_dir)
    if wanted("synthetic"):
        timed("synthetic", synthetic_averaging, fig_dir)
    house, hosp, sparse = scenarios.housing(), scenarios.hospitals(), scenarios.lasso()
    tuned = {}
    if wanted("convergence") or wanted("robustness") or wanted("predictive"):
        tuned["ridge"] = timed("convergence_ridge", convergence, fig_dir, house, "ridge", 600,
                               "Housing: ridge regression, 10 regions")
        tuned["logistic"] = timed("convergence_logistic", convergence, fig_dir, hosp, "logistic", 400,
                                  "Hospitals: logistic regression, label skew", np.logspace(-4, 0, 9))
        tuned["lasso"] = timed("convergence_lasso", convergence, fig_dir, sparse, "lasso", 800,
                               "Housing: lasso, 44 quadratic features", np.logspace(-2.5, -0.5, 7), False)
        w_star = sparse.problem.solution()
        support = np.abs(w_star) > 0
        results["convergence_lasso"]["nonzeros_centralized"] = int(support.sum())
        results["convergence_lasso"]["support_recovered"] = {
            name: bool(all(np.array_equal(np.abs(x) > 1e-6, support) for x in run.x))
            for name, run in tuned["lasso"]["_runs"].items()}
        results_path.write_text(json.dumps(results, indent=1))
    if wanted("rho"):
        timed("rho_sweep", rho_sweep, fig_dir)
    if wanted("topology"):
        timed("topology", topology, fig_dir)
    if wanted("heterogeneity"):
        timed("heterogeneity", heterogeneity, fig_dir)
    if wanted("scaling"):
        timed("scaling", scaling, fig_dir)
    if wanted("robustness"):
        timed("robustness", robustness, fig_dir, tuned["ridge"])
    if wanted("predictive"):
        timed("predictive", predictive, fig_dir, {
            "Housing, ridge": (house, tuned["ridge"]),
            "Hospitals, logistic": (hosp, tuned["logistic"]),
            "Housing, lasso": (sparse, tuned["lasso"]),
        })
    if wanted("rate"):
        timed("rate_check", rate_check, fig_dir)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", default="reports", help="output directory")
    parser.add_argument("--only", nargs="*", help="run a subset: toy scenarios synthetic convergence rho topology "
                                                  "heterogeneity scaling robustness predictive rate")
    args = parser.parse_args()
    run_all(Path(args.reports), set(args.only) if args.only else None)
    from .report import write_report

    write_report(Path(args.reports))


if __name__ == "__main__":
    main()
