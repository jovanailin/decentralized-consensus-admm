"""Turns ``reports/results.json`` into the tables of ``reports/results.md``."""

from __future__ import annotations

import json
from pathlib import Path


def _cell(v, digits=3):
    if v is None:
        return "not reached"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if v == 0:
            return "0"
        if abs(v) < 1e-3 or abs(v) >= 1e5:
            return f"{v:.1e}"
        return f"{v:.{digits}f}" if abs(v) < 100 else f"{v:,.0f}"
    return str(v)


def table(headers, rows, digits=3) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(_cell(v, digits) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _scenarios(r):
    rows = []
    for name, s in r.items():
        rows.append([name, s["n_train"], s["n_test"], s["dim"], len(s["sizes"]), min(s["sizes"]), max(s["sizes"]),
                     len(s["edges"]), s["diameter"], s["algebraic_connectivity"]])
    return table(["Scenario", "Training rows", "Test rows", "Coefficients", "Nodes", "Smallest node", "Largest node",
                  "Links", "Diameter", "Algebraic connectivity"], rows)


def _synthetic(r):
    variants = ["DADMM", "WDADMM", "HADMM", "WHADMM"]
    fixed = [[g] + [row[v]["iterations_fixed_rho"] for v in variants] for g, row in r.items()]
    tuned = [[g] + [f'{_cell(row[v]["iterations_tuned"])} ({_cell(row[v]["rounds_tuned"])})' for v in variants]
             + [row["WHADMM_direct"]["iterations_tuned"]] for g, row in r.items()]
    cond = [[g] + [row[v]["laplacian_condition"] for v in variants] + [row["WHADMM_direct"]["laplacian_condition"]]
            for g, row in r.items()]
    return "\n\n".join([
        "Iterations to a relative error of 1e-6 with the same penalty rho = 0.5 for every method:",
        table(["Graph"] + variants, fixed),
        "Iterations (communication rounds) with the best rho of each method. The last column uses weights that "
        "minimise the condition number of the Laplacian directly:",
        table(["Graph"] + variants + ["WHADMM, direct weights"], tuned),
        "Condition number of the hypergraph Laplacian (largest over smallest nonzero eigenvalue):",
        table(["Graph"] + variants + ["WHADMM, direct weights"], cond, digits=1),
    ])


def _convergence(r):
    tol = r["tol"]
    rows = []
    for name, m in r["methods"].items():
        rows.append([name, m["parameter"], m["iterations_to_1e-3"], m["rounds_to_1e-3"], m["iterations_to_tol"],
                     m["rounds_to_tol"], m["factor_per_iteration"] if m["factor_per_iteration"] else "",
                     m["final_error"]])
    level = {1e-6: "1e-6", 1e-4: "1e-4"}.get(tol, f"{tol:g}")
    text = table(["Method", "rho or step", "Iterations to 1e-3", "Rounds to 1e-3", f"Iterations to {level}",
                  f"Rounds to {level}", "Factor per iteration", f"Error after {r['n_iter']} iterations"], rows,
                 digits=4)
    if "support_recovered" in r:
        ok = ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in r["support_recovered"].items())
        text += (f"\n\nThe centralized lasso keeps {r['nonzeros_centralized']} of 44 coefficients. "
                 f"Every node ends with exactly that set of nonzero coefficients (threshold 1e-6): {ok}.")
    return text


def _rho(r):
    rows = []
    for name, case in r.items():
        for variant in ("DADMM", "HADMM", "WHADMM"):
            vals = case[variant]
            reached = [(v, rho) for v, rho in zip(vals, case["rho"]) if v is not None]
            best, best_rho = min(reached)
            within = [rho for v, rho in reached if v <= 2 * best]
            rows.append([name, variant, best_rho, best, f"{_cell(min(within))} to {_cell(max(within))}",
                         max(within) / min(within)])
    return table(["Problem", "Method", "Best rho on the grid", "Rounds at the best rho",
                  "rho within 2x of the best", "Width of that range (ratio)"], rows, digits=4)


def _topology(r):
    rows = [[name, row["edges"], row["diameter"], row["algebraic_connectivity"], row["spectral_gap"],
             row["DADMM_condition"], row["HADMM_condition"], row["WHADMM_condition"],
             row["EXTRA"], row["DADMM"], row["HADMM"], row["WHADMM"]] for name, row in r.items()]
    return table(["Graph (16 nodes)", "Links", "Diameter", "Algebraic connectivity", "Spectral gap",
                  "cond(L) DADMM", "cond(L) HADMM", "cond(L) WHADMM",
                  "EXTRA rounds", "DADMM rounds", "HADMM rounds", "WHADMM rounds"], rows)


def _heterogeneity(r):
    out = []
    for title, splits in r.items():
        rows = []
        for label, s in splits.items():
            rows.append([label, f'{min(s["sizes"])} to {max(s["sizes"])}', s["gradient_dissimilarity"],
                         s["dgd_error"], s["rounds"]["DADMM"], s["rounds"]["WHADMM"],
                         s["local_mean"], s["local_worst"], s["centralized"]])
        metric = next(iter(splits.values()))["metric"]
        metric = "RMSE" if metric == "rmse" else metric
        dgd_rounds = next(iter(splits.values()))["dgd_rounds"]
        out.append(f"**{title}**\n\n" + table(
            ["Split", "Rows per node", "Gradient dissimilarity", f"DGD error after {dgd_rounds} rounds",
             "DADMM rounds", "WHADMM rounds", f"Test {metric}, node alone (mean)",
             f"Test {metric}, worst node alone", f"Test {metric}, shared model"], rows))
    return "\n\n".join(out)


def _scaling(r):
    rows = []
    for family in ("ring", "random geometric"):
        for n in r["sizes"]:
            row = r[family][str(n)]
            rows.append([family, n, row["edges"], row["diameter"], row["algebraic_connectivity"],
                         row["DADMM"], row["HADMM"], row["WHADMM"]])
    return table(["Graph", "Nodes", "Links", "Diameter", "Algebraic connectivity", "DADMM rounds", "HADMM rounds",
                  "WHADMM rounds"], rows)


def _robustness(r):
    d = r["dropped_link"]
    a = (f"Link {d['edge'][0]}-{d['edge'][1]} is removed for good at iteration {d['at_iteration']}. Algebraic "
         f"connectivity goes from {d['connectivity_before']:.3f} to {d['connectivity_after']:.3f}.\n\n"
         + table(["Method", "Rounds to 1e-6, intact", "Rounds to 1e-6, link lost", "Final error"],
                 [[m, d[m]["rounds_intact"], d[m]["rounds_with_failure"], d[m]["final_error"]]
                  for m in ("DADMM", "WHADMM")]))
    f = r["random_failures"]
    b = (f"Every link is down with probability p, independently in every iteration. Rounds to 1e-6, median of "
         f"{f['seeds']} seeds, and in brackets the number of runs that diverged:\n\n"
         + table(["Method"] + [f"p = {p:g}" for p in f["prob"]],
                 [[m] + [f"{_cell(v)} ({d})" for v, d in zip(f[m], f[m + "_diverged"])]
                  for m in ("DADMM", "HADMM", "WHADMM")]))
    n = r["noise"]
    c = (f"Gaussian noise of standard deviation sigma on every received message. Error after {n['horizon']} "
         "rounds (median of the last 50 iterations) and the best error reached on the way:\n\n"
         + table(["Method"] + [f"after, sigma = {s:g}" for s in n["sigma"]] + [f"best, sigma = {s:g}" for s in n["sigma"]],
                 [[m] + n[m]["error_after_2000_rounds"] + n[m]["best_error"] for m in ("DGD", "DADMM", "WHADMM")]))
    return "\n\n".join([a, b, c])


def _predictive(r):
    out = []
    for tag, row in r.items():
        metric = row["metric"]
        name = "RMSE" if metric == "rmse" else metric
        extra = ""
        c = row["centralized"]
        if metric == "rmse":
            extra = f" (R² {c['r2']:.4f})"
        else:
            extra = f" (AUC {c['auc']:.4f}, log loss {c['log_loss']:.4f})"
        head = (f"**{tag}.** Centralized test {name}: {c[metric]:.4f}{extra}. Each node alone: mean "
                f"{row['local_only']['mean']:.4f}, worst {row['local_only']['worst']:.4f}.")
        rows = []
        for method, per in row["methods"].items():
            rows.append([method] + [per[str(b)]["worst_node"] for b in row["budgets"]]
                        + [per[str(b)]["mean_model"] for b in row["budgets"]])
        headers = (["Method"] + [f"Worst node, {b} rounds" for b in row["budgets"]]
                   + [f"Average model, {b} rounds" for b in row["budgets"]])
        out.append(head + "\n\n" + table(headers, rows, digits=4))
    return "\n\n".join(out)


def _rate(r):
    out = []
    for title, case in r.items():
        rows = []
        for variant, v in case["variants"].items():
            rows.append([variant, v["kappa_d"], v["bound"], v["rho_bound"], v["exact_at_rho_bound"], v["rho_best"],
                         v["exact_best"], v["measured_best"], v["max_exact_minus_bound"]])
        out.append(f"**{title}** (alpha = {case['alpha']:.2e}, beta = {case['beta']:.3f})\n\n" + table(
            ["Method", "kappa_d", "Bound r(kappa_d)", "rho of the bound", "Exact factor at that rho", "Best rho",
             "Exact factor at the best rho", "Measured factor at the best rho", "max over rho of (exact - bound)"],
            rows, digits=4))
    return "\n\n".join(out)


SECTIONS = [
    ("scenarios", "The scenarios", _scenarios),
    ("synthetic", "Weighted network averaging on four graphs", _synthetic),
    ("convergence_ridge", "Convergence: ridge regression on housing, 10 regions", _convergence),
    ("convergence_logistic", "Convergence: logistic regression, 8 hospitals", _convergence),
    ("convergence_lasso", "Convergence: lasso on housing, 44 quadratic features", _convergence),
    ("rho_sweep", "The penalty parameter", _rho),
    ("topology", "Topology", _topology),
    ("heterogeneity", "IID against non-IID data", _heterogeneity),
    ("scaling", "Number of nodes", _scaling),
    ("robustness", "Lost links and noisy messages", _robustness),
    ("predictive", "Predictive quality for a communication budget", _predictive),
    ("rate_check", "Convergence rate: bound, exact value, measurement", _rate),
]


def write_report(report_dir: Path) -> Path:
    results = json.loads((report_dir / "results.json").read_text())
    parts = ["# Results",
             "Generated by `python -m consensus_admm.experiments` from `reports/results.json`. "
             "Do not edit by hand.\n\n"
             "Error means sqrt(mean over nodes of ||x_i - w*||^2) / ||w*||, where w* is the centralized solution. "
             "One round is one broadcast of a vector by every node to its neighbours: DGD, EXTRA and DADMM use "
             "one round per iteration, HADMM, WHADMM and CADMM two. Every method runs with its best parameter "
             "from a grid unless a table says otherwise."]
    for key, title, render in SECTIONS:
        if key in results:
            parts.append(f"## {title}\n\n{render(results[key])}")
    path = report_dir / "results.md"
    path.write_text("\n\n".join(parts) + "\n")
    return path


if __name__ == "__main__":
    print(write_report(Path("reports")))
