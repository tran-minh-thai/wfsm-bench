r"""The race with the tree search in the form of the paper's Equation 1, against the repository form.

Sensitivity of the race alone (docs/SUPPLEMENTARY_PROTOCOL.md, A3): the selector races the seven
methods and an eighth, once with the tree search as the MCTSExtent repository computes it
(``mcts``) and once with the UCB of the paper's Equation 1 (``mcts_equation``). Both are scored on
the same 61 cells of the selector table. Only the race and the paying budget are redone; the
equal-cost rivals do not depend on which form is raced, so they are not repeated.

Reads  results-invariant/revision-2026-12-09/mcts_grid_runs.csv, mcts_equation_grid_runs.csv and
       selector_mcts_cells.csv (the repository form).
Writes mcts_equation_cells.csv, mcts_equation_summary.csv.

    python scripts/analyse_mcts_equation.py
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_selector_supplement as A   # noqa: E402
import run_selector_mcts as C             # noqa: E402
import run_selector_supplement as R       # noqa: E402

OUT = C.OUT


def main() -> int:
    for path in (C.GRID, C.GRID_EQUATION, OUT / "selector_mcts_cells.csv"):
        if not path.exists():
            raise SystemExit(f"[refused] {path.name} is missing")
    R.configure(OUT, "mcts_runs.csv", read_also=[C.OLD, C.GRID, C.GRID_EQUATION])
    configs = R.configurations(R.recorded_rows())
    held = R.existing_runs()
    fstar = A.optima()
    with (OUT / "selector_mcts_cells.csv").open(newline="", encoding="utf-8") as handle:
        repo = {(r["dataset"], r["weight_mode"], int(r["max_size"]), int(r["min_support"]),
                 int(r["race_budget"]), int(r["pay_budget"])): r for r in csv.DictReader(handle)}

    def fitness(config, budget, method, seed):
        table = configs[config]["table"]
        if seed in table.get(budget, {}).get(method, {}):
            return table[budget][method][seed]
        value = held.get(R.run_key(config, budget, method, seed))
        if value is None:
            raise SystemExit(f"[refused] missing run {config} budget {budget} {method} seed {seed}; "
                             f"run scripts/run_selector_mcts.py --equation-only")
        return value

    rows = []
    for cell in R.cells(configs):
        config, cheap, dear, pay, race = (cell["config"], cell["cheap"], cell["dear"], cell["pay"],
                                          cell["race"])
        methods = [m for m in cell["methods"]] + ["mcts_equation"]
        f_star = fstar[config]
        pay_mean = {m: statistics.mean(fitness(config, dear, m, s) for s in pay) for m in methods}
        race_mean = {m: statistics.mean(fitness(config, cheap, m, s) for s in race) for m in methods}
        pick = max(race_mean, key=race_mean.get)
        best = max(pay_mean.values())
        base = repo[(*config, cheap, dear)]
        rows.append({
            "dataset": config[0], "weight_mode": config[1], "max_size": config[2],
            "min_support": config[3], "race_budget": cheap, "pay_budget": dear, "n": len(pay),
            "picked_equation": pick, "picked_repository": base["picked"],
            "gap_selector_equation": A.gap(f_star, pay_mean[pick]),
            "gap_selector_repository": float(base["gap_selector"]),
            "regret_selector_equation": A.regret(best, pay_mean[pick]),
            "gap_fixed_mcts_equation": A.gap(f_star, pay_mean["mcts_equation"]),
            "gap_fixed_mcts_repository": float(base["gap_bd_mcts"]),
        })
    columns = [k for k in rows[0] if k.startswith(("gap_", "regret_"))]
    by_config: dict[tuple, list] = {}
    for r in rows:
        by_config.setdefault((r["dataset"], r["weight_mode"], r["max_size"], r["min_support"]), []).append(r)
    config_rows = [{"dataset": k[0], "weight_mode": k[1], "max_size": k[2], "min_support": k[3],
                    "cells": len(v), **{c: statistics.mean(x[c] for x in v) for c in columns}}
                   for k, v in sorted(by_config.items())]
    summary = []
    for scope, subset, cells in (("all", config_rows, rows),
                                 ("without_cuneiform", [r for r in config_rows if r["dataset"] != "Cuneiform"],
                                  [r for r in rows if r["dataset"] != "Cuneiform"])):
        for form in ("equation", "repository"):
            wins = sum(1 for r in cells if r[f"picked_{form}"].startswith("mcts"))
            sub = [{**r, "gap_selector": r[f"gap_selector_{form}"]} for r in subset]
            for rec in A.compare(scope, sub, [f"gap_fixed_mcts_{form}"],
                                 [f"fixed tree search ({form}) at b_d"]):
                for r in (rec,):
                    r["form"], r["cells"], r["cells_picking_the_tree_search"] = form, len(cells), wins
                    r["mean_gap_selector"] = statistics.mean(c[f"gap_selector_{form}"] for c in subset)
                    summary.append(r)
    for name, data in (("mcts_equation_cells.csv", rows), ("mcts_equation_summary.csv", summary)):
        with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            for r in data:
                writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"[cells] {len(rows)}; tree search picked in {sum(r['picked_equation'] == 'mcts_equation' for r in rows)}"
          f" cells (equation form), {sum(r['picked_repository'] == 'mcts' for r in rows)} (repository form)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
