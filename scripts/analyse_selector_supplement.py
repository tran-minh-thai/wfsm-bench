"""T1, T2 and T3 of docs/SUPPLEMENTARY_PROTOCOL.md, from the recorded and supplementary runs.

Per cell: the gap to the exhaustive optimum, gap = 100 (F* - F) / |F*|, and the regret against
the best method at b_d, for the racing selector, every fixed rule at b_d, at the selector's
cost as one long run (a) and as restarts with fresh seeds (b), and successive halving at the
selector's cost. Per configuration: the mean over its budget pairs. Then the selector against
each rival over the 16 configurations: mean difference with a bootstrap interval and a
Holm-corrected Wilcoxon signed-rank test, with and without the Cuneiform configurations.

Reads results/ and results-invariant/revision-2026-11-21/selector_supplement_runs.csv; writes
three CSV files beside the latter. Refuses on a missing run rather than averaging fewer.

    python scripts/analyse_selector_supplement.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_selector_hyperband as H   # noqa: E402
import run_selector_supplement as R   # noqa: E402

BOOTSTRAP, BOOT_SEED, ALPHA = 10_000, 20261121, 0.05
# The race picks the cells are checked against; scripts/analyse_equal_cost_cut_at_budget.py points
# it at the races rescored with every run cut at its budget.
PICKS = ROOT / "results" / "selector_regret_allpairs.csv"


def optima() -> dict[tuple, float]:
    """(dataset, mode, K, support) -> F*, from every landscape artefact; refuses on disagreement."""
    seen: dict[tuple, set[float]] = {}
    for path in sorted(glob.glob(str(ROOT / "results" / "weight_mode_landscape*.csv"))):
        with open(path, newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                if r.get("fitness_quantum", "0") not in ("0", "") or r.get("graph_offset", "0") not in ("0", ""):
                    continue
                key = (r["dataset"], r["weight_mode"], int(r["max_size"]), int(r["min_support"]))
                seen.setdefault(key, set()).add(float(r["optimum_fitness"]))
    mixed = {k: v for k, v in seen.items() if len(v) != 1}
    if mixed:
        raise SystemExit(f"[refused] landscape artefacts disagree on F*: {mixed}")
    return {k: v.pop() for k, v in seen.items()}


def gap(fstar: float, value: float) -> float:
    return 100.0 * (fstar - value) / abs(fstar)


def regret(best: float, value: float) -> float:
    return 100.0 * (best - value) / best


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def compare(scope: str, subset: list[dict], rivals: list[str], labels: list[str]) -> list[dict]:
    """The selector against each rival over the configurations of ``subset``.

    Mean difference with a percentile bootstrap interval and a Wilcoxon signed-rank test, Holm
    corrected over the rivals given. Used for the table of the supplement and, with datasets
    left out, by scripts/run_revision_summaries.py, so both read one implementation.

    A rival column given twice (the best fixed rule is also one of the rules) is one comparison:
    its second row is kept under its own label, marked ``duplicate_of`` the first, and left out
    of the Holm family; it takes the first row's adjusted p-value.
    """
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(subset), size=(BOOTSTRAP, len(subset)))
    pending = []
    first_label: dict[str, str] = {}
    for rival, label in zip(rivals, labels):
        first_label.setdefault(rival, label)
        diff = np.array([r[rival] - r["gap_selector"] for r in subset])
        boot = diff[draws].mean(axis=1)
        nonzero = int(np.count_nonzero(diff))
        p = float(wilcoxon(diff).pvalue) if nonzero else 1.0
        pending.append({"scope": scope, "configurations": len(subset), "rival": label,
                        "mean_gap_rival": float(np.mean([r[rival] for r in subset])),
                        "mean_gap_selector": float(np.mean([r["gap_selector"] for r in subset])),
                        "mean_difference": float(diff.mean()),
                        "ci_low": float(np.percentile(boot, 2.5)),
                        "ci_high": float(np.percentile(boot, 97.5)),
                        "nonzero_differences": nonzero, "selector_better": int((diff > 0).sum()),
                        "selector_worse": int((diff < 0).sum()), "p_wilcoxon": p,
                        "_column": rival, "_alias_of": "" if first_label[rival] == label
                        else first_label[rival]})
    family = [r for r in pending if not r["_alias_of"]]
    adjusted_by_column = {}
    for row, adjusted in zip(family, holm([r["p_wilcoxon"] for r in family])):
        row["p_holm"] = adjusted
        adjusted_by_column[row["_column"]] = adjusted
    for row in pending:
        if row["_alias_of"]:
            row["p_holm"] = adjusted_by_column[row["_column"]]
        row["duplicate_of"] = row.pop("_alias_of")
        del row["_column"]
    return pending


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--with-hyperband", action="store_true",
                       help="add Hyperband at the selector's cost (runs: run_selector_hyperband.py)")
    group.add_argument("--with-mcts", action="store_true",
                       help="race eight methods, the eighth a Monte Carlo tree search "
                            "(runs: run_selector_mcts.py)")
    group.add_argument("--with-mcts-equation", action="store_true",
                       help="as --with-mcts with the tree search in the form of the paper's "
                            "Equation 1 (runs: run_selector_mcts.py --equation-equal-cost)")
    args = ap.parse_args(argv)
    stem, tree = "selector_supplement", None
    if args.with_hyperband:
        R.configure(H.OUT, H.RUNS_NAME, read_also=[H.OLD])
        stem = "selector_hyperband"
    elif args.with_mcts:
        import run_selector_mcts as C
        C.configure()
        stem, tree = "selector_mcts", "mcts"
    elif args.with_mcts_equation:
        import run_selector_mcts as C
        stem, tree = "selector_mcts_equation", C.EQUATION
    if args.with_mcts_equation:
        if not C.EQUATION_RUNS.exists():
            raise SystemExit(f"[refused] {C.EQUATION_RUNS.name} is missing; run "
                             f"scripts/run_selector_mcts.py --equation-equal-cost")
        configs, cell_list = C.equation_cells()
        if any(C.EQUATION not in c["methods"] for c in cell_list):
            raise SystemExit("[refused] a cell does not race the Equation 1 variant")
    else:
        configs = R.configurations(R.recorded_rows())
        cell_list = R.cells(configs)
    extra = R.existing_runs()
    fstar = optima()
    picks = {}
    with PICKS.open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["seed_split"] == "disjoint":
                picks[(r["dataset"], r["weight_mode"], int(r["max_size"]), int(r["min_support"]),
                       int(r["race_budget"]), int(r["pay_budget"]))] = r["picked"]

    def fitness(config, budget, method, seed):
        table = configs[config]["table"]
        if seed in table.get(budget, {}).get(method, {}):
            return table[budget][method][seed]
        value = extra.get(R.run_key(config, budget, method, seed))
        if value is None:
            raise SystemExit(f"[refused] missing run {config} budget {budget} {method} seed {seed}; "
                             f"run scripts/run_selector_supplement.py")
        return value

    cell_rows = []
    for c in cell_list:
        config, cheap, dear, pay, race = c["config"], c["cheap"], c["dear"], c["pay"], c["race"]
        if config not in fstar:
            raise SystemExit(f"[refused] no exhaustive optimum for {config}")
        f_star = fstar[config]
        mean_pay = {m: statistics.mean(fitness(config, dear, m, s) for s in pay) for m in c["methods"]}
        best_bd = max(mean_pay.values())
        # The race, recomputed and checked against the selector table's own pick.
        race_means = {m: statistics.mean(fitness(config, cheap, m, s) for s in race) for m in c["methods"]}
        pick = max(race_means, key=race_means.get)
        recorded = picks.get((*config, cheap, dear))
        # With a method added to the race the recorded pick is the best of the original seven.
        if tree:
            original = {m: v for m, v in race_means.items() if m != tree}
            if max(original, key=original.get) != recorded:
                raise SystemExit(f"[refused] {config} {cheap}->{dear}: the original seven pick "
                                 f"{max(original, key=original.get)}, the selector table says {recorded}")
        elif recorded != pick:
            raise SystemExit(f"[refused] {config} {cheap}->{dear}: the race picks {pick}, the "
                             f"selector table says {recorded}")
        row = {"dataset": config[0], "weight_mode": config[1], "max_size": config[2],
               "min_support": config[3], "race_budget": cheap, "pay_budget": dear, "n": len(pay),
               "t_race": len(c["methods"]) * len(race) * cheap + len(pay) * dear, "f_star": f"{f_star:.6f}",
               "picked": pick, "gap_selector": gap(f_star, mean_pay[pick]),
               "regret_selector": regret(best_bd, mean_pay[pick])}
        b_eq, k = R.b_equal(c), R.restarts(c)
        for m in c["methods"]:
            long_run = statistics.mean(fitness(config, b_eq, m, s) for s in pay)
            best_of_k = statistics.mean(
                max([fitness(config, dear, m, s)] + [fitness(config, dear, m, R.extra_seed(s, j))
                                                    for j in range(1, k)]) for s in pay)
            row[f"gap_bd_{m}"] = gap(f_star, mean_pay[m])
            row[f"gap_a_{m}"] = gap(f_star, long_run)
            row[f"gap_b_{m}"] = gap(f_star, best_of_k)
            row[f"regret_a_{m}"] = regret(best_bd, long_run)
            row[f"regret_b_{m}"] = regret(best_bd, best_of_k)
        b0, rounds, cost = R.halving_schedule(c)
        _history, winner = R.halving_survivors(c, lambda b, m, s, cf=config: fitness(cf, b, m, s))
        if winner is None:
            raise SystemExit(f"[refused] successive halving incomplete in {config} {cheap}->{dear}")
        row.update({"b_eq": b_eq, "restarts": k, "halving_b0": b0,
                    "halving_rounds": "|".join(map(str, rounds)), "halving_cost": cost,
                    "halving_winner": winner, "gap_halving": gap(f_star, mean_pay[winner]),
                    "regret_halving": regret(best_bd, mean_pay[winner])})
        if cost > row["t_race"]:
            raise SystemExit(f"[refused] halving costs {cost} > {row['t_race']} in {config}")
        if args.with_hyperband:
            r_max, _plan, h_cost = H.schedule(c)
            h_winner, by_bracket = H.winner(c, lambda b, m, s, cf=config: fitness(cf, b, m, s))
            if h_winner is None:
                raise SystemExit(f"[refused] hyperband incomplete in {config} {cheap}->{dear}")
            if h_cost > row["t_race"]:
                raise SystemExit(f"[refused] hyperband costs {h_cost} > {row['t_race']} in {config}")
            row.update({"hyperband_R": r_max, "hyperband_cost": h_cost, "hyperband_winner": h_winner,
                        "gap_hyperband": gap(f_star, mean_pay[h_winner]),
                        "regret_hyperband": regret(best_bd, mean_pay[h_winner])})
        cell_rows.append(row)

    methods = sorted({m for c in cell_list for m in c["methods"]})
    columns = [k for k in cell_rows[0] if k.startswith(("gap_", "regret_"))]
    by_config: dict[tuple, list[dict]] = {}
    for row in cell_rows:
        by_config.setdefault((row["dataset"], row["weight_mode"], row["max_size"], row["min_support"]),
                             []).append(row)
    config_rows = [{"dataset": k[0], "weight_mode": k[1], "max_size": k[2], "min_support": k[3],
                    "cells": len(v), **{col: statistics.mean(r[col] for r in v) for col in columns}}
                   for k, v in sorted(by_config.items())]

    rules = [f"gap_{v}_{m}" for v in ("a", "b") for m in methods]
    best_by_cell = min(rules, key=lambda col: statistics.mean(r[col] for r in cell_rows))
    best_by_config = min(rules, key=lambda col: statistics.mean(r[col] for r in config_rows))

    rivals = ([f"gap_bd_{m}" for m in methods] + rules + [best_by_cell, "gap_halving"]
              + (["gap_hyperband"] if args.with_hyperband else []))
    labels = ([f"fixed {m} at b_d" for m in methods] + [f"fixed {m}, one long run" for m in methods]
              + [f"fixed {m}, restarts" for m in methods]
              + [f"best fixed rule at equal cost ({best_by_cell[4:]})", "successive halving"]
              + (["hyperband"] if args.with_hyperband else []))
    stats_rows = []
    for scope, subset in (("all", config_rows),
                          ("without_cuneiform", [r for r in config_rows if r["dataset"] != "Cuneiform"])):
        stats_rows += compare(scope, subset, rivals, labels)

    out = R.OUT
    out.mkdir(parents=True, exist_ok=True)
    for name, data in ((f"{stem}_cells.csv", cell_rows),
                       (f"{stem}_configurations.csv", config_rows),
                       (f"{stem}_statistics.csv", stats_rows)):
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            for r in data:
                writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"[cells] {len(cell_rows)}; best fixed rule at equal cost: {best_by_cell} over cells, "
          f"{best_by_config} over configurations")
    for r in stats_rows:
        print(f"  {r['scope']:<18} {r['rival']:<52} diff {r['mean_difference']:+.3f} "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] p {r['p_wilcoxon']:.4f} holm {r['p_holm']:.4f} "
              f"(+{r['selector_better']}/-{r['selector_worse']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
