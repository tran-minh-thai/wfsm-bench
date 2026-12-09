r"""Summaries over artefacts that already exist: membership, per-dataset, denominators.

Counts and reshapes only; no search is run and nothing here depends on the machine.

B1  front_membership.csv, front_membership_by_dataset.csv
        One row per configuration (dataset, size bound, support) of the exhaustively enumerated
        fronts, with the pick of each selector, whether it reaches the front's largest edge
        count and whether the front spans three or more edge levels; then rates per dataset.
B2  by_dataset.csv, leave_one_dataset_out.csv
        The main counts per dataset (growth dichotomy in both modes, selectors on the front,
        racing against rivals at equal cost) and the same counts with each dataset left out.
B3  regret_denominators.csv, regret_denominators_summary.csv
        For every scored race (cell, budget pair, disjoint seeds): the best mean fitness on the
        paying seeds, which is the denominator of the percentage regret, the picked method's
        fitness, and the absolute regret; and how many denominators are small or not positive.
B5  dichotomy_decided_by_ii.csv
        Cells in which part (ii) of the growth dichotomy alone decides the maximizer, and the
        accuracy of the one-edge rule beside the transfer from the sum-mode sequence.

    python scripts/run_revision_summaries.py
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import analyse_selector_supplement as A     # noqa: E402
import run_selector as S                    # noqa: E402
from wfsmbench.measure import verification as V   # noqa: E402

RESULTS = ROOT / "results"
SUPP = ROOT / "results-invariant" / "revision-2026-11-21"
OUT = ROOT / "results-invariant" / "revision-2026-12-09"
SELECTORS = ("weighted", "ideal", "maxmin")


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"[ok] {(OUT / name).relative_to(ROOT).as_posix()}  ({len(rows)} rows)")


# ------------------------------------------------------------------------------------- B1

def membership() -> list[dict]:
    """One row per configuration; the same file selection as scripts/measure and the generator."""
    cells: dict[tuple, dict] = {}
    for path in sorted(glob.glob(str(RESULTS / "pareto_size_*.csv"))):
        stem = Path(path).stem
        if stem.endswith(("_s4", "_s45")):
            continue            # partial re-measurements of the same cells
        for r in read(Path(path)):
            key = (r["dataset"], int(r["size_bound"]), float(r["support_fraction"]), int(r["min_support"]))
            cell = cells.setdefault(key, {
                "dataset": key[0], "graphs": int(r["graph_limit"]), "size_bound": key[1],
                "support_fraction": key[2], "min_support": key[3], "pool_size": int(r["pool_size"]),
                "front_size": int(r["front_size"]), "front_levels": len(r["front_edge_range"].split("|")),
                "front_min_edges": int(r["front_min_edges"]), "front_max_edges": int(r["front_max_edges"])})
            cell[f"{r['selector']}_edges"] = int(r["picked_edges"])
            cell[f"{r['selector']}_at_max"] = int(int(r["picked_edges"]) == int(r["front_max_edges"]))
    rows = [cells[k] for k in sorted(cells)]
    for r in rows:
        r["wide_front"] = int(r["front_levels"] >= 3)
        missing = [s for s in SELECTORS if f"{s}_edges" not in r]
        if missing:
            raise SystemExit(f"[refused] {r['dataset']} {r['size_bound']}: no row for {missing}")
    return rows


def membership_by_dataset(rows: list[dict]) -> list[dict]:
    out = []
    for name in sorted({r["dataset"] for r in rows}) + ["all"]:
        sub = [r for r in rows if name in ("all", r["dataset"])]
        wide = [r for r in sub if r["wide_front"]]
        row = {"dataset": name, "configurations": len(sub), "wide_fronts": len(wide)}
        for s in SELECTORS:
            row[f"{s}_at_max"] = sum(r[f"{s}_at_max"] for r in sub)
            row[f"{s}_at_max_on_wide"] = sum(r[f"{s}_at_max"] for r in wide)
        row["weighted_rate"] = row["weighted_at_max"] / len(sub)
        out.append(row)
    return out


# ------------------------------------------------------------------------------------- B2

def selector_tables():
    """Configuration rows as written by the analysis, and its statistics for a reproduction check."""
    configs = read(SUPP / "selector_supplement_configurations.csv")
    for r in configs:
        for k, v in list(r.items()):
            if k not in ("dataset", "weight_mode"):
                r[k] = float(v)
    stats = read(SUPP / "selector_supplement_statistics.csv")
    return configs, stats


def equal_cost_significant(subset: list[dict], rivals: list[str], labels: list[str], scope: str):
    rows = A.compare(scope, subset, rivals, labels)
    picked = [r for r in rows if "random" not in r["rival"]
              and r["rival"].endswith(("one long run", "restarts"))]
    return sum(r["p_holm"] < 0.05 for r in picked), len(picked), rows


def by_dataset_and_leave_one_out(rows: list[dict]):
    configs, published = selector_tables()
    methods = sorted({k[len("gap_bd_"):] for k in configs[0] if k.startswith("gap_bd_")})
    rules = [f"gap_{v}_{m}" for v in ("a", "b") for m in methods]
    cells = read(SUPP / "selector_supplement_cells.csv")
    best_by_cell = min(rules, key=lambda col: statistics.mean(float(r[col]) for r in cells))
    rivals = [f"gap_bd_{m}" for m in methods] + rules + [best_by_cell, "gap_halving"]
    labels = ([f"fixed {m} at b_d" for m in methods] + [f"fixed {m}, one long run" for m in methods]
              + [f"fixed {m}, restarts" for m in methods]
              + [f"best fixed rule at equal cost ({best_by_cell[4:]})", "successive halving"])

    # Reproduction first: the full set must give the published rows, or nothing below means anything.
    sig, compared, again = equal_cost_significant(configs, rivals, labels, "all")
    ref = {r["rival"]: r for r in published if r["scope"] == "all"}
    worst = max(abs(a["p_holm"] - float(ref[a["rival"]]["p_holm"])) for a in again)
    worst_diff = max(abs(a["mean_difference"] - float(ref[a["rival"]]["mean_difference"])) for a in again)
    print(f"[reproduction] {len(again)} comparisons, largest |p_holm| difference {worst:.2e}, "
          f"largest |mean difference| difference {worst_diff:.2e}")
    if len(again) != len(ref) or worst > 1e-5 or worst_diff > 1e-5:
        raise SystemExit("[refused] the statistics do not reproduce the published table")

    dichotomy = read(ROOT / "results-invariant" / "revision-2026-11-21" / "dichotomy_molecular_summary.csv")
    cun = {m: V.dichotomy_counts(RESULTS, m) for m in ("sum", "per_edge")}
    per_dataset: dict[str, dict] = defaultdict(dict)
    for r in dichotomy:
        if r["dataset"] == "Cuneiform":
            continue
        for k in ("cells", "strict", "predicted", "null_one_edge"):
            per_dataset[r["dataset"]][f"{r['weight_mode']}_{k}"] = int(r[k] or 0)
    for mode, counts in cun.items():
        d = per_dataset["Cuneiform"]
        d[f"{mode}_cells"], d[f"{mode}_strict"], d[f"{mode}_predicted"] = (
            counts["cells"], counts["strict"], counts["predicted"])
    # The one-edge rule on the 14 Cuneiform configurations: read from the same artefact as the paper.
    one_edge = next(int(r["null_one_edge"]) for r in dichotomy
                    if r["dataset"] == "Cuneiform" and r["weight_mode"] == "per_edge")
    per_dataset["Cuneiform"]["per_edge_null_one_edge"] = one_edge

    out = []
    names = sorted({r["dataset"] for r in rows})
    config_by = defaultdict(list)
    for r in configs:
        config_by[r["dataset"]].append(r)
    for name in names:
        d = per_dataset[name]
        sub = [r for r in rows if r["dataset"] == name]
        row = {"dataset": name, "front_configurations": len(sub),
               "weighted_at_max": sum(r["weighted_at_max"] for r in sub),
               "ideal_at_max": sum(r["ideal_at_max"] for r in sub),
               "maxmin_at_max": sum(r["maxmin_at_max"] for r in sub),
               "wide_fronts": sum(r["wide_front"] for r in sub),
               "race_configurations": len(config_by.get(name, [])),
               **{k: d.get(k, "") for k in ("sum_cells", "sum_strict", "sum_predicted",
                                            "per_edge_cells", "per_edge_strict", "per_edge_predicted",
                                            "per_edge_null_one_edge")}}
        cs = config_by.get(name, [])
        row["mean_gap_selector"] = statistics.mean(r["gap_selector"] for r in cs) if cs else ""
        row["mean_gap_best_equal_cost"] = (statistics.mean(r[best_by_cell] for r in cs) if cs else "")
        row["mean_gap_halving"] = statistics.mean(r["gap_halving"] for r in cs) if cs else ""
        out.append(row)

    loo = []
    allnames = names
    for left in ["none"] + allnames:
        keep = [n for n in allnames if n != left]
        sub = [r for r in rows if r["dataset"] in keep]
        pr = [per_dataset[n] for n in keep]
        sub_cfg = [r for r in configs if r["dataset"] in keep]
        row = {"left_out": left, "front_configurations": len(sub),
               "weighted_at_max": sum(r["weighted_at_max"] for r in sub),
               "ideal_or_maxmin_at_max_on_wide": sum(r["ideal_at_max"] + r["maxmin_at_max"]
                                                     for r in sub if r["wide_front"]),
               "wide_fronts": sum(r["wide_front"] for r in sub)}
        for mode in ("sum", "per_edge"):
            row[f"{mode}_predicted"] = f"{sum(d.get(f'{mode}_predicted', 0) for d in pr)}/" \
                                       f"{sum(d.get(f'{mode}_cells', 0) for d in pr)}"
        row["sum_strict"] = f"{sum(d.get('sum_strict', 0) for d in pr)}/" \
                            f"{sum(d.get('sum_cells', 0) for d in pr)}"
        row["per_edge_one_edge_rule"] = f"{sum(d.get('per_edge_null_one_edge', 0) for d in pr)}/" \
                                        f"{sum(d.get('per_edge_cells', 0) for d in pr)}"
        row["race_configurations"] = len(sub_cfg)
        if len(sub_cfg) >= 6:
            sig, compared, again = equal_cost_significant(sub_cfg, rivals, labels, f"without_{left}")
            row["equal_cost_significant_after_holm"] = f"{sig}/{compared}"
            halving = next(a for a in again if a["rival"] == "successive halving")
            row["selector_minus_halving_mean_gap"] = -halving["mean_difference"]
        else:
            row["equal_cost_significant_after_holm"] = ""
            row["selector_minus_halving_mean_gap"] = ""
        loo.append(row)
    return out, loo


# ------------------------------------------------------------------------------------- B3

def denominators():
    paths = sorted({p for pattern in S.ALL_PAIRS_RUNS for p in glob.glob(str(ROOT / pattern))})
    cells = S.load(paths)
    out = []
    smallest_run = None
    for key in sorted(cells):
        budgets = sorted(cells[key])
        for budget in budgets:
            for method, seeds in cells[key][budget].items():
                for v in seeds.values():
                    smallest_run = v if smallest_run is None else min(smallest_run, v)
        if len(budgets) < 2:
            continue
        for cheap, dear in S.budget_pairs(budgets, True):
            methods = sorted(set(cells[key][cheap]) & set(cells[key][dear]))
            seeds = S.scoring_seeds(cells, key, cheap, dear, methods)
            if len(seeds) < 4 or len(methods) < 2:
                continue
            race = [s for s in seeds if s % 2 == 0]
            pay = [s for s in seeds if s % 2 == 1]
            scores = {m: S.mean_over(cells[key][cheap], m, race) for m in methods}
            pick = max(scores, key=scores.get)
            pay_means = {m: S.mean_over(cells[key][dear], m, pay) for m in methods}
            best = max(pay_means.values())
            out.append({"dataset": key[0], "weight_mode": key[1], "max_size": key[2],
                        "min_support": key[3], "race_budget": cheap, "pay_budget": dear,
                        "best_pay_fitness": best, "picked": pick,
                        "picked_pay_fitness": pay_means[pick], "absolute_regret": best - pay_means[pick],
                        "percent_regret": (100.0 * (best - pay_means[pick]) / best) if best > 0 else "",
                        "denominator_not_positive": int(best <= 0)})
    # Reproduction against the published selector table: same cells, same percentages.
    published = {(r["dataset"], r["weight_mode"], int(r["max_size"]), int(r["min_support"]),
                  int(r["race_budget"]), int(r["pay_budget"])): r["regret_race"]
                 for r in read(RESULTS / "selector_regret_allpairs.csv") if r["seed_split"] == "disjoint"}
    mine = {(r["dataset"], r["weight_mode"], r["max_size"], r["min_support"], r["race_budget"],
             r["pay_budget"]): r["percent_regret"] for r in out}
    if set(mine) != set(published):
        raise SystemExit(f"[refused] {len(mine)} races here against {len(published)} published")
    wrong = [k for k in mine if (f"{mine[k]:.4f}" if mine[k] != "" else "") != published[k]]
    print(f"[reproduction] {len(mine)} races compared with the published table, {len(wrong)} differ")
    if wrong:
        raise SystemExit(f"[refused] {wrong[:3]}")
    return out, smallest_run


def denominator_summary(rows: list[dict], smallest_run: float) -> list[dict]:
    best = [r["best_pay_fitness"] for r in rows]
    absolute = [r["absolute_regret"] for r in rows]
    out = [{"quantity": "races scored", "value": len(rows)},
           {"quantity": "smallest best paying fitness", "value": min(best)},
           {"quantity": "races with denominator not positive (percentage undefined)",
            "value": sum(r["denominator_not_positive"] for r in rows)},
           {"quantity": "races with denominator below 0.05", "value": sum(b < 0.05 for b in best)},
           {"quantity": "races with denominator below 0.10", "value": sum(b < 0.10 for b in best)},
           {"quantity": "races with denominator below 0.20", "value": sum(b < 0.20 for b in best)},
           {"quantity": "smallest fitness of any recorded run", "value": smallest_run},
           {"quantity": "mean absolute regret", "value": statistics.mean(absolute)},
           {"quantity": "largest absolute regret", "value": max(absolute)},
           {"quantity": "races with absolute regret above 0.01", "value": sum(a > 0.01 for a in absolute)}]
    big = [r for r in rows if r["percent_regret"] != "" and r["percent_regret"] > 1.0]
    out.append({"quantity": "races with percentage regret above 1",
                "value": len(big)})
    out.append({"quantity": "of these, denominator below 0.20",
                "value": sum(r["best_pay_fitness"] < 0.20 for r in big)})
    return out


# ------------------------------------------------------------------------------------- B5

def decided_by_ii() -> list[dict]:
    """Cells where part (ii) (sum) or (iii) (per_edge) alone fixes the maximizer."""
    out = []
    dichotomy = read(SUPP / "dichotomy_molecular_summary.csv")
    for mode in ("sum", "per_edge"):
        c = V.dichotomy_counts(RESULTS, mode)
        out.append({"scope": "Cuneiform", "mode": mode, "cells": c["cells"],
                    "decided_by_strict_case": c["strict"], "frontier_prediction_correct": c["predicted"],
                    "one_edge_rule_correct": (14 if mode == "per_edge" else "")})
        rows = [r for r in dichotomy if r["weight_mode"] == mode and r["dataset"] != "Cuneiform"]
        out.append({"scope": "molecular", "mode": mode, "cells": sum(int(r["cells"]) for r in rows),
                    "decided_by_strict_case": sum(int(r["strict"]) for r in rows),
                    "frontier_prediction_correct": sum(int(r["predicted"]) for r in rows),
                    "one_edge_rule_correct": (sum(int(r["null_one_edge"]) for r in rows)
                                              if mode == "per_edge" else "")})
    return out


def provenance() -> None:
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts"],
                           capture_output=True, text=True).stdout.strip()
    (OUT / "revision_summaries.provenance.json").write_text(json.dumps({
        "command": ["python", "scripts/run_revision_summaries.py"], "commit": commit,
        "tree": "clean" if not dirty else f"MODIFIED ({len(dirty.splitlines())} files)",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        indent=1) + "\n", encoding="utf-8", newline="")


def main() -> int:
    rows = membership()
    cells = len(rows)
    at_max = sum(r["weighted_at_max"] for r in rows)
    print(f"[B1] {cells} configurations, scalarization at the front maximum in {at_max}")
    from_generator = V.front_cells(RESULTS)[0]
    if cells != from_generator:
        raise SystemExit(f"[refused] {cells} configurations here, {from_generator} in the verification module")
    write("front_membership.csv", rows)
    write("front_membership_by_dataset.csv", membership_by_dataset(rows))
    per_dataset, loo = by_dataset_and_leave_one_out(rows)
    write("by_dataset.csv", per_dataset)
    write("leave_one_dataset_out.csv", loo)
    den, smallest = denominators()
    write("regret_denominators.csv", den)
    write("regret_denominators_summary.csv", denominator_summary(den, smallest))
    write("dichotomy_decided_by_ii.csv", decided_by_ii())
    provenance()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
