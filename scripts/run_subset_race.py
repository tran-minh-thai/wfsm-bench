r"""The racing selector on random subsets of the collections (phiếu 32, C1).

The selector of the paper races M search methods at a small budget and pays the winner a large one.
This repeats that on the random subsets of scripts/make_random_subsets.py (rs1, rs2, rs3: 200 graphs
each, none sharing a graph with the calibration group), where the study used the first 200 graphs.

Design, fixed before the runs:
  collections   BZR_bond, COX2_bond, DHFR_bond, QM9_bond, alchemy_full_bond (Cuneiform is not
                subsampled: its pools take about six hours each)
  configuration max size 5, support 2, no pruning, the weighting 'sum' and, where the study found a
                stable discount, 'discounted' with the discount rho the calibration group chose
                (rho_transfer.csv, the largest stable value -- the paper's rule); DHFR_bond has no
                stable discount, so it has 'sum' only
  methods       the seven of the study and the tree search (``mcts``, the repository form)
  budgets       60 (race) and 240 (pay) evaluations; seeds 0..39, even ones race, odd ones pay
  optimum       F* of the subset by exhaustive enumeration at the same size and support
Every cell is the selector table's cell: the selector picks the method with the best mean fitness
over the even seeds at 60 and is scored by its mean fitness over the odd seeds at 240.

    python scripts/run_subset_race.py verify                   # reproduces recorded runs first
    python scripts/run_subset_race.py plan
    python scripts/run_subset_race.py optima [--workers N]     # F* of every subset and weighting, in parallel
    python scripts/run_subset_race.py run --collection BZR_bond --group rs1 [--workers N]
    python scripts/run_subset_race.py analyse

Fitness is a deterministic count; no timing is written. ``run`` resumes: a (mode, budget, method,
seed) already in the file is skipped.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_weight_mode as W                          # noqa: E402
from wfsmbench.io import load_dataset                # noqa: E402
from wfsmbench.preprocess import build_statistics    # noqa: E402

OUT = ROOT / "results-invariant" / "revision-2026-12-09" / "subset-race"
RHO_TABLE = ROOT / "results-invariant" / "revision-2026-12-09" / "rho_transfer.csv"
MODES = {"BZR_bond": ("sum", "discounted"), "COX2_bond": ("sum", "discounted"),
         "DHFR_bond": ("sum",), "QM9_bond": ("sum", "discounted"),
         "alchemy_full_bond": ("sum", "discounted")}
GROUPS = ("rs1", "rs2", "rs3")
METHODS = [*W.METHODS, "mcts"]
BUDGETS = (60, 240)
SEEDS = range(40)
SIZE, SUPPORT, LIMIT = 5, 2, 200
RUN_HEADER = ["dataset", "graph_limit", "max_size", "min_support", "weight_mode", "rho", "budget",
              "method", "seed", "fitness"]
OPT_HEADER = ["dataset", "weight_mode", "max_size", "min_support", "rho", "pool_size",
              "optimum_fitness", "optimum_edges"]


def rho_of(collection: str, mode: str) -> float:
    if mode != "discounted":
        return W.RHO
    with RHO_TABLE.open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["collection"] == collection and r["calibration_rho"] != "":
                return float(r["calibration_rho"])
    raise SystemExit(f"[refused] no calibrated discount for {collection} in {RHO_TABLE.name}")


def jobs_of(collection: str, group: str) -> list[tuple]:
    return [(m, SIZE, b, mode, SUPPORT, s, False, rho_of(collection, mode), 0.0)
            for mode in MODES[collection] for b in BUDGETS for m in METHODS for s in SEEDS]


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def optimum(subset, stats, collection: str, mode: str, rho: float | None = None) -> dict:
    rho = rho_of(collection, mode) if rho is None else rho
    params = W.params_for(SIZE, BUDGETS[0], mode, SUPPORT, False, rho, 0.0)
    pool = W.enumerate_pool(subset, stats, params, f"{collection} {mode}")
    info = W.landscape(pool, stats, params)
    return {"pool_size": info["pool_size"], "optimum_fitness": info["optimum_fitness"],
            "optimum_edges": info["optimum_edges"], "rho": rho}


def _optimum_task(args):
    stem, collection, mode = args
    graphs, _ = load_dataset(ROOT / "data" / f"{stem}.json")
    subset = graphs[:LIMIT]
    return stem, mode, optimum(subset, build_statistics(subset), collection, mode)


def append_optimum(stem: str, mode: str, o: dict) -> None:
    opt_path = OUT / "subset_optima.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    fresh = not opt_path.exists()
    with opt_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if fresh:
            writer.writerow(OPT_HEADER)
        writer.writerow([stem, mode, SIZE, SUPPORT, f"{o['rho']:g}", o["pool_size"],
                         f"{o['optimum_fitness']:.6f}", o["optimum_edges"]])
    print(f"  {stem} {mode}: F* = {o['optimum_fitness']:.6f} over {o['pool_size']} patterns", flush=True)


def optima_all(workers: int) -> int:
    """F* of every (subset, weighting) not yet in subset_optima.csv, one enumeration per process."""
    held = {(r["dataset"], r["weight_mode"]) for r in read_rows(OUT / "subset_optima.csv")}
    todo = [(f"{c}_{g}", c, m) for c in sorted(MODES) for g in GROUPS for m in MODES[c]
            if (f"{c}_{g}", m) not in held]
    print(f"[optima] {len(todo)} to compute, {len(held)} held", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as pool:
            for stem, mode, o in pool.map(_optimum_task, todo):
                append_optimum(stem, mode, o)
    return 0


def run(collection: str, group: str, workers: int) -> int:
    stem = f"{collection}_{group}"
    OUT.mkdir(parents=True, exist_ok=True)
    graphs, _ = load_dataset(ROOT / "data" / f"{stem}.json")
    if len(graphs) != LIMIT:
        raise SystemExit(f"[refused] {stem} has {len(graphs)} graphs, expected {LIMIT}; "
                         f"run scripts/make_random_subsets.py")
    subset = graphs[:LIMIT]
    stats = build_statistics(subset)
    opt_path = OUT / "subset_optima.csv"
    held = {(r["dataset"], r["weight_mode"]) for r in read_rows(opt_path)}
    for mode in MODES[collection]:
        if (stem, mode) in held:
            continue
        append_optimum(stem, mode, optimum(subset, stats, collection, mode))
    path = OUT / f"runs_{stem}.csv"
    done = {(r["weight_mode"], int(r["budget"]), r["method"], int(r["seed"])) for r in read_rows(path)}
    todo = [j for j in jobs_of(collection, group) if (j[3], j[2], j[0], j[5]) not in done]
    print(f"  {stem}: {len(todo)} runs to do, {len(done)} held", flush=True)
    if not todo:
        return 0
    fresh = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if fresh:
            writer.writerow(RUN_HEADER)
        with ProcessPoolExecutor(max_workers=workers, initializer=W._init,
                                 initargs=(subset, stats)) as pool:
            for spec, out in zip(todo, pool.map(W._job, todo, chunksize=2)):
                method, _size, budget, mode, _support, seed, _prune, rho, _q = spec
                writer.writerow([stem, LIMIT, SIZE, SUPPORT, mode, f"{rho:g}", budget, method, seed,
                                 f"{out[6]:.6f}"])
                handle.flush()
    return 0


def verify(workers: int) -> int:
    """Re-run recorded runs of the study on BZR_bond's first 200 graphs through this module's own
    path (pool, optimum, worker) and compare. Refuses on any difference."""
    import analyse_selector_supplement as A
    import run_selector_supplement as R
    configs = R.configurations(R.recorded_rows())
    graphs, _ = load_dataset(ROOT / "data" / "BZR_bond.json")
    subset = graphs[:LIMIT]
    stats = build_statistics(subset)
    fstar = A.optima()
    compared = 0
    for mode in MODES["BZR_bond"]:
        recorded_rho = configs[("BZR_bond", mode, SIZE, SUPPORT)]["rho"]   # the study's own discount
        o = optimum(subset, stats, "BZR_bond", mode, rho=recorded_rho)
        known = fstar[("BZR_bond", mode, SIZE, SUPPORT)]
        if abs(o["optimum_fitness"] - known) > 1e-6:
            raise SystemExit(f"[refused] F* of BZR_bond {mode}: {o['optimum_fitness']:.6f} here, "
                             f"{known:.6f} recorded")
        table = configs[("BZR_bond", mode, SIZE, SUPPORT)]["table"]
        specs = [(m, SIZE, b, mode, SUPPORT, s, False, o["rho"], 0.0)
                 for b in BUDGETS for m in W.METHODS for s in (0, 1, 2)]
        with ProcessPoolExecutor(max_workers=workers, initializer=W._init, initargs=(subset, stats)) as pool:
            for spec, out in zip(specs, pool.map(W._job, specs, chunksize=2)):
                recorded = table[spec[2]][spec[0]][spec[5]]
                if abs(out[6] - recorded) > 1e-6:
                    raise SystemExit(f"[refused] {spec}: {out[6]:.6f} here, {recorded:.6f} recorded")
                compared += 1
    print(f"[verify] F* and {compared} runs reproduce the recorded study (0 differ)")
    return 0 if compared else 1


def analyse() -> int:
    import analyse_selector_supplement as A
    optima = {(r["dataset"], r["weight_mode"]): float(r["optimum_fitness"])
              for r in read_rows(OUT / "subset_optima.csv")}
    cells = []
    for collection, modes in MODES.items():
        for group in GROUPS:
            stem = f"{collection}_{group}"
            rows = read_rows(OUT / f"runs_{stem}.csv")
            if not rows:
                continue
            table: dict = {}
            for r in rows:
                table.setdefault((r["weight_mode"], int(r["budget"]), r["method"]), {})[int(r["seed"])] = float(r["fitness"])
            for mode in modes:
                if (stem, mode) not in optima:
                    raise SystemExit(f"[refused] no optimum for {stem} {mode}")
                for key in ((mode, b, m) for b in BUDGETS for m in METHODS):
                    if len(table.get(key, {})) != len(SEEDS):
                        raise SystemExit(f"[refused] {stem} {key}: {len(table.get(key, {}))} of "
                                         f"{len(SEEDS)} seeds; run the cell to the end")
                race = [s for s in SEEDS if s % 2 == 0]
                pay = [s for s in SEEDS if s % 2 == 1]
                f_star = optima[(stem, mode)]
                race_mean = {m: statistics.mean(table[(mode, BUDGETS[0], m)][s] for s in race) for m in METHODS}
                pay_mean = {m: statistics.mean(table[(mode, BUDGETS[1], m)][s] for s in pay) for m in METHODS}
                pick = max(race_mean, key=race_mean.get)
                seven = max((m for m in METHODS if m != "mcts"), key=race_mean.get)
                best = max(pay_mean.values())
                row = {"collection": collection, "group": group, "weight_mode": mode,
                       "f_star": f"{f_star:.6f}", "picked": pick, "picked_seven": seven,
                       "best_fixed_method": max(pay_mean, key=pay_mean.get),
                       "gap_selector": A.gap(f_star, pay_mean[pick]),
                       "gap_selector_seven": A.gap(f_star, pay_mean[seven]),
                       "regret_selector": A.regret(best, pay_mean[pick])}
                for m in METHODS:
                    row[f"gap_bd_{m}"] = A.gap(f_star, pay_mean[m])
                cells.append(row)
    if not cells:
        raise SystemExit("[refused] no subset-race runs under " + str(OUT))
    rivals = [f"gap_bd_{m}" for m in METHODS]
    stats_rows = A.compare("all", cells, rivals, [f"fixed {m} at b_d" for m in METHODS])
    for name, data in (("subset_race_cells.csv", cells), ("subset_race_statistics.csv", stats_rows)):
        with (OUT.parent / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            for r in data:
                writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"[cells] {len(cells)}; selector mean gap {statistics.mean(c['gap_selector'] for c in cells):.3f}, "
          f"mean regret {statistics.mean(c['regret_selector'] for c in cells):.3f}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "plan"):
        p = sub.add_parser(name)
        p.add_argument("--collection", choices=sorted(MODES))
        p.add_argument("--group", choices=GROUPS)
        p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    v = sub.add_parser("verify")
    v.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    o = sub.add_parser("optima")
    o.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    sub.add_parser("analyse")
    args = ap.parse_args(argv)
    if args.command == "optima":
        return optima_all(args.workers)
    if args.command == "verify":
        return verify(args.workers)
    if args.command == "analyse":
        return analyse()
    targets = [(c, g) for c in sorted(MODES) for g in GROUPS
               if (args.collection in (None, c)) and (args.group in (None, g))]
    if args.command == "plan":
        for c, g in targets:
            print(f"{c}_{g}: {len(jobs_of(c, g))} runs, modes {MODES[c]}")
        print(f"total {sum(len(jobs_of(c, g)) for c, g in targets)} runs")
        return 0
    for c, g in targets:
        run(c, g, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
