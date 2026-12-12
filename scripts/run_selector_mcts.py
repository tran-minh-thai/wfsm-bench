r"""A Monte Carlo tree search in the race: the grid it needs, and the equal-cost runs of eight methods.

The racing selector compares M search methods. This adds an eighth, the tree search of
src/wfsmbench/baselines/mcts.py (after MCTSExtent, Mathonat et al. 2021), and repeats what the
selector's evaluation rests on with M = 8:

  grid   the tree search on every (configuration, budget, seed) the seven methods were run on, so
         the racing and paying tables have an eighth column (mcts_grid_runs.csv);
  T1, T2 the equal-cost rivals of docs/SUPPLEMENTARY_PROTOCOL.md, whose costs depend on M: the
         selector now costs b_d + 8 b_r per paying seed, so every fixed rule's long run and
         restarts, and successive halving's schedule, are redone for eight methods.
         Runs the earlier supplement already holds are reused (the same configuration, budget,
         method and seed is the same run); only the others are made (mcts_runs.csv).

``--equation-grid`` also runs the variant with the UCB of the paper's Equation 1 on the grid
(mcts_equation_grid_runs.csv), for a sensitivity check of the race alone. ``--equation-only`` runs
that variant and nothing else; ``--datasets`` limits it to the named collections, so a long grid
can be checkpointed collection by collection. Re-running resumes: a (configuration, budget, seed)
already in the file is skipped. ``scripts/analyse_mcts_equation.py`` reads the result.

``--equation-equal-cost`` makes what the equal-cost rivals need of the Equation 1 variant: its one
long run and its restarts (T1a, T1b), and the rounds of successive halving when the variant takes
the tree search's place among the eight methods (T2). The runs go to mcts_equation_runs.csv; the
other seven methods' runs are read from the files that hold them, and only those a different
survivor set newly needs are made. ``--datasets`` and ``--plan`` work as above.

Fitness is a deterministic count; no timing is written.

    python scripts/run_selector_mcts.py --plan
    python scripts/run_selector_mcts.py [--workers N] [--equation-grid]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_selector_supplement as R   # noqa: E402

OUT = ROOT / "results-invariant" / "revision-2026-12-09"
OLD = ROOT / "results-invariant" / "revision-2026-11-21" / "selector_supplement_runs.csv"
GRID = OUT / "mcts_grid_runs.csv"
GRID_EQUATION = OUT / "mcts_equation_grid_runs.csv"
EQUATION_RUNS = OUT / "mcts_equation_runs.csv"
EQUATION = "mcts_equation"


def configure() -> None:
    R.configure(OUT, "mcts_runs.csv", read_also=[OLD, GRID], extra_recorded=[GRID])


def grid_jobs(configs: dict, method: str) -> list[tuple]:
    """The recorded grid: every (budget, seed) the seven methods share in a configuration."""
    jobs = []
    for config, info in sorted(configs.items()):
        for budget, methods in sorted(info["table"].items()):
            seed_sets = {m: frozenset(s) for m, s in methods.items()}
            if len(set(seed_sets.values())) != 1:
                raise SystemExit(f"[refused] {config} budget {budget}: methods were run on different seeds")
            jobs += [(config, budget, method, seed) for seed in sorted(next(iter(seed_sets.values())))]
    return jobs


def equation_cells() -> tuple[dict, list[dict]]:
    """The cells of the repository form's eight-method table, the tree search renamed to the
    Equation 1 variant: same budgets, seeds and costs, so the equal-cost rivals line up."""
    R.configure(OUT, "mcts_runs.csv", read_also=[OLD, GRID, GRID_EQUATION, EQUATION_RUNS],
                extra_recorded=[GRID])
    configs = R.configurations(R.recorded_rows())
    cells = []
    for c in R.cells(configs):
        if "mcts" not in c["methods"] or len(c["methods"]) != 8:
            raise SystemExit(f"[refused] {c['config']} {c['cheap']}->{c['dear']}: expected eight "
                             f"methods including the tree search, got {c['methods']}")
        cells.append({**c, "methods": [EQUATION if m == "mcts" else m for m in c["methods"]]})
    return configs, cells


def equation_equal_cost_jobs(cells: list[dict]) -> dict[str, list[tuple]]:
    """T1a and T1b runs of the Equation 1 variant alone (the other methods' are held)."""
    plan = R.plan(cells)
    return {arm: sorted({j for j in items if j[2] == EQUATION}) for arm, items in plan.items()}


def equation_halving_needed(cells: list[dict]) -> list[tuple]:
    """The runs the next halving round of every unfinished cell needs, given what is held."""
    done = R.existing_runs()
    needed = []
    for c in cells:
        history, winner = R.halving_survivors(
            c, lambda b, m, s, cf=c["config"]: done.get(R.run_key(cf, b, m, s)))
        if winner is not None:
            continue
        _b0, rounds, _cost = R.halving_schedule(c)
        needed += [(c["config"], rounds[len(history) - 1], m, s)
                   for m in history[-1] for s in c["race"]]
    return needed


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--equation-grid", action="store_true")
    ap.add_argument("--equation-only", action="store_true",
                    help="run only the Equation 1 variant on the grid (implies --equation-grid)")
    ap.add_argument("--equation-equal-cost", action="store_true",
                    help="the Equation 1 variant's long run, restarts and halving rounds "
                         "(needs the grid of both forms)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--datasets", help="comma-separated collections to run (see the supplement runner)")
    ap.add_argument("--shard", help="write new runs to mcts_runs_<shard>.csv")
    args = ap.parse_args(argv)

    R.configure(OUT, "mcts_runs.csv", read_also=[OLD])
    seven = R.configurations(R.recorded_rows())
    if args.equation_only:
        args.equation_grid = True
        if not GRID.exists():
            raise SystemExit("[refused] the grid of the repository form is missing; pull it first")
        R.DATASETS = set(args.datasets.split(",")) if args.datasets else None
        R.READ_ALSO[:] = [OLD, GRID, GRID_EQUATION]
        jobs = grid_jobs(seven, "mcts_equation")
        print(f"[equation] {len(jobs)} runs on the grid, datasets {sorted(R.DATASETS) if R.DATASETS else 'all'}")
        if not args.plan:
            R.run_jobs(jobs, seven, args.workers, target=GRID_EQUATION)
        return 0
    if args.equation_equal_cost:
        for path in (GRID, GRID_EQUATION):
            if not path.exists():
                raise SystemExit(f"[refused] {path.name} is missing; run the grids first")
        R.DATASETS = set(args.datasets.split(",")) if args.datasets else None
        configs, cells = equation_cells()
        jobs = equation_equal_cost_jobs(cells)
        for arm, items in jobs.items():
            print(f"[equal-cost] {arm}: {len(items)} runs of {EQUATION}, budgets "
                  f"{sorted({j[1] for j in items})}", flush=True)
        if args.plan:
            held = R.existing_runs()
            fresh = {j for j in equation_halving_needed(cells) if R.run_key(*j) not in held}
            print(f"[equal-cost] t2: next round needs {len(fresh)} new runs "
                  f"(later rounds depend on the survivors)")
            return 0
        for round_index in range(5):
            needed = [j for j in equation_halving_needed(cells)
                      if R.DATASETS is None or j[0][0] in R.DATASETS]
            if not needed:
                break
            print(f"[t2] round {round_index + 1}: {len(set(needed))} runs", flush=True)
            R.run_jobs(needed, configs, args.workers, target=EQUATION_RUNS)
        print("[t1b]", flush=True)
        R.run_jobs(jobs["t1b"], configs, args.workers, target=EQUATION_RUNS)
        print("[t1a]", flush=True)
        R.run_jobs(jobs["t1a"], configs, args.workers, target=EQUATION_RUNS)
        return 0
    grid = grid_jobs(seven, "mcts")
    print(f"[grid] {len(grid)} runs of the tree search over {len(seven)} configurations")
    if args.plan and not GRID.exists():
        print("[plan] the equal-cost runs depend on the grid; plan them after it exists")
        return 0
    if not args.plan:
        R.READ_ALSO[:] = [OLD, GRID]
        R.run_jobs(grid, seven, args.workers, target=GRID)
        if args.equation_grid:
            R.READ_ALSO[:] = [OLD, GRID, GRID_EQUATION]
            R.run_jobs(grid_jobs(seven, "mcts_equation"), seven, args.workers, target=GRID_EQUATION)
    configure()
    # From here the table has eight methods, and the supplement's own phases do the rest.
    passed = [*(["--plan"] if args.plan else []), "--workers", str(args.workers)]
    for flag, value in (("--datasets", args.datasets), ("--shard", args.shard)):
        if value:
            passed += [flag, value]
    return R.main(passed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
