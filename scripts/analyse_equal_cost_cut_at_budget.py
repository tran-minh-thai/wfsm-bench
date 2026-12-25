r"""The equal-cost comparison with every run cut at its budget.

scripts/analyse_selector_supplement.py unchanged, pointed at truncated copies of its inputs:

* the race run files, as scripts/measure_budget_overrun.py writes them (fitness replaced by the
  best frequent pattern among the first `budget` distinct scorings);
* the supplement's run file, truncated the same way (measure_budget_overrun.py --runs ...);
* the races rescored on the truncated race files (run_selector.py --all-pairs --runs ...), so the
  pick each cell checks against is the pick of the cut race.

    python scripts/analyse_equal_cost_cut_at_budget.py \
        --race-runs results-invariant/budget-overrun-2026-12-17/truncated_runs \
        --supplement-runs results-invariant/budget-overrun-2026-12-24/truncated_runs/selector_supplement_runs.csv \
        --picks results-invariant/budget-overrun-2026-12-17/selector_regret_allpairs_cut_at_budget.csv \
        --out results-invariant/budget-overrun-2026-12-24/equal_cost_cut_at_budget

Cutting the runs can change which methods survive a round of successive halving, and the next
round then needs runs nobody made. --fill-halving makes them, replayed and cut at their budget by
the same function (measure_budget_overrun.replay), next to as many recorded runs repeated as a
control; without it a missing run is refused. They go to halving_runs_cut_at_budget.csv, with the
uncut fitness and the budget spent in added_halving_runs_spent.csv.

Writes selector_supplement_cells.csv, _configurations.csv and _statistics.csv into --out.
Pointed at the untruncated inputs it must reproduce the recorded tables byte for byte; the
self-check of the replay ticket runs exactly that.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_selector_supplement as A   # noqa: E402
import measure_budget_overrun as O        # noqa: E402
import run_selector_supplement as R       # noqa: E402


def fill_halving(spent: Path, workers: int) -> None:
    """Make the halving runs the cut rankings call for, one round at a time."""
    configs = R.configurations(R.recorded_rows())
    cell_list = R.cells(configs)
    with spent.open(newline="", encoding="utf-8") as handle:
        recorded = [r for r in csv.DictReader(handle)]
    made = []
    for _round in range(4):
        extra = R.existing_runs()

        def look(config, budget, method, seed):
            value = configs[config]["table"].get(budget, {}).get(method, {}).get(seed)
            return extra.get(R.run_key(config, budget, method, seed)) if value is None else value

        needed = set()
        for c in cell_list:
            history, winner = R.halving_survivors(c, lambda b, m, s, cf=c["config"]: look(cf, b, m, s))
            if winner is None:
                budget = R.halving_schedule(c)[1][len(history) - 1]
                needed |= {(c["config"], budget, m, s) for m in history[-1] for s in c["race"]
                           if look(c["config"], budget, m, s) is None}
        if not needed:
            break
        rows = [{"dataset": cf[0], "graph_limit": configs[cf]["graph_limit"], "max_size": cf[2],
                 "min_support": cf[3], "weight_mode": cf[1], "prune": int(configs[cf]["prune"]),
                 "rho": configs[cf]["rho"], "budget": b, "method": m, "seed": s,
                 "prune_infrequent": int(configs[cf]["prune"])}
                for cf, b, m, s in sorted(needed)]
        # Control: as many recorded runs of the same collections and budgets, repeated here.
        where = {(r["dataset"], str(r["budget"])) for r in rows}
        control = [r for r in recorded if (r["dataset"], r["budget"]) in where]
        control = control[::max(1, len(control) // len(rows))][:len(rows)]
        if not control:
            raise SystemExit("[refused] no recorded run at these budgets to repeat as a control")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            again = list(pool.map(O.replay, control, chunksize=2))
            new = list(pool.map(O.replay, rows, chunksize=2))
        differ = [r for r, a in zip(control, again)
                  if any(a[k] != r[k] for k in ("fitness_replayed", "fitness_truncated"))
                  or str(a["spent"]) != r["spent"]]
        print(f"[halving] round {_round + 1}: {len(new)} runs added; {len(control) - len(differ)} of "
              f"{len(control)} recorded runs repeated here agree")
        if differ:
            raise SystemExit("[refused] recorded runs do not reproduce here; nothing is added")
        made += new
        with R.RUNS.open("w", encoding="utf-8", newline="") as handle:
            w = csv.writer(handle, lineterminator="\n")
            w.writerow(R.HEADER)
            w.writerows([r["fitness_truncated"] if k == "fitness" else r[k] for k in R.HEADER]
                        for r in made)
    else:
        raise SystemExit("[refused] successive halving still incomplete after four rounds")
    if made:
        columns = R.HEADER[:-1] + ["spent", "fitness_replayed", "fitness_truncated"]
        with (R.OUT / "added_halving_runs_spent.csv").open("w", encoding="utf-8", newline="") as handle:
            w = csv.DictWriter(handle, columns, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            w.writerows(made)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--race-runs", type=Path, required=True,
                    help="folder holding the race run files (weight_mode_runs_*.csv)")
    ap.add_argument("--supplement-runs", type=Path, required=True)
    ap.add_argument("--picks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fill-halving", type=Path, metavar="RUNS_SPENT", default=None,
                    help="make the halving runs the cut rankings call for; the argument is the "
                         "runs_spent.csv of the supplement's replay, whose runs serve as control")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)
    race_dir, supplement = args.race_runs.resolve(), args.supplement_runs.resolve()
    if not sorted(race_dir.glob("weight_mode_runs_*.csv")):
        raise SystemExit(f"[refused] no weight_mode_runs_*.csv in {race_dir}")
    for path in (supplement, args.picks):
        if not path.exists():
            raise SystemExit(f"[refused] {path} does not exist")
    # The same file families as run_selector.ALL_PAIRS_RUNS, read from the given folder.
    R.ALL_PAIRS_RUNS[:] = [str(race_dir / Path(p).name) for p in R.ALL_PAIRS_RUNS]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    R.configure(out, "halving_runs_cut_at_budget.csv", read_also=[supplement])
    if args.fill_halving:
        fill_halving(args.fill_halving, args.workers)
    A.PICKS = args.picks.resolve()
    return A.main([])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
