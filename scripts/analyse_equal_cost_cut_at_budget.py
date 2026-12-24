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

Writes selector_supplement_cells.csv, _configurations.csv and _statistics.csv into --out.
Pointed at the untruncated inputs it must reproduce the recorded tables byte for byte; the
self-check of the replay ticket runs exactly that.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_selector_supplement as A   # noqa: E402
import run_selector_supplement as R       # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--race-runs", type=Path, required=True,
                    help="folder holding the race run files (weight_mode_runs_*.csv)")
    ap.add_argument("--supplement-runs", type=Path, required=True)
    ap.add_argument("--picks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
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
    R.configure(out, "selector_supplement_runs_none.csv", read_also=[supplement])
    A.PICKS = args.picks.resolve()
    return A.main([])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
