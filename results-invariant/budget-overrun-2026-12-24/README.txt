The equal-cost comparison with every run cut at its budget.

  python scripts/measure_budget_overrun.py \
      --runs results-invariant/revision-2026-11-21/selector_supplement_runs.csv \
      --out results-invariant/budget-overrun-2026-12-24
  python scripts/analyse_equal_cost_cut_at_budget.py \
      --race-runs results-invariant/budget-overrun-2026-12-17/truncated_runs \
      --supplement-runs results-invariant/budget-overrun-2026-12-24/truncated_runs/selector_supplement_runs.csv \
      --picks results-invariant/budget-overrun-2026-12-17/selector_regret_allpairs_cut_at_budget.csv \
      --fill-halving results-invariant/budget-overrun-2026-12-24/runs_spent.csv \
      --out results-invariant/budget-overrun-2026-12-24/equal_cost_cut_at_budget

runs_spent.csv: the 19170 supplement runs replayed with the evaluator instrumented, one row each:
distinct patterns scored (spent), the fitness of the replay, and the best frequent fitness among
the first `budget` of them (fitness_truncated). progress.log states the reproduction check per
collection, 19170 of 19170 at the end. Replayed on the measurement machine at commit 5f1a61a
(Windows, Python 3.12.10).
truncated_runs/: the supplement's run file with fitness replaced by fitness_truncated.
equal_cost_cut_at_budget/: the three tables of analyse_selector_supplement.py on the cut runs.
Cutting the runs changes the survivors of some halving rounds, so 130 runs nobody had made were
added (halving_runs_cut_at_budget.csv, added_halving_runs_spent.csv) on the development machine
(macOS arm64), where the 130 recorded runs repeated as a control all agreed.

On the untruncated inputs the second command reproduces the three tables of revision-2026-11-21
byte for byte. Hyperband and tree-search runs are not covered.
Counts and fitness values only, no timings.
