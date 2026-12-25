Budget overrun of the race runs, and the races rescored with every run cut at its budget.

  python scripts/measure_budget_overrun.py
  python scripts/run_selector.py --all-pairs \
      --runs results-invariant/budget-overrun-2026-12-17/truncated_runs/*.csv \
      --out results-invariant/budget-overrun-2026-12-17/selector_regret_allpairs_cut_at_budget.csv

measure_budget_overrun.py replays every row of the race run files (11 files, 11200 runs) with
the evaluator instrumented, and records the number of distinct patterns each run scored
(spent) and the best frequent fitness among the first `budget` of them (fitness_truncated).
replay.log states the reproduction check: 11200 of 11200 replays give the run file's fitness.
truncated_runs/ holds copies of the run files with fitness replaced by fitness_truncated.

Scope: the race run files only. The equal-cost supplement runs
(results-invariant/revision-2026-11-21/selector_supplement_runs.csv, budgets 18 to 1500)
were not replayed here; their replay is in results-invariant/budget-overrun-2026-12-24.
Run on the development machine (macOS arm64, Python 3.14.6); the outputs are counts and
fitness values, no timings.
