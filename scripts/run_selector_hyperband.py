r"""Hyperband beside successive halving, at the racing selector's cost, on the same grid.

The selector races M methods on the even seeds at the cheap budget b_r and pays for the winner
at the dear budget b_d on the odd seeds. Successive halving spends the same total by starting
many methods small and halving. Hyperband (Li et al., JMLR 2018) runs several halving brackets
that differ in how small they start, so that a method that only shows its worth at a larger
budget is not discarded by a bracket that starts too small.

The arms here are fixed: the M search methods, not sampled configurations. A bracket always
holds all of them, so with eta = 2 bracket s starts the M methods at R / 2**s, keeps
ceil(M / 2**i) of them after rung i, and ends with ceil(M / 2**s) methods at R. The brackets are
s = floor(log2 M) down to 0, so the last one is a plain evaluation of all M at R. R is the
largest integer for which the three brackets, charged in full and without sharing the runs they
have in common, cost no more than the selector's M * b_r per racing seed. A bracket's winner is
the method with the best mean at R over the racing seeds, and the overall winner is the best of
the brackets' winners at R (ties by name); the winner is paid with the recorded runs at b_d.
Because every bracket ends at R and the last holds every method, the overall winner is the best
method at R; the earlier brackets matter for cost, not for the outcome, and the report says so.

Every run goes through scripts/run_weight_mode.py::_job with the recorded configuration's own
graph limit, rho and pruning flag; runs already held in the recorded table or in the earlier
supplement are reused, since the same (configuration, budget, method, seed) is the same run.
Fitness is a deterministic count; no timing is written.

    python scripts/run_selector_hyperband.py [--plan] [--workers N]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_selector_supplement as R   # noqa: E402

OUT = ROOT / "results-invariant" / "revision-2026-12-09"
OLD = ROOT / "results-invariant" / "revision-2026-11-21" / "selector_supplement_runs.csv"
RUNS_NAME = "hyperband_runs.csv"
ETA = 2


def rungs(m: int, bracket: int, r_max: int) -> list[tuple[int, int]]:
    """(number of methods, budget) per rung of one bracket: all m start at r_max / eta**bracket."""
    return [(math.ceil(m / ETA ** i), max(1, r_max // ETA ** (bracket - i))) for i in range(bracket + 1)]


def brackets(m: int) -> range:
    return range(int(math.floor(math.log(m, ETA) + 1e-9)), -1, -1)


def charged(m: int, r_max: int) -> int:
    """Cost per racing seed with every bracket paid in full."""
    return sum(n * b for s in brackets(m) for n, b in rungs(m, s, r_max))


def schedule(cell: dict) -> tuple[int, dict[int, list[tuple[int, int]]], int]:
    """(R, rungs of each bracket, charged cost of the whole cell); refuses if no R fits."""
    m, cheap, dear, n = len(cell["methods"]), cell["cheap"], cell["dear"], len(cell["race"])
    cap = m * cheap
    best = None
    for r_max in range(1, dear + 1):
        if charged(m, r_max) <= cap:
            best = r_max
    if best is None:
        raise SystemExit(f"[refused] no final budget fits the selector's cost in {cell['config']}")
    return best, {s: rungs(m, s, best) for s in brackets(m)}, n * charged(m, best) + n * dear


def winner(cell: dict, fitness) -> tuple[str | None, dict]:
    """The overall winner and each bracket's winner; (None, ...) when a run is missing.
    ``fitness(budget, method, seed)`` returns a float or None."""
    r_max, plan, _cost = schedule(cell)

    def mean(budget: int, method: str) -> float | None:
        values = [fitness(budget, method, seed) for seed in cell["race"]]
        return None if any(v is None for v in values) else sum(values) / len(values)

    by_bracket: dict[int, str] = {}
    for s, levels in plan.items():
        alive = list(cell["methods"])
        for i, (n_alive, budget) in enumerate(levels):
            if len(alive) != n_alive:
                raise AssertionError(f"bracket {s} rung {i} holds {len(alive)} methods, not {n_alive}")
            means = {m: mean(budget, m) for m in alive}
            if any(v is None for v in means.values()):
                return None, by_bracket
            ranked = sorted(alive, key=lambda m: (-means[m], m))
            if i + 1 < len(levels):
                alive = ranked[:levels[i + 1][0]]
            else:
                by_bracket[s] = ranked[0]
    finals = {m: mean(r_max, m) for m in set(by_bracket.values())}
    return sorted(finals, key=lambda m: (-finals[m], m))[0], by_bracket


def jobs(cell_list: list[dict]) -> list[tuple]:
    out = []
    for c in cell_list:
        _r, plan, _cost = schedule(c)
        budgets = {b for levels in plan.values() for _n, b in levels}
        out += [(c["config"], b, m, s) for b in budgets for m in c["methods"] for s in c["race"]]
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)
    R.configure(OUT, RUNS_NAME, read_also=[OLD])
    configs = R.configurations(R.recorded_rows())
    cell_list = R.cells(configs)
    todo = jobs(cell_list)
    have = R.existing_runs()
    recorded = lambda j: j[3] in configs[j[0]]["table"].get(j[1], {}).get(j[2], {})     # noqa: E731
    new = {j for j in todo if not recorded(j) and R.run_key(*j) not in have}
    print(f"[cells] {len(cell_list)}; runs needed {len(set(todo))}, "
          f"already held {len(set(todo)) - len(new)}, to run {len(new)}")
    print("[plan] R and charged cost per cell:", sorted({(schedule(c)[0], schedule(c)[2]) for c in cell_list})[:12])
    if args.plan:
        return 0
    reproduced = R.check_reproduction(configs, args.workers)
    R.run_jobs(sorted(new), configs, args.workers)
    R.write_provenance(argv, {"reproduced_runs": reproduced, "rows": len(R.existing_runs())})
    print(f"[done] {R.RUNS.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
