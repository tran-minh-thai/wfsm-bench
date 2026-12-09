r"""How many patterns a run really scores, against the budget it was given, on each side of the race.

A search stops when its budget of distinct patterns is spent, and also earlier when several
consecutive rounds score nothing new. The racing protocol pays for a budget on each side: the
race runs on the even seeds and the bill is paid on the odd ones, with as many seeds on each
side. Whether the two sides really cost the same then depends on the number of patterns scored,
which this reads off the evaluator, and not on the nominal budget.

For every configuration of the selector table, every method and every budget it was recorded at,
a few even and a few odd seeds are re-run through the runner of the recorded runs
(`run_weight_mode._job`) with the evaluator observed. The observation changes nothing the search
does: the fitness of each re-run is compared with the recorded one and the script refuses on any
difference.

Counts of evaluations only; no timing is written.

    python scripts/measure_realized_evaluations.py [--seeds-per-side 2]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_selector_supplement as R              # noqa: E402
import run_weight_mode as W                      # noqa: E402
import wfsmbench.pso.optimizer as optimizer      # noqa: E402
from wfsmbench.io import load_dataset            # noqa: E402
from wfsmbench.preprocess import build_statistics  # noqa: E402

OUT = ROOT / "results-invariant" / "revision-2026-12-09"
_SEEN: list = []


def _init(subset, stats) -> None:
    W._init(subset, stats)
    original = optimizer.Evaluator.__init__

    def observed(self, *args, **kwargs):
        original(self, *args, **kwargs)
        _SEEN.append(self)

    optimizer.Evaluator.__init__ = observed


def _measured(spec):
    _SEEN.clear()
    out = W._job(spec)
    if len(_SEEN) != 1:
        raise RuntimeError(f"{len(_SEEN)} evaluators for one run of {spec[0]}")
    return out[6], _SEEN[0].spent, _SEEN[0].budget


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds-per-side", type=int, default=2)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    configs = R.configurations(R.recorded_rows())
    rows = []
    by_dataset = defaultdict(list)
    for config, info in sorted(configs.items()):
        for budget, methods in sorted(info["table"].items()):
            for method, seeds in sorted(methods.items()):
                even = [s for s in sorted(seeds) if s % 2 == 0][:args.seeds_per_side]
                odd = [s for s in sorted(seeds) if s % 2 == 1][:args.seeds_per_side]
                for side, group in (("race", even), ("pay", odd)):
                    for s in group:
                        by_dataset[config[0]].append((config, budget, method, s, side, seeds[s]))
    total = sum(len(v) for v in by_dataset.values())
    print(f"[plan] {total} runs over {len(configs)} configurations", flush=True)

    differ = []
    for dataset, group in sorted(by_dataset.items()):
        info0 = configs[group[0][0]]
        graphs, _ = load_dataset(ROOT / "data" / f"{dataset}.json")
        subset = graphs[:info0["graph_limit"]]
        stats = build_statistics(subset)
        specs = [(m, c[2], b, c[1], c[3], s, configs[c]["prune"], configs[c]["rho"], 0.0)
                 for c, b, m, s, _side, _f in group]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                                 initargs=(subset, stats)) as pool:
            for (c, b, m, s, side, want), (got, spent, budget) in zip(
                    group, pool.map(_measured, specs, chunksize=2)):
                if f"{got:.6f}" != f"{want:.6f}":
                    differ.append((c, b, m, s, want, got))
                rows.append({"dataset": c[0], "weight_mode": c[1], "max_size": c[2],
                             "min_support": c[3], "budget": b, "method": m, "seed": s,
                             "side": side, "evaluations": spent, "nominal_budget": budget,
                             "recorded_fitness": want})
        print(f"  {dataset}: {len(group)} runs", flush=True)
    print(f"[reproduction] {len(rows)} runs repeated, {len(differ)} differ in fitness")
    if differ or not rows:
        raise SystemExit(f"[refused] {differ[:3]}")

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "realized_evaluations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["method"], r["budget"])][r["side"]].append(r["evaluations"] / r["nominal_budget"])
    for (method, budget), sides in sorted(groups.items()):
        summary.append({"method": method, "budget": budget,
                        "race_runs": len(sides["race"]), "pay_runs": len(sides["pay"]),
                        "race_mean_share": statistics.mean(sides["race"]) if sides["race"] else "",
                        "pay_mean_share": statistics.mean(sides["pay"]) if sides["pay"] else "",
                        "race_min_share": min(sides["race"]) if sides["race"] else "",
                        "pay_min_share": min(sides["pay"]) if sides["pay"] else ""})
    with (OUT / "realized_evaluations_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        for r in summary:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    race = [r["evaluations"] / r["nominal_budget"] for r in rows if r["side"] == "race"]
    pay = [r["evaluations"] / r["nominal_budget"] for r in rows if r["side"] == "pay"]
    short = sum(1 for r in rows if r["evaluations"] < r["nominal_budget"])
    print(f"[done] runs {len(rows)}; share of the nominal budget actually spent: race mean "
          f"{statistics.mean(race):.4f}, pay mean {statistics.mean(pay):.4f}; "
          f"{short} runs stopped before the budget")

    import numpy
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    (OUT / "realized_evaluations.provenance.json").write_text(json.dumps({
        "command": ["python", "scripts/measure_realized_evaluations.py", *sys.argv[1:]],
        "commit": commit, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": numpy.__version__,
        "platform": platform.platform(), "seeds_per_side": args.seeds_per_side}, indent=1) + "\n",
        encoding="utf-8", newline="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
