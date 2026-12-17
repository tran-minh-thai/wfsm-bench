r"""Does the transfer term explain where racing beats one long run at equal cost?

For every scored race (configuration, ordered budget pair, disjoint seeds) this estimates the
transfer term D of the regret bound on the paying seeds alone (the odd seeds, which the race
does not see): the method best at the racing budget b_r is compared with the method best at
the paying budget b_d, both at b_d, as a percentage of the best b_d mean,

    D = 100 (F_d(m_d) - F_d(m_r)) / F_d(m_d),   m_d = argmax F_d,   m_r = argmax F_r,

F_b being a method's mean fitness at budget b over the odd seeds. When several methods tie for
the best at b_r, D_max takes the worst of them and D_min the best; the bound uses the worst.

Beside it, the equal-cost advantage of racing in the same race: the gap to the exhaustive
optimum of the best equal-cost fixed rule (lowest mean gap over the 61 races, as the manuscript
chooses it) minus the selector's gap, from the supplement's per-race artefact.

Then per dataset the mean D and mean advantage, and over the 16 configurations (means over
their races) the Pearson coefficient with a Fisher-z 95% interval and the Spearman coefficient.
Counts only: nothing here depends on the machine.

    python scripts/measure_transfer_term.py

Writes results-invariant/revision-2026-12-17/transfer_term_{cells,by_dataset,correlation}.csv.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_selector as S   # noqa: E402

SUPPLEMENT = ROOT / "results-invariant" / "revision-2026-11-21" / "selector_supplement_cells.csv"
OUT = ROOT / "results-invariant" / "revision-2026-12-17"


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def transfer_rows() -> list[dict]:
    paths = sorted({p for pattern in S.ALL_PAIRS_RUNS for p in glob.glob(str(ROOT / pattern))})
    cells = S.load(paths)
    out = []
    for key in sorted(cells):
        budgets = sorted(cells[key])
        if len(budgets) < 2:
            continue
        for cheap, dear in S.budget_pairs(budgets, True):
            methods = sorted(set(cells[key][cheap]) & set(cells[key][dear]))
            seeds = S.scoring_seeds(cells, key, cheap, dear, methods)
            if len(seeds) < 4 or len(methods) < 2:
                continue
            odd = [s for s in seeds if s % 2 == 1]
            at_r = {m: S.mean_over(cells[key][cheap], m, odd) for m in methods}
            at_d = {m: S.mean_over(cells[key][dear], m, odd) for m in methods}
            best_d = max(at_d.values())
            if best_d <= 0:
                raise SystemExit(f"[refused] {key} {cheap}->{dear}: best paying mean {best_d} <= 0")
            top_r = max(at_r.values())
            tied = [m for m in methods if at_r[m] == top_r]
            losses = [100.0 * (best_d - at_d[m]) / best_d for m in tied]
            out.append({"dataset": key[0], "weight_mode": key[1], "max_size": key[2],
                        "min_support": key[3], "race_budget": cheap, "pay_budget": dear,
                        "odd_seeds": len(odd), "tied_at_race_budget": len(tied),
                        "d_max": max(losses), "d_min": min(losses)})
    return out


def best_equal_cost_rule(rows: list[dict]) -> str:
    rules = [c for c in rows[0] if c.startswith(("gap_a_", "gap_b_")) and not c.endswith("_random")]
    return min(rules, key=lambda c: statistics.mean(float(r[c]) for r in rows))


def fisher(r: float, n: int) -> tuple[float, float]:
    z, half = math.atanh(r), 1.959963984540054 / math.sqrt(n - 3)
    return math.tanh(z - half), math.tanh(z + half)


def provenance() -> dict:
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts"],
                           capture_output=True, text=True).stdout.strip()
    return {"command": ["python", "scripts/measure_transfer_term.py"], "commit": commit,
            "tree": "clean" if not dirty else f"MODIFIED ({len(dirty.splitlines())} files)",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "supplement_sha256": hashlib.sha256(SUPPLEMENT.read_bytes()).hexdigest(),
            "python": platform.python_version(), "platform": platform.platform()}


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    transfer = transfer_rows()
    supplement = read(SUPPLEMENT)
    rule = best_equal_cost_rule(supplement)
    adv = {(r["dataset"], r["weight_mode"], int(r["max_size"]), int(r["min_support"]),
            int(r["race_budget"]), int(r["pay_budget"])):
           float(r[rule]) - float(r["gap_selector"]) for r in supplement}
    keys = {(t["dataset"], t["weight_mode"], t["max_size"], t["min_support"], t["race_budget"],
             t["pay_budget"]) for t in transfer}
    if keys != set(adv):
        raise SystemExit(f"[refused] {len(keys)} races here, {len(adv)} in the supplement; "
                         f"they differ in {len(keys ^ set(adv))}")
    for t in transfer:
        t["advantage"] = adv[(t["dataset"], t["weight_mode"], t["max_size"], t["min_support"],
                              t["race_budget"], t["pay_budget"])]
        t["rule"] = rule[4:]

    by_dataset = defaultdict(list)
    by_config = defaultdict(list)
    for t in transfer:
        by_dataset[t["dataset"]].append(t)
        by_config[(t["dataset"], t["weight_mode"], t["max_size"], t["min_support"])].append(t)
    dataset_rows = [{"dataset": d, "races": len(v), "configurations": len({(t["weight_mode"],
                     t["max_size"], t["min_support"]) for t in v}),
                     "mean_d_max": statistics.mean(t["d_max"] for t in v),
                     "mean_d_min": statistics.mean(t["d_min"] for t in v),
                     "mean_advantage": statistics.mean(t["advantage"] for t in v)}
                    for d, v in sorted(by_dataset.items())]
    corr_rows = []
    for column in ("d_max", "d_min"):
        xs = [statistics.mean(t[column] for t in v) for v in by_config.values()]
        ys = [statistics.mean(t["advantage"] for t in v) for v in by_config.values()]
        r = stats.pearsonr(xs, ys)
        low, high = fisher(float(r.statistic), len(xs))
        rho = stats.spearmanr(xs, ys)
        corr_rows.append({"d": column, "unit": "configuration", "n": len(xs),
                          "pearson": float(r.statistic), "pearson_ci_low": low,
                          "pearson_ci_high": high, "pearson_p": float(r.pvalue),
                          "spearman": float(rho.statistic), "spearman_p": float(rho.pvalue)})
    for row in dataset_rows:
        print(f"[{row['dataset']}] {row['races']} races: mean D {row['mean_d_max']:.3f} "
              f"(ties at best {row['mean_d_min']:.3f}), mean advantage {row['mean_advantage']:.3f}")
    for row in corr_rows:
        print(f"[{row['d']}] n={row['n']} Pearson {row['pearson']:.3f} "
              f"[{row['pearson_ci_low']:.3f}, {row['pearson_ci_high']:.3f}] p={row['pearson_p']:.3f}; "
              f"Spearman {row['spearman']:.3f} p={row['spearman_p']:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "transfer_term_cells.csv", transfer)
    write(OUT / "transfer_term_by_dataset.csv", dataset_rows)
    write(OUT / "transfer_term_correlation.csv", corr_rows)
    (OUT / "transfer_term.provenance.json").write_text(json.dumps(provenance(), indent=1) + "\n",
                                                        encoding="utf-8", newline="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
