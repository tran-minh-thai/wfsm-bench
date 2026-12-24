r"""Scaled-sum selector on the exhaustively enumerated fronts.

For every configuration of results-invariant/revision-2026-12-09/front_membership.csv the front is
rebuilt from the pool dump exactly as scripts/run_selection_measures.py builds it (objectives WSUP,
ATW and -(v+k); one representative per distinct objective vector). Each objective is min-max
rescaled by its range on the front (a flat objective maps to 1, as in the parameter-free
selectors), and the selector picks the member with the largest weighted sum of the three rescaled
objectives: weight 1 on WSUP and ATW, and 0.5, 1 or 2 on size. Ties go to the member whose
objective vector is largest in lexicographic order, which is the first of the front as it is
sorted.

Before any pick is counted, the rebuilt front must reproduce the stored row of every
configuration: pool size, front size, edge levels and the edge count picked by each of the three
stored selectors. One refusal stops the run.

    python scripts/run_scaled_sum_selector.py

Writes results-invariant/revision-2026-12-24/scaled_sum_selector.csv (one row per configuration
and size weight) and scaled_sum_selector.provenance.json. Counts only; nothing depends on the
machine.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_selection_measures as M                       # noqa: E402
from wfsmbench.measure.pareto import bounds_of, normalize  # noqa: E402

MEMBERSHIP = ROOT / "results-invariant" / "revision-2026-12-09" / "front_membership.csv"
OUT = ROOT / "results-invariant" / "revision-2026-12-24"
SIZE_WEIGHTS = (0.5, 1.0, 2.0)
WEIGHTS_ON_WEIGHT_TERMS = (1.0, 1.0)


def scaled_sum_pick(members: list, size_weight: float) -> tuple[int, int]:
    """(index of the pick, number of members sharing the largest sum)."""
    front = [(m.wsup, m.atw, -float(m.v + m.k)) for m in members]
    scaled = normalize(front, bounds_of(front))
    weights = WEIGHTS_ON_WEIGHT_TERMS + (size_weight,)
    sums = [sum(w * x for w, x in zip(weights, point)) for point in scaled]
    best = max(sums)
    pick = next(i for i, s in enumerate(sums) if s == best)   # first = lexicographically largest
    return pick, sum(s == best for s in sums)


def lexicographic_order_holds(members: list) -> bool:
    points = [(m.wsup, m.atw, -float(m.v + m.k)) for m in members]
    return all(points[i] > points[i + 1] for i in range(len(points) - 1))


def main() -> int:
    with MEMBERSHIP.open(encoding="utf-8", newline="") as handle:
        cells = list(csv.DictReader(handle))
    dumps: dict[str, list[dict]] = {}
    rows = []
    for cell in cells:
        dataset = cell["dataset"]
        if dataset not in dumps:
            dumps[dataset] = M.read_dump(dataset)[1]
        bound, min_support = int(cell["size_bound"]), int(cell["min_support"])
        pool, members = M.cell_front(dumps[dataset], bound, min_support)
        levels = sorted({m.k for m in members})
        picks = M.original_picks(members)
        stored = {"weighted": int(cell["weighted_edges"]), "ideal": int(cell["ideal_edges"]),
                  "maxmin": int(cell["maxmin_edges"])}
        problems = []
        if len(pool) != int(cell["pool_size"]):
            problems.append(f"pool {len(pool)} vs {cell['pool_size']}")
        if len(members) != int(cell["front_size"]):
            problems.append(f"front {len(members)} vs {cell['front_size']}")
        if len(levels) != int(cell["front_levels"]) or levels[-1] != int(cell["front_max_edges"]):
            problems.append(f"levels {levels} vs {cell['front_levels']} up to {cell['front_max_edges']}")
        for name, edges in stored.items():
            if members[picks[name]].k != edges:
                problems.append(f"{name} picks {members[picks[name]].k} edges, stored {edges}")
        if not lexicographic_order_holds(members):
            problems.append("front members are not in strictly decreasing lexicographic order")
        if problems:
            raise SystemExit(f"[refused] {dataset} bound {bound} support {min_support}: "
                             + "; ".join(problems))
        for weight in SIZE_WEIGHTS:
            index, tied = scaled_sum_pick(members, weight)
            m = members[index]
            rows.append({"dataset": dataset, "size_bound": bound, "min_support": min_support,
                         "front_size": len(members), "front_levels": len(levels),
                         "wide_front": int(len(levels) >= 3), "size_weight": weight,
                         "picked_edges": m.k, "picked_nodes": m.v, "front_max_edges": levels[-1],
                         "at_front_max": int(m.k == levels[-1]), "tied_at_best": tied,
                         "F_at_front_max": int(cell["weighted_at_max"])})
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "scaled_sum_selector.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[ok] {target.relative_to(ROOT).as_posix()}  ({len(rows)} rows, {len(cells)} configurations "
          f"reproduced)")
    for weight in SIZE_WEIGHTS:
        wide = [r for r in rows if r["size_weight"] == weight and r["wide_front"]]
        print(f"  size weight {weight}: largest edge count on {sum(r['at_front_max'] for r in wide)} "
              f"of {len(wide)} wide fronts; ties at the best sum on "
              f"{sum(r['tied_at_best'] > 1 for r in wide)}")

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    provenance = {
        "command": "python scripts/run_scaled_sum_selector.py",
        "git_commit": commit,
        "tree": "clean" if not dirty else f"MODIFIED ({len(dirty.splitlines())} files)",
        "script_sha256": sha(Path(__file__).resolve()),
        "inputs_sha256": {MEMBERSHIP.relative_to(ROOT).as_posix(): sha(MEMBERSHIP),
                          **{p.relative_to(ROOT).as_posix(): sha(p)
                             for p in sorted(M.DUMPS.glob("*_n*_k6_s2.jsonl.gz"))
                             if "_rs" not in p.name}},
        "output_sha256": {target.relative_to(ROOT).as_posix(): sha(target)},
        "python": platform.python_version(),
        "size_weights": list(SIZE_WEIGHTS),
    }
    (OUT / "scaled_sum_selector.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n",
                                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
