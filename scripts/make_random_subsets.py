r"""Random graph subsets of each collection, drawn with a fixed seed.

The studies use the first N graphs of a collection in file order. This draws, per collection, a
calibration group and several test subsets by seeded random draws, so the front and its
characterization can be repeated on graphs that were not chosen by position, and so a parameter
(the discount rho) can be chosen on one group and tested on others.

Scheme, per collection with n graphs (seed S = 20261209):
    permutation   numpy default_rng(S).permutation(n)
    calibration   the first 100 of the permutation, sorted
    test pool     the remaining n - 100 graphs
    test j        numpy default_rng(S + j).choice(test pool, 200, replace=False), sorted, j = 1, 2, 3
A test subset never contains a calibration graph. Test subsets overlap one another (a collection
of 405 graphs leaves 305 to draw 200 from).

Extended groups, for the two collections large enough to leave a fresh test pool (QM9_bond and
alchemy_full_bond), added for the comparison of two ways of choosing rho (docs/RHO_RULES.md):
    cal200        permutation[100:300], sorted: a second calibration group of 200 graphs
    test 4, 5, 6  numpy default_rng(S + j).choice(permutation[300:], 200, replace=False), j = 4, 5, 6
                  (none shares a graph with cal or cal200; rs1-rs3 are untouched)

Output
    results-invariant/random-subsets/<collection>_<group>.txt   original graph id, one per line, in
                                                              the order the derived collection uses
    results-invariant/random-subsets/random_subsets.csv         one row per group, with SHA-256
    data/<collection>_<group>.json    derived collection, graphs renumbered 0..n-1 in that order
    data/raw/<raw>_<group>/...        graph labels in the same order, when the collection has them
The derived files are generated, not tracked; this script rebuilds them from the seed.

    python scripts/make_random_subsets.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results-invariant" / "random-subsets"

SEED = 20261209
CALIBRATION = 100
TEST_SIZE = 200
TESTS = (1, 2, 3)
EXTENDED = ("QM9_bond", "alchemy_full_bond")
COLLECTIONS = {            # collection stem -> raw folder holding graph labels, or None
    "BZR_bond": "BZR", "COX2_bond": "COX2", "DHFR_bond": "DHFR",
    "QM9_bond": None, "alchemy_full_bond": None,
}


def draw(n: int) -> dict[str, list[int]]:
    permutation = np.random.default_rng(SEED).permutation(n)
    calibration = sorted(int(x) for x in permutation[:CALIBRATION])
    pool = np.array(sorted(int(x) for x in permutation[CALIBRATION:]))
    groups = {"cal": calibration}
    for j in TESTS:
        groups[f"rs{j}"] = sorted(int(x) for x in
                                  np.random.default_rng(SEED + j).choice(pool, TEST_SIZE, replace=False))
    return groups


def draw_extended(n: int) -> dict[str, list[int]]:
    permutation = np.random.default_rng(SEED).permutation(n)
    groups = {"cal200": sorted(int(x) for x in permutation[CALIBRATION:CALIBRATION + 200])}
    pool = np.array(sorted(int(x) for x in permutation[CALIBRATION + 200:]))
    for j in (4, 5, 6):
        groups[f"rs{j}"] = sorted(int(x) for x in
                                  np.random.default_rng(SEED + j).choice(pool, TEST_SIZE, replace=False))
    return groups


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [["collection", "group", "graphs", "seed", "overlap_with_first_200", "ids_sha256"]]
    for stem, raw in COLLECTIONS.items():
        data = json.loads((ROOT / "data" / f"{stem}.json").read_text(encoding="utf-8"))
        graphs = data["graphs"]
        position = {g["id"]: i for i, g in enumerate(graphs)}
        if sorted(position) != list(range(len(graphs))):
            raise SystemExit(f"[refused] {stem}: graph ids are not 0..n-1 in file order; "
                             f"the labels file would not line up")
        labels = None
        if raw:
            labels = (ROOT / "data" / "raw" / raw / f"{raw}_graph_labels.txt").read_text().split()
            if len(labels) != len(graphs):
                raise SystemExit(f"[refused] {stem}: {len(labels)} labels for {len(graphs)} graphs")
        drawn = draw(len(graphs))
        if stem in EXTENDED:
            drawn.update(draw_extended(len(graphs)))
        for group, ids in drawn.items():
            (OUT / f"{stem}_{group}.txt").write_text("\n".join(map(str, ids)) + "\n")
            derived = {**data, "name": f"{data['name']}_{group}",
                       "graphs": [{**graphs[position[i]], "id": new} for new, i in enumerate(ids)]}
            (ROOT / "data" / f"{stem}_{group}.json").write_text(
                json.dumps(derived, separators=(",", ":")), encoding="utf-8")
            if labels is not None:
                folder = ROOT / "data" / "raw" / f"{raw}_{group}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{raw}_{group}_graph_labels.txt").write_text(
                    "\n".join(labels[i] for i in ids) + "\n")
            digest = hashlib.sha256(("\n".join(map(str, ids)) + "\n").encode()).hexdigest()
            rows.append([stem, group, len(ids), SEED, len(set(ids) & set(range(200))), digest])
            print(f"{stem:20s} {group:4s} {len(ids)} graphs, {rows[-1][4]} of them among the "
                  f"first 200", flush=True)
    with (OUT / "random_subsets.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
