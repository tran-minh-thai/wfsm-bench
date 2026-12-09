r"""Pareto front and selector picks on random graph subsets, from their pattern-pool dumps.

For each collection, the groups rs1, rs2, rs3 (scripts/make_random_subsets.py) are dumped by
scripts/dump_pool.py as <collection>_<group>. This reads those dumps, rebuilds the front of every
(size bound, minimum support) cell the study reports for the collection's first graphs, applies
the three selectors of the study (weighted scalarization, ideal point, max-min) and writes

    results-invariant/revision-2026-12-09/subset_fronts.csv          one row per group and cell
    results-invariant/revision-2026-12-09/subset_fronts_summary.csv  one row per collection and group

The first-graphs row of the summary ("first") is computed from the collection's own dump by the
same code, so the groups and the study's subset are compared like for like. With ``--check`` the
script recomputes the study's cells from that dump and refuses if they differ from
results/pareto_size_*.csv.

    python scripts/summarize_subset_fronts.py [--check]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_selection_measures as S   # noqa: E402

OUT = S.OUT
COLLECTIONS = ["BZR_bond", "COX2_bond", "DHFR_bond", "QM9_bond", "alchemy_full_bond"]
GROUPS = ["rs1", "rs2", "rs3"]


def cells_of(collection: str, stored: dict) -> list[tuple[int, int]]:
    return sorted({(int(r["size_bound"]), int(r["min_support"])) for r in stored[collection]})


def rows_for(stem: str, collection: str, group: str, cells: list[tuple[int, int]]) -> list[dict]:
    _header, patterns = S.read_dump(stem)
    out = []
    for bound, min_support in cells:
        pool, members = S.cell_front(patterns, bound, min_support)
        if not members:
            out.append({"collection": collection, "group": group, "size_bound": bound,
                        "min_support": min_support, "pool_size": len(pool), "front_size": 0})
            continue
        picks = S.original_picks(members)
        levels = sorted({m.k for m in members})
        top = levels[-1]
        row = {"collection": collection, "group": group, "size_bound": bound,
               "min_support": min_support, "pool_size": len(pool), "front_size": len(members),
               "front_levels": len(levels), "front_min_edges": levels[0], "front_max_edges": top}
        for name in ("weighted", "ideal", "maxmin"):
            m = members[picks[name]]
            row[f"{name}_edges"] = m.k
            row[f"{name}_at_max"] = int(m.k == top)
        out.append(row)
    return out


def summarize(rows: list[dict]) -> dict:
    live = [r for r in rows if r["front_size"] > 0]
    wide = [r for r in live if r["front_levels"] > 1]
    n = len(live)
    return {"cells": len(rows), "cells_with_front": n, "cells_wide_front": len(wide),
            "mean_front_size": round(sum(r["front_size"] for r in live) / n, 2) if n else "",
            "weighted_at_max": sum(r["weighted_at_max"] for r in wide),
            "ideal_at_max": sum(r["ideal_at_max"] for r in wide),
            "maxmin_at_max": sum(r["maxmin_at_max"] for r in wide)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--collections", nargs="*", default=COLLECTIONS)
    args = ap.parse_args()

    stored = S.stored_cells()
    all_rows, summary = [], []
    for collection in args.collections:
        cells = cells_of(collection, stored)
        reference = rows_for(collection, collection, "first", cells)
        if args.check:
            by_cell = {(int(r["size_bound"]), int(r["min_support"])): r for r in stored[collection]
                       if r["selector"] == "weighted"}
            bad = [c for c, r in zip(cells, reference)
                   if r["front_size"] != int(by_cell[c]["front_size"])
                   or r["weighted_edges"] != int(by_cell[c]["picked_edges"])]
            print(f"[check] {collection}: {len(cells)} cells recomputed, {len(bad)} differ")
            if bad:
                raise SystemExit(f"[refused] {collection}: {bad[:5]}")
        groups = {"first": reference}
        for group in GROUPS:
            stem = f"{collection}_{group}"
            if not list(S.DUMPS.glob(f"{stem}_n*_k6_s2.jsonl.gz")):
                print(f"[skip] {stem}: no dump yet")
                continue
            groups[group] = rows_for(stem, collection, group, cells)
        for group, rows in groups.items():
            all_rows += rows
            summary.append({"collection": collection, "group": group, **summarize(rows)})
    if not all_rows:
        raise SystemExit("[refused] nothing to write")
    fields = []
    for r in all_rows:
        fields += [k for k in r if k not in fields]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows, header in (("subset_fronts.csv", all_rows, fields),
                               ("subset_fronts_summary.csv", summary, list(summary[0]))):
        with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for r in summary:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
