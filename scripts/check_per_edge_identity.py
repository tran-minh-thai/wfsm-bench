"""Check the per-edge identity on the enumerated pools, from the fitness code itself.

With the anchors in use (ATW against L*w_max in ``sum``, against w_max in ``per_edge``, and the
same factor n on WSUP), a pattern with k <= L edges has

    F_pe(g; gamma) = (L / k) * F_sum(g; gamma * k / L).

Both sides are computed here by calling ``wfsmbench.measure.fitness.fitness`` on the stored
evaluations, so the check reads the code that ran, not a restatement of it. Two things are
reported:

1. the largest absolute difference between the two sides over every pattern of every pool;
2. per cell (dataset, size bound K, support threshold): whether the candidate chain -- for
   each edge count k, the best pattern under F_sum at gamma*k/L, then the k that maximizes
   (L/k) times that value -- returns exactly the per_edge optimum (score, pattern, edge
   count), and whether that optimum coincides with the sum optimum at gamma.

Counts and scores only; any machine gives the same output.
"""

from __future__ import annotations

import csv
import glob
import gzip
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from wfsmbench.config import Params                      # noqa: E402
from wfsmbench.io import load_dataset                    # noqa: E402
from wfsmbench.measure.evaluation import Evaluation      # noqa: E402
from wfsmbench.measure.fitness import fitness            # noqa: E402
from wfsmbench.preprocess import build_statistics        # noqa: E402

DUMPS = ROOT / "results-invariant" / "pool-dumps"
CELLS = ROOT / "results-invariant" / "revision-2026-12-09" / "hull_edge_ties.csv"
OUT = ROOT / "results-invariant" / "per-edge-identity-2026-12-17"
TOL = 1e-9


def main() -> int:
    with CELLS.open(encoding="utf-8", newline="") as handle:
        cells = list(csv.DictReader(handle))
    datasets = sorted({c["dataset"] for c in cells})
    worst = 0.0
    compared = 0
    reproduced = 0
    rows = []
    for name in datasets:
        paths = sorted(glob.glob(str(DUMPS / f"{name}_n*_k6_s2.jsonl.gz")))
        if len(paths) != 1:
            raise SystemExit(f"[refused] {len(paths)} dumps for {name}")
        with gzip.open(paths[0], "rt", encoding="utf-8") as handle:
            header = json.loads(handle.readline())
            patterns = [json.loads(line) for line in handle]
        graphs, _ = load_dataset(ROOT / "data" / f"{name}.json")
        stats = build_statistics(graphs[:header["graphs"]])
        L = header["size_reference"]
        base = Params(size_reference=L, max_nodes=header["bound"], max_edges=header["bound"])
        gamma = base.gamma

        def F(p, mode, g):
            ev = Evaluation(support=p["support"], atw=p["atw"], wsup=p["wsup"])
            return fitness(ev, p["v"], p["k"], stats, replace(base, weight_mode=mode, gamma=g))

        # The dump's stored score must be F_sum at gamma, or the statistics rebuilt here are
        # not the ones the pool was scored with.
        for p in patterns:
            if abs(F(p, "sum", gamma) - p["fitness"]) <= TOL:
                reproduced += 1
            else:
                raise SystemExit(f"[refused] {name} {p['sig']}: stored fitness {p['fitness']} is "
                                 f"not F_sum {F(p, 'sum', gamma)}")
            lhs = F(p, "per_edge", gamma)
            rhs = (L / p["k"]) * F(p, "sum", gamma * p["k"] / L)
            worst = max(worst, abs(lhs - rhs))
            compared += 1

        for c in (c for c in cells if c["dataset"] == name):
            K, sigma = int(c["size_bound"]), int(c["min_support"])
            pool = [p for p in patterns if p["k"] <= K and p["v"] <= K and p["support"] >= sigma]
            pe = {p["sig"]: F(p, "per_edge", gamma) for p in pool}
            top_pe = max(pe.values())
            pe_opt = sorted(s for s, f in pe.items() if top_pe - f <= TOL)
            chain = {}
            for k in sorted({p["k"] for p in pool}):
                same = [p for p in pool if p["k"] == k]
                vals = {p["sig"]: F(p, "sum", gamma * k / L) for p in same}
                best = max(vals.values())
                chain[k] = ((L / k) * best, sorted(s for s, f in vals.items() if best - f <= TOL))
            chain_top = max(v for v, _ in chain.values())
            chain_opt = sorted(s for v, sigs in chain.values() if chain_top - v <= TOL for s in sigs)
            sm = {p["sig"]: F(p, "sum", gamma) for p in pool}
            top_sum = max(sm.values())
            sum_opt = sorted(s for s, f in sm.items() if top_sum - f <= TOL)
            edges = {p["sig"]: p["k"] for p in pool}
            rows.append({
                "dataset": name, "size_bound": K, "min_support": sigma, "pool": len(pool),
                "per_edge_optimum_edges": "|".join(str(edges[s]) for s in pe_opt),
                "chain_score_matches": int(abs(chain_top - top_pe) <= TOL),
                "chain_patterns_match": int(chain_opt == pe_opt),
                "sum_optimum_edges": "|".join(str(edges[s]) for s in sum_opt),
                "per_edge_equals_sum_optimum": int(pe_opt == sum_opt)})

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "chain_by_cell.csv").open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = {
        "patterns_compared": compared, "stored_fitness_reproduced": reproduced,
        "largest_identity_difference": worst, "cells": len(rows),
        "chain_score_matches": sum(r["chain_score_matches"] for r in rows),
        "chain_patterns_match": sum(r["chain_patterns_match"] for r in rows),
        "per_edge_equals_sum_optimum": sum(r["per_edge_equals_sum_optimum"] for r in rows),
        "tolerance": TOL}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
