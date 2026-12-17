r"""Is the file-order prefix of the two large molecular collections a typical sample?

Every run reads the first graphs of QM9 and alchemy_full in file order, and both files are
sorted (by molecule size among other things), so a prefix may be smaller than a random draw.
This compares, on the full raw collections, the mean vertex and bond counts of the first n
graphs with those of n graphs drawn uniformly at random (several seeds), and with the whole
collection. Counts only: nothing here depends on the machine.

Bonds are counted as the builder in wfsmbench.io.molecular counts them: undirected, without
self loops, one edge per atom pair.

    python scripts/measure_prefix_sample.py [--n 200] [--draws 20]

Writes results-invariant/revision-2026-12-17/prefix_vs_random.csv and its provenance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results-invariant" / "revision-2026-12-17"
COLLECTIONS = {"QM9": "QM9_bond", "alchemy_full": "alchemy_full_bond"}


def sizes(name: str) -> tuple[list[int], list[int]]:
    """Per-graph vertex and bond counts of one raw collection, in file order."""
    base = RAW / name
    indicator = [int(x) for x in (base / f"{name}_graph_indicator.txt").read_text().split()]
    graphs = max(indicator)
    vertices = [0] * graphs
    for g in indicator:
        vertices[g - 1] += 1
    pairs: dict[int, set[tuple[int, int]]] = defaultdict(set)
    with (base / f"{name}_A.txt").open() as handle:
        for line in handle:
            u, v = (int(x) for x in line.split(","))
            if u == v:
                continue
            g, h = indicator[u - 1], indicator[v - 1]
            if g != h:
                continue
            pairs[g].add((u, v) if u < v else (v, u))
    bonds = [len(pairs[g]) for g in range(1, graphs + 1)]
    return vertices, bonds


def summary(vertices: list[int], bonds: list[int], ids: list[int]) -> tuple[float, float]:
    return (statistics.fmean(vertices[i] for i in ids), statistics.fmean(bonds[i] for i in ids))


def check_against_build(name: str, vertices: list[int], bonds: list[int]) -> None:
    """The prefix counted here must be the prefix the experiments read."""
    built = json.loads((ROOT / "data" / f"{COLLECTIONS[name]}.json").read_text(encoding="utf-8"))
    for i, graph in enumerate(built["graphs"][:500]):
        if (len(graph["vertices"]), len(graph["edges"])) != (vertices[i], bonds[i]):
            raise SystemExit(f"[refused] {name} graph {i}: built {len(graph['vertices'])}/"
                             f"{len(graph['edges'])}, counted {vertices[i]}/{bonds[i]}")


def provenance(argv: list[str]) -> dict:
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts"],
                           capture_output=True, text=True).stdout.strip()
    raw = {}
    for name in COLLECTIONS:
        for suffix in ("graph_indicator", "A"):
            path = RAW / name / f"{name}_{suffix}.txt"
            raw[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"command": ["python", "scripts/measure_prefix_sample.py", *argv], "commit": commit,
            "tree": "clean" if not dirty else f"MODIFIED ({len(dirty.splitlines())} files)",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "python": platform.python_version(), "platform": platform.platform(), "raw_sha256": raw}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()
    out = []
    for name in COLLECTIONS:
        vertices, bonds = sizes(name)
        check_against_build(name, vertices, bonds)
        everything = list(range(len(vertices)))
        prefix = summary(vertices, bonds, everything[:args.n])
        whole = summary(vertices, bonds, everything)
        draws = [summary(vertices, bonds, random.Random(seed).sample(everything, args.n))
                 for seed in range(args.draws)]
        out.append({"collection": COLLECTIONS[name], "graphs_in_collection": len(vertices),
                    "n": args.n, "draws": args.draws,
                    "prefix_vertices_mean": round(prefix[0], 4), "prefix_bonds_mean": round(prefix[1], 4),
                    "random_vertices_mean": round(statistics.fmean(d[0] for d in draws), 4),
                    "random_vertices_min": round(min(d[0] for d in draws), 4),
                    "random_vertices_max": round(max(d[0] for d in draws), 4),
                    "random_bonds_mean": round(statistics.fmean(d[1] for d in draws), 4),
                    "random_bonds_min": round(min(d[1] for d in draws), 4),
                    "random_bonds_max": round(max(d[1] for d in draws), 4),
                    "collection_vertices_mean": round(whole[0], 4),
                    "collection_bonds_mean": round(whole[1], 4)})
        print(f"[{name}] {len(vertices)} graphs; first {args.n}: {prefix[0]:.2f} vertices, "
              f"{prefix[1]:.2f} bonds; random draws: {out[-1]['random_vertices_min']}-"
              f"{out[-1]['random_vertices_max']} vertices; whole: {whole[0]:.2f}/{whole[1]:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "prefix_vs_random.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    (OUT / "prefix_vs_random.provenance.json").write_text(
        json.dumps(provenance(sys.argv[1:]), indent=1) + "\n", encoding="utf-8", newline="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
