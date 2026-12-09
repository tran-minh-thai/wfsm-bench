r"""Enumerate one frequent-pattern pool once and keep it, host sets included.

Several analyses need the members of the enumerated pools, not only the counts the enumeration
prints: which graphs contain a pattern (class-contrast measures), the size of every pattern and its
weights (alternative selection measures), the exact points of the non-dominated front (ties on the
hull). The enumeration is the expensive step and it is machine independent, so it is done here once
per collection and the analyses read the dump.

The pool is produced by `mine_exhaustive` itself. The only addition is a recorder around the
matcher that remembers, for each pattern signature, the host graphs holding at least one embedding
and the number of embeddings in each. Nothing the enumeration computes depends on the recorder.

Output: results-invariant/pool-dumps/<dataset>_n<graphs>_k<bound>_s<support>.jsonl.gz
    line 1   header: provenance, per-graph total edge weight, class label per graph (when the
             collection has a graph-label file), objective anchors
    line 2+  one pattern per line: signature, nodes, edges, support, atw, wsup, fitness,
             hosts [[graph id, embeddings], ...]

    python scripts/dump_pool.py --dataset BZR_bond --raw BZR --graph-limit 200 --bound 6
    python scripts/dump_pool.py --dataset Cuneiform --raw Cuneiform --graph-limit 60 --bound 6
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wfsmbench.baselines import mine_exhaustive                  # noqa: E402
from wfsmbench.config import STUDY_SIZE_REFERENCE, Params        # noqa: E402
from wfsmbench.core.signature import canonical_signature         # noqa: E402
from wfsmbench.io import load_dataset                            # noqa: E402
from wfsmbench.preprocess import build_statistics                # noqa: E402
import wfsmbench.pso.optimizer as optimizer                      # noqa: E402

OUT = ROOT / "results-invariant" / "pool-dumps"


def class_labels(raw: str | None, count: int) -> list[int] | None:
    """Graph labels of a TUDataset collection, in graph order, or None when it has none."""
    if not raw:
        return None
    path = ROOT / "data" / "raw" / raw / f"{raw}_graph_labels.txt"
    if not path.exists():
        return None
    values = [int(x) for x in path.read_text().split()]
    return values[:count]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="dataset JSON stem in data/")
    ap.add_argument("--raw", default=None, help="folder of data/raw with the graph labels")
    ap.add_argument("--graph-limit", type=int, required=True)
    ap.add_argument("--bound", type=int, default=6)
    ap.add_argument("--min-support", type=int, default=2)
    args = ap.parse_args()

    graphs, _ = load_dataset(ROOT / "data" / f"{args.dataset}.json")
    subset = graphs[:args.graph_limit]
    stats = build_statistics(subset)
    params = Params(min_support=args.min_support, max_nodes=args.bound, max_edges=args.bound,
                    size_reference=STUDY_SIZE_REFERENCE)

    hosts_of: dict[str, list[list[int]]] = {}
    original = optimizer.match_database

    def recording(pattern, hosts):
        result = original(pattern, hosts)
        hosts_of[canonical_signature(pattern)] = [[gid, len(e)] for gid, e in sorted(result.items())]
        return result

    optimizer.match_database = recording
    started = time.perf_counter()
    try:
        pool = mine_exhaustive(subset, stats, params).pool
    finally:
        optimizer.match_database = original
    seconds = time.perf_counter() - started
    print(f"[mine] {len(pool)} patterns in {seconds:.1f}s", flush=True)

    labels = class_labels(args.raw, len(subset))
    totals = {(g.graph_id if g.graph_id is not None else i):
              round(sum(w for _, w in g.edges.values()), 9) for i, g in enumerate(subset)}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts"],
                           capture_output=True, text=True).stdout.strip()
    header = {
        "dataset": args.dataset, "graphs": len(subset), "bound": args.bound,
        "min_support": args.min_support, "size_reference": STUDY_SIZE_REFERENCE,
        "patterns": len(pool), "seconds": round(seconds, 1),
        "graph_total_weight": totals,
        "class_labels": labels,
        "command": ["python", "scripts/dump_pool.py", *sys.argv[1:]], "commit": commit,
        "tree": "clean" if not dirty else "MODIFIED",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "platform": platform.platform(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.dataset}_n{len(subset)}_k{args.bound}_s{args.min_support}.jsonl.gz"
    # Enumeration order is kept: which of several patterns sharing an objective vector is the
    # front's representative depends on it (scripts/run_pareto_size.py).
    with gzip.GzipFile(path, "wb", mtime=0) as raw_out:
        out = lambda obj: raw_out.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
        out(header)
        for c in pool:
            p = c.particle.pattern
            out({"sig": c.signature, "v": p.num_nodes(), "k": p.num_edges(),
                 "support": c.evaluation.support, "atw": c.evaluation.atw,
                 "wsup": c.evaluation.wsup, "fitness": c.fitness,
                 "hosts": hosts_of[c.signature]})
    print(f"[ok] {path.relative_to(ROOT).as_posix()}  tree={header['tree']}")
    return 0


if __name__ == "__main__":
    from keep_awake import keep_awake
    sys.path.insert(0, str(ROOT / "scripts"))
    keep_awake()
    raise SystemExit(main())
