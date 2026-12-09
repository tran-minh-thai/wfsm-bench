r"""Which graphs of each collection every study used, written down.

The studies take the first N graphs of a collection in file order, N recorded in the graph_limit
column of each result file. This reads those columns, resolves each N against the collection's
JSON, and writes the identifiers of the graphs, so a reader does not have to infer them.

Output: results-invariant/graphs-used/<dataset>_first<N>.txt (one graph identifier per line,
in file order) and graphs_used.csv (dataset, graph_limit, files that use it, count, first, last,
SHA-256 of the identifier list).

    python scripts/list_graphs_used.py
"""

from __future__ import annotations

import csv
import glob
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wfsmbench.io import load_dataset   # noqa: E402

OUT = ROOT / "results-invariant" / "graphs-used"


def main() -> int:
    uses: dict[tuple[str, int], set[str]] = defaultdict(set)
    for path in sorted(glob.glob(str(ROOT / "results*" / "**" / "*.csv"), recursive=True)):
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not {"dataset", "graph_limit"} <= set(reader.fieldnames):
                continue
            for r in reader:
                try:
                    uses[(r["dataset"], int(r["graph_limit"]))].add(Path(path).parent.name + "/" + Path(path).name)
                except ValueError:
                    continue
    if not uses:
        raise SystemExit("[refused] no result file carries dataset and graph_limit columns")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in sorted({d for d, _ in uses}):
        graphs, _ = load_dataset(ROOT / "data" / f"{dataset}.json")
        for limit in sorted(n for d, n in uses if d == dataset):
            if limit > len(graphs):
                raise SystemExit(f"[refused] {dataset}: graph_limit {limit} exceeds the {len(graphs)} graphs")
            ids = [g.graph_id if g.graph_id is not None else i for i, g in enumerate(graphs[:limit])]
            text = "".join(f"{i}\n" for i in ids)
            (OUT / f"{dataset}_first{limit}.txt").write_text(text, encoding="utf-8", newline="")
            rows.append({"dataset": dataset, "graph_limit": limit, "collection_size": len(graphs),
                         "files": len(uses[(dataset, limit)]), "first_id": ids[0], "last_id": ids[-1],
                         "ids_sha256": hashlib.sha256(text.encode()).hexdigest()})
    with (OUT / "graphs_used.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['dataset']:<20} first {r['graph_limit']:>5} of {r['collection_size']:>5}  ids {r['first_id']}..{r['last_id']}  used by {r['files']} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
