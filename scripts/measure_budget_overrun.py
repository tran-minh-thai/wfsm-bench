"""Replay the race runs and record how many distinct patterns each one really scored.

A run stops when the shared evaluator says its budget is spent, but the evaluator is asked
only between rounds: a method that scores a whole population or generation per round can
finish that round past the budget. The run files keep only the best fitness, so the overrun
cannot be read from them. This script replays every run of the selector races with the
evaluator instrumented, and writes per run:

* ``spent``: distinct patterns scored (the budget unit);
* ``fitness_replayed``: the reported best of the replay, which must equal the run file's
  fitness (the replay is refused otherwise -- a replay that does not reproduce the run says
  nothing about it);
* ``fitness_truncated``: the reported best over the frequent patterns among the first
  ``budget`` distinct scorings, i.e. the run as it would have ended had it stopped exactly at
  its budget. A deterministic run reaches that prefix unchanged, so no second search is needed.

It also writes truncated copies of the run files (same columns, fitness replaced), so the race
scorer can be run on them unchanged.

Counts and fitness only: no timing, so any machine gives the same output.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_selector as rs                                     # noqa: E402
import run_weight_mode as wm                                  # noqa: E402
from wfsmbench.io import load_dataset                         # noqa: E402
from wfsmbench.preprocess import build_statistics             # noqa: E402
from wfsmbench.pso import optimizer                           # noqa: E402

TRACE: list[tuple[float, bool]] = []
_original_score = optimizer.Evaluator.score


def _traced_score(self, particle):
    before = self.spent
    candidate = _original_score(self, particle)
    if self.spent > before:
        frequent = candidate.evaluation.support >= self._params.min_support
        TRACE.append((candidate.fitness, frequent))
    return candidate


optimizer.Evaluator.score = _traced_score

_DATA: dict[tuple[str, int], tuple] = {}


def _data(name: str, limit: int):
    key = (name, limit)
    if key not in _DATA:
        graphs, _ = load_dataset(ROOT / "data" / f"{name}.json")
        subset = graphs[:limit]
        _DATA[key] = (subset, build_statistics(subset))
    return _DATA[key]


def replay(row: dict) -> dict:
    subset, stats = _data(row["dataset"], int(row["graph_limit"]))
    wm._init(subset, stats)
    budget = int(row["budget"])
    spec = (row["method"], int(row["max_size"]), budget, row["weight_mode"],
            int(row["min_support"]), int(row["seed"]), bool(int(row["prune_infrequent"])),
            float(row["rho"]), 0.0)
    TRACE.clear()
    result = wm._job(spec)
    fitness = float(result[6])
    frequent_all = [f for f, ok in TRACE if ok]
    frequent_cut = [f for f, ok in TRACE[:budget] if ok]
    return {**row, "spent": len(TRACE),
            "fitness_replayed": f"{fitness:.6f}",
            "best_in_trace": f"{max(frequent_all, default=0.0):.6f}",
            "fitness_truncated": f"{max(frequent_cut, default=0.0):.6f}"}


def _key(row: dict) -> tuple:
    return tuple(str(row[k]) for k in ("_file", "dataset", "graph_limit", "weight_mode", "max_size",
                                       "min_support", "prune_infrequent", "rho", "budget", "method",
                                       "seed"))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results-invariant" / "budget-overrun-2026-12-17")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0, help="replay only the first N runs (probe)")
    ap.add_argument("--every", type=int, default=1,
                    help="replay only every N-th run, for a probe spread over all budgets")
    ap.add_argument("--runs", nargs="*", type=Path, default=None,
                    help="run files to replay instead of the race run files, e.g. "
                         "results-invariant/revision-2026-11-21/selector_supplement_runs.csv")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="replay only these collections now; the outputs are written once every "
                         "run is done")
    args = ap.parse_args(argv)

    if args.runs:
        paths = sorted(str(p.resolve()) for p in args.runs)
        missing = [p for p in paths if not Path(p).exists()]
        if missing:
            raise SystemExit(f"[refused] run file(s) not found: {missing}")
    else:
        paths = sorted({p for pattern in rs.ALL_PAIRS_RUNS for p in glob.glob(str(ROOT / pattern))})
    if not paths:
        raise SystemExit("[refused] no race run files found")
    rows, headers = [], {}
    for path in paths:
        with open(path, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            headers[Path(path).name] = list(reader.fieldnames or [])
            # the supplement's run file names the pruning flag "prune"
            rows += [{**r, "_file": Path(path).name,
                      **({} if "prune_infrequent" in r else {"prune_infrequent": r["prune"]})}
                     for r in reader]
    if args.every > 1:
        rows = rows[::args.every]
    if args.limit:
        rows = rows[:args.limit]
    # Resumable: every replayed run is appended to a journal as soon as it is done, and a run the
    # journal already holds is not replayed again. The outputs are written once all are done.
    args.out.mkdir(parents=True, exist_ok=True)
    journal = args.out / "runs_spent.partial.jsonl"
    done: dict[tuple, dict] = {}
    if journal.exists():
        lines = journal.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if number == len(lines):
                    # A line cut by an interruption: drop it, or the next append would follow it on
                    # the same line and corrupt the journal; its run is replayed again.
                    journal.write_text("".join(x + "\n" for x in lines[:-1]), encoding="utf-8",
                                       newline="\n")
                    break
                raise SystemExit(f"[refused] {journal.name} line {number} is not JSON")
            done[_key(record)] = record
    keys = [_key(r) for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit("[refused] two runs share a key; the journal could not tell them apart")
    planned = set(keys)
    if set(done) - planned:
        raise SystemExit(f"[refused] {journal.name} holds {len(set(done) - planned)} runs this plan "
                         f"does not contain; it belongs to another plan")
    todo = [r for r in rows if _key(r) not in done
            and (args.datasets is None or r["dataset"] in args.datasets)]
    print(f"[plan] {len(rows)} runs from {len(paths)} files; {len(done)} already in the journal, "
          f"{len(todo)} to replay now, {args.workers} workers", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool, \
                journal.open("a", encoding="utf-8", newline="\n") as handle:
            for count, result in enumerate(pool.map(replay, todo, chunksize=2), 1):
                handle.write(json.dumps(result, sort_keys=True) + "\n")
                handle.flush()
                done[_key(result)] = result
                if count % 500 == 0:
                    print(f"  {count} of {len(todo)} replayed", flush=True)
    # Checked on whatever is done so far, so a machine that does not reproduce the runs is stopped
    # after the first collection and not after the last.
    replayed = [done[k] for k in keys if k in done]
    mismatched = [r for r in replayed if abs(float(r["fitness_replayed"]) - float(r["fitness"])) > 1e-6
                  or abs(float(r["best_in_trace"]) - float(r["fitness"])) > 1e-6]
    print(f"[reproduction] {len(replayed) - len(mismatched)} of {len(replayed)} replays give the run file's "
          f"fitness both as reported and as the best frequent pattern of the trace")
    if mismatched:
        for r in mismatched[:5]:
            print("  ", {k: r[k] for k in ("_file", "method", "budget", "seed", "fitness",
                                           "fitness_replayed", "best_in_trace")})
        raise SystemExit("[refused] the replay does not reproduce the runs")

    missing = [k for k in keys if k not in done]
    if missing:
        print(f"[partial] {len(keys) - len(missing)} of {len(keys)} runs replayed; run again "
              f"(without --datasets, or with the rest) to finish")
        return 0
    # Column order of the source rows, so a resumed run writes the same bytes as an unbroken one.
    order = [c for c in rows[0]] + ["spent", "fitness_replayed", "best_in_trace", "fitness_truncated"]
    out = [{c: done[k][c] for c in order} for k in keys]

    columns = ["source_file"] + [c for c in out[0] if c != "_file"]
    with (args.out / "runs_spent.csv").open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for r in out:
            w.writerow({**{k: v for k, v in r.items() if k != "_file"}, "source_file": r["_file"]})
    by_file = defaultdict(list)
    for r in out:
        by_file[r["_file"]].append(r)
    truncated = args.out / "truncated_runs"
    truncated.mkdir(exist_ok=True)
    for name, rs_ in by_file.items():
        original = headers[name]
        with (truncated / name).open("w", encoding="utf-8", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=original, lineterminator="\n")
            w.writeheader()
            for r in rs_:
                w.writerow({**{k: r[k] for k in original}, "fitness": r["fitness_truncated"]})
    print(f"[ok] {args.out.name}: runs_spent.csv and "
          f"{len(by_file)} truncated run files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
