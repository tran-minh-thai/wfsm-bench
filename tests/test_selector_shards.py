"""A runs file split across machines: every shard is read, only the chosen collections are run."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_selector_supplement as R   # noqa: E402


def write(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(R.HEADER)
        writer.writerows(rows)


@pytest.fixture()
def restore():
    saved = (R.OUT, R.RUNS, R.BASE, list(R.READ_ALSO), R.DATASETS)
    yield
    R.OUT, R.RUNS, R.BASE, R.DATASETS = saved[0], saved[1], saved[2], saved[4]
    R.READ_ALSO[:] = saved[3]


def row(dataset, seed):
    return [dataset, 20, 5, 2, "sum", 0, 0.5, 60, "pso", seed, "0.5"]


def test_shards_of_the_runs_file_are_all_read(tmp_path, restore):
    R.configure(tmp_path, "runs.csv")
    write(tmp_path / "runs.csv", [row("A", 1), row("A", 2)])
    write(tmp_path / "runs_win.csv", [row("B", 3)])
    write(tmp_path / "other_win.csv", [row("C", 4)])          # a different file's shard is not ours
    assert len(R.existing_runs()) == 3
    R.RUNS = tmp_path / "runs_win2.csv"                       # a shard being written is read with the rest
    write(R.RUNS, [row("D", 5)])
    assert len(R.existing_runs()) == 4                        # runs.csv (2) + runs_win.csv (1) + this one (1)


def test_a_dataset_filter_leaves_the_others_unrun(tmp_path, restore, capsys, monkeypatch):
    R.configure(tmp_path, "runs.csv")
    R.DATASETS = {"A"}
    jobs = [((d, "sum", 5, 2), 60, "pso", 1) for d in ("A", "B")]
    configs = {j[0]: {"graph_limit": 20, "prune": False, "rho": 0.5} for j in jobs}
    monkeypatch.setattr(R, "load_dataset", lambda path: ([], None))
    monkeypatch.setattr(R, "build_statistics", lambda graphs: None)

    class Pool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def map(self, fn, specs, chunksize=1): return iter([])

    monkeypatch.setattr(R, "ProcessPoolExecutor", Pool)
    R.run_jobs(jobs, configs, 1)
    out = capsys.readouterr().out
    assert "A: 1 runs" in out and "B:" not in out
