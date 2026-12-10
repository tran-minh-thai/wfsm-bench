"""Random subsets: reproducible, disjoint from the calibration group, labels aligned."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_random_subsets as M                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "results-invariant" / "random-subsets"
PREPARED = all((ROOT / "data" / f"{c}.json").exists() for c in M.COLLECTIONS) \
    and (ROOT / "data" / "raw" / "BZR" / "BZR_graph_labels.txt").exists()
needs_data = pytest.mark.skipif(not PREPARED, reason="collections not prepared (scripts/prepare_datasets.py)")


@pytest.mark.parametrize("n", [405, 467, 5000])
def test_calibration_and_test_groups_are_disjoint_and_sized(n):
    groups = M.draw(n)
    assert set(groups) == {"cal", "rs1", "rs2", "rs3"}
    assert len(groups["cal"]) == M.CALIBRATION and len(set(groups["cal"])) == M.CALIBRATION
    for name in ("rs1", "rs2", "rs3"):
        assert len(groups[name]) == M.TEST_SIZE == len(set(groups[name]))
        assert not set(groups[name]) & set(groups["cal"]), name
        assert groups[name] == sorted(groups[name])
    assert groups["rs1"] != groups["rs2"]


def test_the_draw_is_a_function_of_the_seed_alone():
    assert M.draw(405) == M.draw(405)


@needs_data
def test_the_recorded_id_lists_are_the_ones_the_seed_draws():
    manifest = list(csv.DictReader((RECORD / "random_subsets.csv").open(encoding="utf-8")))
    assert len(manifest) == 28   # 5 collections x 4 groups, plus 4 extended groups x 2 collections
    checked = 0
    for row in manifest:
        ids = (RECORD / f"{row['collection']}_{row['group']}.txt").read_text().split()
        assert hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() == row["ids_sha256"]
        n = len(json.loads((ROOT / "data" / f"{row['collection']}.json").read_text())["graphs"])
        drawn = M.draw(n)
        if row["collection"] in M.EXTENDED:
            drawn.update(M.draw_extended(n))
        assert [int(x) for x in ids] == drawn[row["group"]]
        checked += 1
    assert checked == 28


@needs_data
def test_derived_labels_follow_the_derived_graph_order():
    raw = (ROOT / "data" / "raw" / "BZR" / "BZR_graph_labels.txt").read_text().split()
    ids = [int(x) for x in (RECORD / "BZR_bond_rs1.txt").read_text().split()]
    derived = (ROOT / "data" / "raw" / "BZR_rs1" / "BZR_rs1_graph_labels.txt").read_text().split()
    assert derived == [raw[i] for i in ids]
    data = json.loads((ROOT / "data" / "BZR_bond_rs1.json").read_text())
    assert [g["id"] for g in data["graphs"]] == list(range(M.TEST_SIZE))


@needs_data
def test_a_misaligned_labels_file_would_be_caught():
    raw = (ROOT / "data" / "raw" / "BZR" / "BZR_graph_labels.txt").read_text().split()
    ids = [int(x) for x in (RECORD / "BZR_bond_rs1.txt").read_text().split()]
    shifted = [raw[i] for i in ids[1:]] + [raw[ids[0]]]
    derived = (ROOT / "data" / "raw" / "BZR_rs1" / "BZR_rs1_graph_labels.txt").read_text().split()
    assert shifted != derived
