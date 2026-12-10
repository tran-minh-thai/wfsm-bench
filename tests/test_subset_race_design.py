"""Design of the subset race and of the extended random subsets (docs/RHO_RULES.md)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_random_subsets as M   # noqa: E402
import run_subset_race as X       # noqa: E402


def test_extended_groups_share_no_graph_with_either_calibration_group() -> None:
    n = 5000
    base, extra = M.draw(n), M.draw_extended(n)
    calibration = set(base["cal"]) | set(extra["cal200"])
    assert len(base["cal"]) == 100 and len(extra["cal200"]) == 200
    assert not set(base["cal"]) & set(extra["cal200"])
    for group in ("rs4", "rs5", "rs6"):
        assert len(extra[group]) == 200 and not set(extra[group]) & calibration
    assert extra == M.draw_extended(n)  # noqa, "the draw must be deterministic"
    assert set(base) == {"cal", "rs1", "rs2", "rs3"}, "the original groups must keep their names"


def test_every_cell_has_equal_racing_and_paying_seed_counts() -> None:
    race = [s for s in X.SEEDS if s % 2 == 0]
    pay = [s for s in X.SEEDS if s % 2 == 1]
    assert len(race) == len(pay) == 20


def test_run_counts_follow_the_design() -> None:
    per_mode = len(X.BUDGETS) * len(X.METHODS) * len(X.SEEDS)
    assert len(X.METHODS) == 8 and per_mode == 640
    for collection, modes in X.MODES.items():
        assert len(modes) in (1, 2)
    assert X.MODES["DHFR_bond"] == ("sum",), "DHFR_bond has no stable discount"
    total = sum(per_mode * len(m) for m in X.MODES.values()) * len(X.GROUPS)
    assert total == 17280
