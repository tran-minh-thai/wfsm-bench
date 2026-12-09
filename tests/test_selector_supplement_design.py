"""The designs of the supplementary selector runs (docs/SUPPLEMENTARY_PROTOCOL.md, T1 and T2).

Checked on the selector table's own cells: successive halving never spends more than the race
it is compared with and starts from the largest budget that fits; the restart count is the
selector's cost divided by one paid run; the fresh seeds collide with no racing or paying seed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

R = pytest.importorskip("run_selector_supplement")


@pytest.fixture(scope="module")
def cells():
    try:
        configs = R.configurations(R.recorded_rows())
    except SystemExit:
        pytest.skip("the selector table's run files are not present")
    return R.cells(configs)


def _cost(cell, b0):
    """Cost of successive halving from b0, written out from the protocol: all M methods at b0,
    then the better half (rounded up) at twice the budget, and so on down to one, whose run at
    the paying budget is the last round; the paying seeds are the odd ones."""
    m, n = len(cell["methods"]), len(cell["race"])
    keep = [m]
    while keep[-1] > 1:
        keep.append(-(-keep[-1] // 2))
    rounds = [min(b0 * 2 ** j, cell["dear"]) for j in range(len(keep) - 1)]
    return n * sum(k * b for k, b in zip(keep, rounds)) + n * cell["dear"]


def _selector_cost(cell):
    return len(cell["methods"]) * len(cell["race"]) * cell["cheap"] + len(cell["pay"]) * cell["dear"]


def _with_eighth(cells):
    return [{**c, "methods": [*c["methods"], "mcts"]} for c in cells]


@pytest.mark.parametrize("eight", [False, True], ids=["seven methods", "eight methods"])
def test_halving_fits_the_race_budget_and_is_the_largest_that_does(cells, eight) -> None:
    assert len(cells) == 61
    for cell in (_with_eighth(cells) if eight else cells):
        b0, _rounds, cost = R.halving_schedule(cell)
        t_race = _selector_cost(cell)
        assert cost == _cost(cell, b0) <= t_race
        assert _cost(cell, b0 + 1) > t_race


@pytest.mark.parametrize("eight", [False, True], ids=["seven methods", "eight methods"])
def test_restarts_equal_the_selector_cost_over_one_paid_run(cells, eight) -> None:
    for cell in (_with_eighth(cells) if eight else cells):
        t_race = _selector_cost(cell)
        assert R.restarts(cell) == t_race // (len(cell["pay"]) * cell["dear"])
        assert R.b_equal(cell) * len(cell["pay"]) == t_race


def test_fresh_seeds_collide_with_nothing(cells) -> None:
    used = {s for c in cells for s in c["race"] + c["pay"]}
    fresh = {R.extra_seed(s, j) for c in cells for s in c["pay"] for j in range(1, R.restarts(c))}
    assert fresh and not fresh & used
    assert len(fresh) == len({(s, j) for c in cells for s in c["pay"] for j in range(1, R.restarts(c))})
