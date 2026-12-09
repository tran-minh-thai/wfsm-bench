"""Hyperband at the selector's cost: the schedule fits the cost, ends at R, and picks by the numbers.

The comparison with the racing selector is only at equal cost if the brackets, charged in full,
never exceed M * b_r per racing seed, and only a fair Hyperband if R is the largest integer that
fits. The winner is recomputed here from a made-up fitness table in which the answer is known;
a table in which the best method at R is not the best early shows the brackets cannot hide it.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_selector_hyperband as H   # noqa: E402

METHODS = ["a", "b", "c", "d", "e", "f", "g"]


def cell(cheap=60, dear=240, methods=METHODS, n=2):
    return {"config": ("D", "sum", 5, 2), "cheap": cheap, "dear": dear, "methods": list(methods),
            "race": list(range(0, 2 * n, 2)), "pay": list(range(1, 2 * n, 2))}


@pytest.mark.parametrize("cheap,dear,m", [(60, 240, 7), (60, 120, 7), (120, 240, 8), (30, 90, 8)])
def test_charged_cost_fits_and_r_is_the_largest(cheap, dear, m):
    c = cell(cheap, dear, METHODS + ["h"] if m == 8 else METHODS)
    r_max, plan, cost = H.schedule(c)
    assert H.charged(m, r_max) <= m * cheap
    if r_max < dear:
        assert H.charged(m, r_max + 1) > m * cheap, "R is not the largest that fits"
    assert len(plan) == int(math.log2(m)) + 1
    for levels in plan.values():
        assert levels[-1][1] == r_max, "every bracket ends at R"
        assert [n for n, _ in levels] == [math.ceil(m / 2 ** i) for i in range(len(levels))]
    assert plan[0] == [(m, r_max)], "the last bracket is every method at R"


def test_winner_is_the_best_method_at_r_and_a_missing_run_is_reported():
    c = cell()
    r_max, plan, _ = H.schedule(c)
    skill = {m: i for i, m in enumerate(METHODS)}                 # "g" is best at every budget

    def fitness(budget, method, seed):
        return skill[method] + (0.5 if method == "a" and budget < r_max else 0.0)

    overall, by_bracket = H.winner(c, fitness)
    assert overall == "g" and set(by_bracket) == set(plan)
    # Fault injection: a method that is best only at the small budgets must not win at R.
    overall, _ = H.winner(c, lambda b, m, s: 100.0 if (m == "a" and b < r_max) else skill[m])
    assert overall == "g"
    assert H.winner(c, lambda b, m, s: None if (m == "c" and b == r_max) else 1.0)[0] is None
