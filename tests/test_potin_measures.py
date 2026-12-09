"""The 38 class-association measures of Potin et al. (2025), count form against probability form.

scripts/run_selection_measures.py computes the measures from the four cells of a pattern's
contingency table. Tables 1-3 of the article state them with probabilities. This transcribes the
tables literally, in probabilities, with the article's notation (P-bar as `np_`), and requires
the count form to agree on every table with all four cells in range. It also checks the worked
example of the article's Figure 2 (six graphs, three per class; pattern P4 in G1, G2 and three
graphs of the other class: p(P4) = 5/6, p(G+|P4) = 2/5, p(P4|G+) = 2/3).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_selection_measures import potin   # noqa: E402


def reference(a: int, b: int, gp: int, gm: int) -> dict[str, float]:
    n = gp + gm
    sup = a + b
    c, d = gp - a, gm - b
    pP, pnP = sup / n, 1 - sup / n
    pGp, pGm = gp / n, gm / n
    pPGp, pPGm = a / n, b / n
    pnPGp, pnPGm = c / n, d / n
    pGp_P, pGm_P = a / sup, b / sup
    pGp_nP, pGm_nP = c / (n - sup), d / (n - sup)
    pP_Gp, pP_Gm = a / gp, b / gm
    log = math.log
    gr = pP_Gp / pP_Gm
    acc = pPGp + pnPGm
    out = {
        "AbsSupDif": abs(pP_Gp - pP_Gm), "Acc": acc, "Brins": pP * pGm / pPGm,
        "CConf": pGp_P - pGp, "CFactor": (pPGp / pP - pGp) / (1 - pGp),
        "Cole": (pGp_P - pGp) / (1 - pGp),
        "ColStr": (pPGp + pnPGm) / (pP * pGp + pnP * pGm)
                  * (1 - pP * pGp - pnP * pGm) / (1 - pPGp - pGm_nP),
        "Conf": pGp_P, "Cos": math.sqrt(pGp_P * pP_Gp), "Cover": pP_Gp,
        "Dep": abs(pGm - pGm_P), "Excex": 1 - pGm_P / pGp_nP,
        "Fisher": (pGp_P - pGm_P) ** 2 / (pGp_P * (1 - pGp_P) + pGm_P * (1 - pGm_P)),
        "FPR": pGp_nP, "Gini": 1 - pGp_P ** 2 - pGm_P ** 2, "GR": gr,
        "InfGain": -log(pGp) + log(pGp_P),
        "Jacc": pPGp / (pP + pGp - pPGp),
        "Klos": math.sqrt(pPGp * (pGp_P - pGp)) if pPGp * (pGp_P - pGp) >= 0
                else -math.sqrt(-pPGp * (pGp_P - pGp)),
        "Lap": (pPGp + 1 / n) / (pP + 2 / n), "Lever": pPGp - pP * pGp, "Lift": pPGp / (pP * pGp),
        "MDisc": log(pPGp * pnPGm / (pPGm * pnPGp)),
        "NetConf": (pGp_P - pGp) / (1 - pP),
        "OddsR": (pPGp / (1 - pPGp)) / (pPGm / (1 - pPGm)),
        "Pearson": (pPGp - pP * pGp) / math.sqrt(n * pP * pGp * pnP * pGm) * math.sqrt(n),
        "RelRisk": pGp_P / pGp_nP, "Sebag": pPGp / pPGm, "Spec": pGm_nP,
        "Strength": gr / (gr + 1) * pPGp, "Sup": pPGp, "SupDif": pP_Gp - pP_Gm,
        "WRACC": pP * (pGp_P - pGp),
        "Zhang": (pPGp - pP * pGp) / max(pPGp * pGm, pGp * pPGm),
        "chi2": n * (pPGp * pnPGm - pPGm * pnPGp) ** 2 / (pP * pGp * pnP * pGm),
    }
    xlog2 = lambda x: 0.0 if x == 0 else x * math.log2(x)       # noqa: E731
    out["Entropy"] = -xlog2(pGp_P) - xlog2(pGm_P)
    out["Gain"] = 0.0 if a == 0 else pPGp * (log(pGp_P) - log(pGp))
    mi = 0.0
    for cell, pi, gi in ((pPGp, pP, pGp), (pPGm, pP, pGm), (pnPGp, pnP, pGp), (pnPGm, pnP, pGm)):
        mi += 0.0 if cell == 0 else cell * log(cell / (pi * gi))
    out["MutInf"] = mi
    return out


def tables():
    rng = np.random.default_rng(7)
    for _ in range(300):
        gp, gm = int(rng.integers(3, 40)), int(rng.integers(3, 40))
        a, b = int(rng.integers(1, gp)), int(rng.integers(1, gm))   # interior: no cell is empty
        yield a, b, gp, gm


def test_the_count_form_is_the_probability_form_on_every_table():
    checked = 0
    for a, b, gp, gm in tables():
        got = potin(np.array([a]), np.array([b]), gp, gm)
        want = reference(a, b, gp, gm)
        assert set(got) == set(want) and len(got) == 38
        for name in want:
            assert got[name][0] == pytest.approx(want[name], rel=1e-9, abs=1e-12), (name, a, b, gp, gm)
        checked += 1
    assert checked == 300


def test_the_example_of_the_articles_figure_2():
    # P4 is in G1, G2 (positive) and in three negative graphs: a = 2, b = 3, three graphs per class.
    got = potin(np.array([2]), np.array([3]), 3, 3)
    assert got["Conf"][0] == pytest.approx(2 / 5)
    assert got["Cover"][0] == pytest.approx(2 / 3)
    assert got["Sup"][0] == pytest.approx(2 / 6)


def test_a_wrong_formula_is_caught():
    # Fault injection: the reference with Klos taking the root of the first factor only, as an
    # earlier version of the count form did, must disagree on some table.
    bad = 0
    for a, b, gp, gm in tables():
        n = gp + gm
        right = reference(a, b, gp, gm)["Klos"]
        wrong = math.sqrt(a / n) * ((a / (a + b)) - gp / n)
        bad += abs(right - wrong) > 1e-6
    assert bad > 0


def test_fisher_table_is_a_distribution_and_matches_scipy():
    from scipy.stats import fisher_exact
    from run_selection_measures import fisher_table
    n, gp = 30, 12
    table = fisher_table(gp, n)
    checked = 0
    for x in range(1, n):
        for a in range(max(0, x - (n - gp)), min(x, gp) + 1):
            odds_table = [[a, gp - a], [x - a, n - gp - (x - a)]]
            want = fisher_exact(odds_table, alternative="two-sided")[1]
            assert table[x, a] == pytest.approx(want, rel=1e-6), (x, a)
            checked += 1
    assert checked > 200
    assert table[0, 0] == pytest.approx(1.0)
