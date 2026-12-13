"""The equal-cost runs of the tree search in the form of Equation 1 (run_selector_mcts.py).

The variant takes the tree search's place among the eight methods, so its cells, costs, seeds and
halving schedule must be those of the repository form: the same 61 cells, the same budgets, the
same racing and paying seeds. If every run of the variant equalled the repository form's, the
successive-halving winners would be the repository form's with the name changed, and nothing more
would be needed. Both are checked on the recorded cells.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

C = pytest.importorskip("run_selector_mcts")
R = pytest.importorskip("run_selector_supplement")


@pytest.fixture(scope="module")
def setup():
    if not C.GRID.exists():
        pytest.skip("the tree search grid is not present")
    configs, cells = C.equation_cells()
    return configs, cells


def test_cells_are_the_repository_forms_with_the_name_replaced(setup):
    _configs, cells = setup
    R.configure(C.OUT, "mcts_runs.csv", read_also=[C.OLD, C.GRID], extra_recorded=[C.GRID])
    repository = R.cells(R.configurations(R.recorded_rows()))
    assert len(cells) == len(repository) == 61
    for mine, theirs in zip(cells, repository):
        assert (mine["config"], mine["cheap"], mine["dear"], mine["race"], mine["pay"]) == \
               (theirs["config"], theirs["cheap"], theirs["dear"], theirs["race"], theirs["pay"])
        assert C.EQUATION in mine["methods"] and "mcts" not in mine["methods"]
        assert len(mine["methods"]) == 8
        assert sorted(m for m in mine["methods"] if m != C.EQUATION) == \
               sorted(m for m in theirs["methods"] if m != "mcts")
    C.equation_cells()    # leave the module configured for the later tests


def test_equal_cost_jobs_are_only_the_variants_and_cost_what_the_selector_costs(setup):
    _configs, cells = setup
    jobs = C.equation_equal_cost_jobs(cells)
    assert jobs["t1a"] and jobs["t1b"]
    for arm in jobs.values():
        assert {j[2] for j in arm} == {C.EQUATION}
    by_cell = {(c["config"], R.b_equal(c)) for c in cells}
    assert {(j[0], j[1]) for j in jobs["t1a"]} == by_cell
    # Fresh seeds for the restarts never collide with a racing or paying seed.
    taken = {s for c in cells for s in c["race"] + c["pay"]}
    assert all(j[3] >= R.EXTRA_SEED_BASE and j[3] not in taken for j in jobs["t1b"])
    # Restarts run at the paying budget of the cell they belong to.
    assert {j[1] for j in jobs["t1b"]} <= {c["dear"] for c in cells}


def test_halving_asks_for_one_round_at_a_time_for_the_racing_seeds_only(setup):
    _configs, cells = setup
    if C.EQUATION_RUNS.exists():   # after the runs: every cell has its winner and nothing is asked
        done = R.existing_runs()
        for c in cells:
            assert C.equation_halving_needed([c]) == []
            _h, winner = R.halving_survivors(
                c, lambda b, m, s, cf=c["config"]: done.get(R.run_key(cf, b, m, s)))
            assert winner is not None
        return
    held = R.existing_runs()
    asked, unfinished = 0, 0
    for c in cells:
        mine = {j for j in C.equation_halving_needed([c])}
        if not mine:   # the variant's grid runs already cover every round of this cell
            done = R.existing_runs()
            _h, winner = R.halving_survivors(
                c, lambda b, m, s, cf=c["config"]: done.get(R.run_key(cf, b, m, s)))
            assert winner is not None
            continue
        _b0, rounds, _cost = R.halving_schedule(c)
        assert {j[1] for j in mine} <= set(rounds) and len({j[1] for j in mine}) == 1
        assert {j[3] for j in mine} == set(c["race"])
        assert {j[2] for j in mine} <= set(c["methods"])
        asked += len(mine)
        unfinished += 1
    fresh = {j for c in cells for j in C.equation_halving_needed([c]) if R.run_key(*j) not in held}
    assert fresh and {j[2] for j in fresh} == {C.EQUATION}   # the other seven are already held
    assert asked > len(fresh) and 0 < unfinished <= len(cells)


def test_halving_with_a_variant_equal_to_the_repository_form_ends_with_the_same_winner(setup, monkeypatch):
    """The rename must not change a decision: give the variant the repository form's own runs."""
    _configs, cells = setup
    held = dict(R.existing_runs())
    clone = {}
    for key, value in held.items():
        if key[5] == "mcts":
            clone[(*key[:5], C.EQUATION, key[6])] = value
    monkeypatch.setattr(R, "existing_runs", lambda: {**held, **clone})
    assert C.equation_halving_needed(cells) == []
    R.configure(C.OUT, "mcts_runs.csv", read_also=[C.OLD, C.GRID], extra_recorded=[C.GRID])
    repository = R.cells(R.configurations(R.recorded_rows()))
    both = {**held, **clone}
    ties = 0
    for mine, theirs in zip(cells, repository):
        win_mine = R.halving_survivors(mine, lambda b, m, s, cf=mine["config"]:
                                       both.get(R.run_key(cf, b, m, s)))[1]
        win_theirs = R.halving_survivors(theirs, lambda b, m, s, cf=theirs["config"]:
                                         held.get(R.run_key(cf, b, m, s)))[1]
        assert win_theirs is not None and win_mine is not None
        same = win_mine == (C.EQUATION if win_theirs == "mcts" else win_theirs)
        if not same:
            ties += 1   # an exact tie between the two names is ranked by name; counted, not hidden
        assert same or ties <= 1
    assert ties <= 1
    C.equation_cells()


def test_a_missing_variant_run_is_refused_by_the_analysis():
    import subprocess
    if (C.EQUATION_RUNS).exists():
        pytest.skip("the equal-cost runs are present")
    out = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "analyse_selector_supplement.py"),
                          "--with-mcts-equation"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode != 0 and "is missing" in (out.stderr + out.stdout)
