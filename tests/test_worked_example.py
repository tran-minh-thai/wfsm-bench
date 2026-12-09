"""The worked example of docs/WORKED_EXAMPLE.md, recomputed by the real code.

Three graphs, two patterns, every number checkable by hand. The test runs the exhaustive miner on
data/sample/illustrative.json and requires the pool it enumerates, and each pattern's support,
ATW, WSUP and fitness, to equal the values the document derives with arithmetic.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from wfsmbench.baselines import mine_exhaustive
from wfsmbench.config import Params
from wfsmbench.io import load_dataset
from wfsmbench.preprocess import build_statistics

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample" / "illustrative.json"
DOC = (ROOT / "docs" / "WORKED_EXAMPLE.md").read_text(encoding="utf-8")

# name -> (nodes, edges, support, ATW, WSUP, F); F = WSUP/18 + 0.5 ATW/6 - 0.1 (0.1 nodes + 0.1 edges)
HAND = {
    "A-B": (2, 1, 3, 0.8, 2.4, 2.4 / 18 + 0.5 * 0.8 / 6 - 0.1 * 0.3),
    "B-C": (2, 1, 2, 0.5, 1.0, 1.0 / 18 + 0.5 * 0.5 / 6 - 0.1 * 0.3),
    "A-B-C": (3, 2, 2, 1.2, 2.4, 2.4 / 18 + 0.5 * 1.2 / 6 - 0.1 * 0.5),
}


@pytest.fixture(scope="module")
def pool():
    graphs, _ = load_dataset(SAMPLE)
    stats = build_statistics(graphs)
    params = Params(min_support=2, max_nodes=4, max_edges=4)
    return mine_exhaustive(graphs, stats, params).pool


def key(candidate) -> str:
    labels = {0: "A", 1: "B", 2: "C"}
    nodes = candidate.particle.pattern
    names = sorted(labels[x] for x in nodes.node_labels.values())
    return "-".join(names)


def test_the_pool_is_exactly_the_three_patterns_of_the_document(pool):
    assert sorted(key(c) for c in pool) == sorted(HAND)


def test_every_number_of_the_document_is_what_the_code_computes(pool):
    checked = 0
    for c in pool:
        nodes, edges, support, atw, wsup, f = HAND[key(c)]
        assert (len(c.particle.pattern.node_labels), len(c.particle.pattern.edges)) == (nodes, edges)
        assert c.evaluation.support == support
        assert c.evaluation.atw == pytest.approx(atw)
        assert c.evaluation.wsup == pytest.approx(wsup)
        assert c.fitness == pytest.approx(f)
        checked += 1
    assert checked == 3


def test_the_document_states_the_numbers_it_is_checked_against():
    for text in ("0.1700", "0.1833", "0.0672", "2.4", "18"):
        assert text in DOC, text
