"""Subgraph matching (VF2 monomorphism). Closes the loop: real matcher output
fed to the weight measures must reproduce the sample ground truth.

Label encoding: A=0, B=1, C=2; edge label 0.
"""

import json
from pathlib import Path

import pytest

from wfsmbench.core import Graph
from wfsmbench.io import load_dataset
from wfsmbench.match import embedding_weights, match_database
from wfsmbench.measure import Evaluation

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "illustrative.json"
GROUND_TRUTH = Path(__file__).resolve().parents[1] / "data" / "sample" / "ground_truth.json"


def sample_graphs():
    graphs, _ = load_dataset(SAMPLE)
    return graphs


def edge_pattern(la, lb, edge_label=0):
    return Graph.of({0: la, 1: lb}, [(0, 1, edge_label)])


def ground_truth():
    return {p["id"]: p for p in json.loads(GROUND_TRUTH.read_text())["patterns"]}


def test_matcher_reproduces_ground_truth():
    truth = ground_truth()
    graphs = sample_graphs()

    p1 = edge_pattern(0, 1)                                    # A-B
    ev1 = Evaluation.from_embeddings(match_database(p1, graphs))
    assert ev1.support == truth["P1"]["support"]
    assert ev1.wsup == pytest.approx(truth["P1"]["wsup"])

    p2 = Graph.of({0: 0, 1: 1, 2: 2}, [(0, 1, 0), (1, 2, 0)])  # path A-B-C
    ev2 = Evaluation.from_embeddings(match_database(p2, graphs))
    assert ev2.support == truth["P2"]["support"]
    assert ev2.wsup == pytest.approx(truth["P2"]["wsup"])


def test_absent_pattern_has_no_support():
    graphs = sample_graphs()
    assert match_database(edge_pattern(0, 2), graphs) == {}   # no A-C edge anywhere


def test_monomorphism_allows_extra_host_edges():
    # Complete triangle: matching edge A-B must succeed despite the extra B-C and A-C edges.
    triangle = Graph.of({0: 0, 1: 1, 2: 2},
                        [(0, 1, 0, 0.5), (1, 2, 0, 0.3), (0, 2, 0, 0.9)], graph_id=0)
    assert embedding_weights(edge_pattern(0, 1), triangle) == [[0.5]]


def test_edge_label_constrains_match():
    host = Graph.of({0: 0, 1: 1}, [(0, 1, 1, 0.5)], graph_id=0)  # A-B with edge label 1
    assert embedding_weights(edge_pattern(0, 1, edge_label=0), host) == []
    assert embedding_weights(edge_pattern(0, 1, edge_label=1), host) == [[0.5]]


def test_automorphic_mappings_collapse_to_one_embedding():
    # Symmetric pattern A-A over a single A-A host edge is one occurrence, not two.
    pattern = Graph.of({0: 0, 1: 0}, [(0, 1, 0)])
    host = Graph.of({0: 0, 1: 0}, [(0, 1, 0, 0.7)], graph_id=0)
    assert embedding_weights(pattern, host) == [[0.7]]


def figure_database():
    """Four weighted graphs (A=0, B=1, C=2): a path, a triangle, a triangle with a second B, an edge."""
    return [Graph.of({0: 0, 1: 1, 2: 2}, [(0, 1, 0, 3.0), (1, 2, 0, 2.0)], graph_id=0),
            Graph.of({0: 0, 1: 1, 2: 2}, [(0, 1, 0, 4.0), (1, 2, 0, 3.0), (0, 2, 0, 2.0)], graph_id=1),
            Graph.of({0: 0, 1: 1, 2: 2, 3: 1},
                     [(0, 1, 0, 2.0), (1, 2, 0, 4.0), (0, 2, 0, 3.0), (2, 3, 0, 1.0)], graph_id=2),
            Graph.of({0: 0, 1: 1}, [(0, 1, 0, 5.0)], graph_id=3)]


@pytest.mark.parametrize("edges, support, atw", [
    ([(0, 1, 0)], 4, 7 / 2),                              # A-B
    ([(0, 1, 0), (1, 2, 0)], 3, 6.0),                     # A-B-C, not induced in the triangles
    ([(0, 1, 0), (1, 2, 0), (0, 2, 0)], 2, 9.0),          # triangle
], ids=["edge", "path", "triangle"])
def test_figure_database_by_hand(edges, support, atw):
    labels = {0: 0, 1: 1, 2: 2} if len(edges) > 1 else {0: 0, 1: 1}
    ev = Evaluation.from_embeddings(match_database(Graph.of(labels, edges), figure_database()))
    assert ev.support == support
    assert ev.atw == pytest.approx(atw)


def test_the_mean_is_over_embeddings_and_not_over_graphs():
    """The path A-C-B occurs once in graph 1 (total 5) and twice in graph 2 (totals 7 and 4)."""
    path = Graph.of({0: 0, 1: 2, 2: 1}, [(0, 1, 0), (1, 2, 0)])
    found = match_database(path, figure_database())
    totals = {g: sorted(sum(weights) for weights in embeddings) for g, embeddings in found.items()}
    assert totals == {1: [5.0], 2: [4.0, 7.0]}
    assert Evaluation.from_embeddings(found).atw == pytest.approx(16 / 3)
    per_graph = [sum(t) / len(t) for t in totals.values()]
    assert sum(per_graph) / len(per_graph) == pytest.approx(21 / 4)   # what a mean over graphs gives
