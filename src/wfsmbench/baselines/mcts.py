"""Monte Carlo tree search over the pattern lattice, after MCTSExtent.

Mathonat, Nurbakova, Boulicaut and Kaytoue (Knowledge and Information Systems 63, 2021) mine
discriminative sequential patterns with a tree search whose loop is SELECT, EXPAND, ROLLOUT,
UPDATE under a budget (their Algorithm 2). The authors' code (github.com/Romathonat/MCTSExtent,
mctsextent/main.py and node.py) was read for what the text leaves open, and this follows it:

  * nodes live in a hash map keyed by the pattern, so a pattern reached from two parents is one
    node with two parents (a DAG), and UPDATE reaches every ancestor, not only the first;
  * a node is created with its own pattern's quality as Q and one visit; UPDATE sets
    Q <- (N Q + reward) / (N + 1), N <- N + 1;
  * SELECT descends from the root while a node is fully expanded, taking the live child of
    largest UCB; a node is a dead end when it is fully expanded and every child is a dead end,
    and the search ends when the root is one;
  * EXPAND picks one not-yet-generated child at random;
  * ROLLOUT generalizes the expanded pattern by removing z items, z drawn uniformly from 0 to
    the number of items (the text says each item is removed with probability 1/2; the code draws
    z), and the reward is the quality of the result; both the expanded and the generalized
    pattern are offered to the archive.

The two sources disagree on UCB. The text (Equation 1) is Q_i + sqrt(2 ln N / N_i). The code is
Q_i / N_i + 0.5 sqrt(2 ln N / N_i), with N the parent's visit count, which divides the mean by
the visit count a second time. ``ucb`` chooses between them; the default is the code's, the form
their experiments ran.

What does not carry over is the node. In MCTSExtent a node is a group of positive instances and
its pattern is their longest common subsequence, specialization is adding an instance, and the
quality is a measure against a target class. Here a pattern is a connected labelled graph and
the objective is the scalarization every search in this package optimizes, so a node is a
pattern, the root's children are the frequent single-edge patterns, specialization adds one
edge, an item is an edge, and the reward is the fitness. This is an adaptation of the search
loop and its policies, not their algorithm on their node space.

The budget is the number of distinct patterns scored, shared with every other method.
"""

from __future__ import annotations

import math

import numpy as np

from ..config import Params
from ..core.graph import Graph
from ..core.particle import Particle
from ..core.signature import canonical_signature
from ..preprocess.statistics import DatasetStats
from ..preprocess.template import EdgeTemplate
from ..pso.edits import Shrink, apply_move, is_valid
from ..pso.optimizer import Result, make_evaluator
from ._common import Archive, seed_particles, valid_children


class _Node:
    __slots__ = ("particle", "parents", "children", "candidates", "visits", "quality", "dead")

    def __init__(self, particle: Particle | None, candidates: list[Particle],
                 quality: float) -> None:
        self.particle = particle
        self.parents: list[_Node] = []
        self.children: list[_Node] = []
        self.candidates = candidates
        self.visits = 1
        self.quality = quality
        self.dead = False

    def fully_expanded(self) -> bool:
        return not self.candidates

    def dead_end(self) -> bool:
        if self.dead:
            return True
        if self.candidates:
            return False
        if all(child.dead_end() for child in self.children):
            self.dead = True
        return self.dead


def _generalize(particle: Particle, frequent: set[EdgeTemplate], params: Params,
                rng: np.random.Generator) -> Particle:
    """Remove z of the pattern's edges, z uniform on 0..#edges, each removal one random valid shrink."""
    current = particle
    for _ in range(int(rng.integers(0, particle.pattern.num_edges() + 1))):
        pattern = current.pattern
        templates = sorted({EdgeTemplate.of(pattern.label(u), pattern.label(v), e)
                            for (u, v), e in pattern.edge_items()},
                           key=lambda t: (t.low_label, t.high_label, t.edge_label))
        options = []
        for template in templates:
            shrunk = apply_move(current, Shrink(template))
            if shrunk is not None and is_valid(shrunk, frequent, params):
                options.append(shrunk)
        if not options:
            break
        current = options[int(rng.integers(len(options)))]
    return current


def mine_mcts(hosts: list[Graph], stats: DatasetStats, params: Params, seed: int,
              max_evaluations: int | None = None, ucb: str = "repository") -> Result:
    if ucb not in ("repository", "equation"):
        raise ValueError(f"ucb must be 'repository' or 'equation', got {ucb!r}")
    rng = np.random.default_rng(seed)
    frequent_list = stats.frequent_edge_templates(params.min_support)
    frequent = set(frequent_list)
    archive = Archive(params)
    if not frequent_list:
        return archive.result()
    evaluator = make_evaluator(hosts, stats, params, max_evaluations)

    def children_of(particle: Particle) -> list[Particle]:
        seen, out = set(), []
        for child in valid_children(particle, frequent, params):
            signature = canonical_signature(child.pattern)
            if signature not in seen:
                seen.add(signature)
                out.append(child)
        return out

    root = _Node(None, list(seed_particles(frequent_list)), 0.0)
    nodes: dict[str, _Node] = {}

    def best_child(node: _Node) -> _Node | None:
        log_n = math.log(node.visits)
        best, best_value = None, -math.inf
        for child in node.children:
            if child.dead_end():
                continue
            if ucb == "repository":
                value = child.quality / child.visits + 0.5 * math.sqrt(2 * log_n / child.visits)
            else:
                value = child.quality + math.sqrt(2 * log_n / child.visits)
            if value > best_value:
                best, best_value = child, value
        return best

    def select() -> _Node | None:
        node = root
        while True:
            if not node.fully_expanded():
                return node
            if node.dead_end():
                return None
            node = best_child(node)
            if node is None:
                return None

    def expand(node: _Node) -> _Node:
        pick = int(rng.integers(len(node.candidates)))
        node.candidates[pick], node.candidates[-1] = node.candidates[-1], node.candidates[pick]
        particle = node.candidates.pop()
        signature = canonical_signature(particle.pattern)
        child = nodes.get(signature)
        if child is None:
            scored = evaluator.score(particle)
            archive.add(scored)
            child = _Node(particle, children_of(particle), scored.fitness)
            nodes[signature] = child
        child.parents.append(node)
        node.children.append(child)
        return child

    while not evaluator.exhausted:
        selected = select()
        if selected is None:
            break
        expanded = expand(selected)
        rolled = evaluator.score(_generalize(expanded.particle, frequent, params, rng))
        archive.add(rolled)
        stack, seen = [expanded], {id(expanded)}
        while stack:
            node = stack.pop()
            node.quality = (node.visits * node.quality + rolled.fitness) / (node.visits + 1)
            node.visits += 1
            for parent in node.parents:
                if parent is not root and id(parent) not in seen:
                    seen.add(id(parent))
                    stack.append(parent)
        root.visits += 1
    return archive.result()
