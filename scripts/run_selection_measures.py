r"""Other ways of choosing a pattern from the non-dominated front, on the stored pools.

The size analysis enumerates every frequent pattern of a collection and takes the front of
(WSUP, ATW, -size). Scalarization, the ideal-point selector and the max-min selector pick one
member of it. This applies further selectors to the same members, from the stored pool dumps
(scripts/dump_pool.py), without enumerating again:

  class-association measures   the 38 quality measures compared by Potin et al. (2025), from the
                               2x2 table of a pattern against a two-class labelling;
  significance                 Fisher's exact p-value of each pattern against the class labels
                               (the definition of Llinares-Lopez et al. 2015, Section 2.2, and
                               Pellegrina and Vandin 2018, Eq. 1: the margins are fixed and the p-value
                               sums the hypergeometric probabilities no larger than the observed
                               one), and the Westfall-Young family-wise threshold over the cell's
                               pool: the labels are permuted over the graphs, the smallest p-value
                               over the patterns is recorded for each permutation, and the threshold
                               is the alpha quantile of those minima. Two picks: the pattern with the
                               smallest empirical p-value (Significance) and the one with the smallest
                               Fisher p-value (SignificanceFisherRank, ties to the larger support);
  weighted support in the      Jiang et al. (2010, Definitions 2-4): W_T(g) = sum over the graphs
  literature on weights        containing g of the graph's average edge weight, divided by the same
                               sum over the whole collection, and wsup = W_T(g) x support; and the
                               weighted support of WFSM-MaxPWS (mean edge weight of the pattern
                               times support). The 2010 text does not say which of several
                               embeddings in a graph supplies a pattern's edge weights; here the
                               pattern's weight is the mean over all its embeddings, as ATW is.

Per cell and selector it records the edge count and size of the pick, where it sits between the
front's smallest and largest edge count, and the regret in F against the member with the largest
F. Cells are the configurations of results/pareto_size_*.csv. Before anything else the front, its
size and the three original picks are recomputed from the dump for every cell and compared with
that file, and the script refuses on any difference.

The class-association measures and the significance need two classes, so they run on the
collections whose graph labels are binary. A collection without them is reported as skipped, with
the reason; no label is invented.

Counts and fitness values only; nothing here is a timing.

    python scripts/run_selection_measures.py
    python scripts/run_selection_measures.py --permutations 1000 --seed 20261209
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import hashlib
import json
import math
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_pareto_size import pick_ideal, pick_maxmin           # noqa: E402
from wfsmbench.io import load_dataset                                            # noqa: E402
from wfsmbench.measure.pareto import bounds_of, normalize, pareto_front   # noqa: E402

RESULTS = ROOT / "results"
DUMPS = ROOT / "results-invariant" / "pool-dumps"
OUT = ROOT / "results-invariant" / "revision-2026-12-09"
BINARY = {"BZR_bond", "COX2_bond", "DHFR_bond"}     # graph labels in {-1, +1}; +1 is the positive class

# The measures that are better when SMALLER; Potin et al. reverse their ranking, so they are
# negated here and "largest" always means "preferred".
REVERSED = {"FPR", "Gini", "Entropy"}


# ----------------------------------------------------------------------------------- loading

def read_dump(dataset: str):
    paths = sorted(glob.glob(str(DUMPS / f"{dataset}_n*_k6_s2.jsonl.gz")))
    if len(paths) != 1:
        raise SystemExit(f"[refused] {len(paths)} dumps for {dataset}: {paths}")
    with gzip.open(paths[0], "rt", encoding="utf-8") as handle:
        header = json.loads(handle.readline())
        patterns = [json.loads(line) for line in handle]
    if len(patterns) != header["patterns"]:
        raise SystemExit(f"[refused] {paths[0]} holds {len(patterns)} patterns, header says "
                         f"{header['patterns']}")
    return header, patterns


def stored_cells() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(glob.glob(str(RESULTS / "pareto_size_*.csv"))):
        if Path(path).stem.endswith(("_s4", "_s45")):
            continue
        with open(path, newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                out[r["dataset"]].append(r)
    return out


# ------------------------------------------------------------------------- Potin et al. 2025

def potin(a: np.ndarray, b: np.ndarray, gp: int, gm: int) -> dict[str, np.ndarray]:
    """The 38 measures from the counts a = supp(P, G+), b = supp(P, G-), as arrays over patterns.

    Written from Tables 1-3 of Potin et al. (arXiv 2507.00039, the TKDD 2025 article) in count
    form, each formula checked against the typeset tables. Conventions the paper does not state:
    0/0 gives NaN (the measure is undefined for that pattern and is never selected), x/0 gives
    +-inf, a logarithm of zero gives -inf, and 0 log 0 is 0 (so Entropy and Gain are defined on
    patterns present in one class only, the contrast patterns). Klos takes the square root of the
    whole product p(P, G+) (p(G+|P) - p(G+)), as typeset; where that product is negative the
    signed root -sqrt(|x|) is used, which keeps the ranking and avoids discarding the pattern.
    Pearson is computed without the factor N under the root that the table prints, which is a
    constant of the collection and leaves every ranking unchanged. Entropy uses base 2 (bounds
    [0, 1]), which changes no ranking. Table 1 prints p(P-bar | G-) with denominator |G| where
    |G-| is meant; that probability is used by none of the 38 measures.
    """
    a, b = a.astype(float), b.astype(float)
    n = float(gp + gm)
    c, d = gp - a, gm - b
    with np.errstate(divide="ignore", invalid="ignore"):
        pp, pm = a / (a + b), b / (a + b)                       # p(G+|P), p(G-|P)
        cl = a / gp                                             # p(P|G+)
        fa = b / gm                                             # p(P|G-)
        pg = gp / n                                             # p(G+)
        support = (a + b) / n
        lift = (a / n) / (support * pg)
        conf_gain = pp - pg
        gr = cl / fa
        m: dict[str, np.ndarray] = {}
        m["AbsSupDif"] = np.abs(cl - fa)
        m["Acc"] = (a + d) / n
        m["Brins"] = (a + b) * (b + d) / (n * b)
        m["CConf"] = conf_gain
        m["CFactor"] = conf_gain / ((gm) / n)
        m["Cole"] = m["CFactor"].copy()
        pnp = 1 - support
        cs = ((a + d) / n) / (support * pg + pnp * (gm / n)) * \
             (1 - support * pg - pnp * (gm / n)) / (1 - a / n - d / (n - a - b))
        m["ColStr"] = cs
        m["Conf"] = pp
        m["Cos"] = a / np.sqrt((a + b) * (a + c))
        m["Cover"] = cl
        m["Dep"] = np.abs(gm / n - pm)
        def xlog2(x):
            return np.where(x > 0, x * np.log2(np.where(x > 0, x, 1.0)), 0.0)
        m["Entropy"] = np.where(a + b > 0, -xlog2(pp) - xlog2(pm), np.nan)
        m["Excex"] = 1 - pm / (c / (c + d))
        m["Fisher"] = (pp - pm) ** 2 / (pp * (1 - pp) + pm * (1 - pm))
        m["FPR"] = c / (c + d)
        m["Gain"] = np.where(a > 0, (a / n) * (np.log(pp) - np.log(pg)), 0.0)
        m["Gini"] = 1 - pp ** 2 - pm ** 2
        m["GR"] = gr
        m["InfGain"] = np.log(pp) - np.log(pg)
        m["Jacc"] = a / (a + b + c)
        product = (a / n) * conf_gain
        m["Klos"] = np.sign(product) * np.sqrt(np.abs(product))
        m["Lap"] = (a + 1) / (a + b + 2)
        m["Lever"] = a / n - support * pg
        m["Lift"] = lift
        m["MDisc"] = np.log(a * d / (b * c))
        mi = np.zeros_like(a)
        for nij, row, col in ((a, a + b, gp), (b, a + b, gm), (c, c + d, gp), (d, c + d, gm)):
            term = (nij / n) * np.log(n * nij / (row * col))
            mi += np.where(nij > 0, term, 0.0)
        m["MutInf"] = mi
        m["NetConf"] = conf_gain / ((c + d) / n)
        m["OddsR"] = a * (n - b) / (b * (n - a))
        m["Pearson"] = (a * d - b * c) / np.sqrt((a + b) * (a + c) * (b + d) * (c + d))
        m["RelRisk"] = pp / (c / (c + d))
        m["Sebag"] = a / b
        m["Spec"] = d / (c + d)
        m["Strength"] = gr / (gr + 1) * (a / n)
        m["Sup"] = a / n
        m["SupDif"] = cl - fa
        m["WRACC"] = support * conf_gain
        m["Zhang"] = (a * d - b * c) / np.maximum(a * (b + d), b * (a + c))
        m["chi2"] = n * (a * d - b * c) ** 2 / ((a + b) * (a + c) * (b + d) * (c + d))
    if len(m) != 38:
        raise RuntimeError(f"{len(m)} measures, expected 38")
    return m


# -------------------------------------------------------------------------- significance

_FISHER = {}


def fisher_table(gp: int, n: int) -> np.ndarray:
    """Fisher's exact p-value of every 2 x 2 table with fixed margins, as the significant-pattern
    papers define it (Llinares-Lopez et al. 2015, Section 2.2; Pellegrina and Vandin 2018, Eq. 1):
    the margins (support x, class size gp, collection size n) are fixed, the cell a follows a
    hypergeometric distribution, and the p-value is the sum of the probabilities of every cell value
    no more likely than the observed one. table[x, a] for 0 <= x <= n; entries outside the possible
    range of a stay 1. The comparison tolerates 1e-7 relative error, as R's fisher.test does.
    """
    key = (gp, n)
    if key not in _FISHER:
        table = np.ones((n + 1, min(gp, n) + 1))
        for x in range(n + 1):
            low, high = max(0, x - (n - gp)), min(x, gp)
            ks = np.arange(low, high + 1)
            pmf = hypergeom.pmf(ks, n, gp, x)
            for k, probability in zip(ks, pmf):
                table[x, k] = pmf[pmf <= probability * (1 + 1e-7)].sum()
        _FISHER[key] = table
    return _FISHER[key]


def two_sided_p(a: np.ndarray, support: np.ndarray, gp: int, n: int) -> np.ndarray:
    """Fisher's exact p-value of each pattern (see fisher_table)."""
    return fisher_table(gp, n)[support.astype(int), a.astype(int)]


def permutation_pvalues(membership: np.ndarray, labels: np.ndarray, permutations: int,
                        rng: np.random.Generator, alpha: float):
    """Empirical p-values and the Westfall-Young threshold of one pool.

    membership is patterns x graphs (0/1). Each permutation shuffles the labels over the graphs
    and records the smallest p-value over the patterns; the threshold is the alpha quantile of
    those minima, so a pattern at or below it is significant at family-wise level alpha.
    """
    n = membership.shape[1]
    gp = int(labels.sum())
    support = membership.sum(axis=1)
    observed = two_sided_p(membership @ labels, support, gp, n)
    minima = np.empty(permutations)
    exceed = np.zeros(len(observed))
    for j in range(permutations):
        shuffled = rng.permutation(labels)
        p = two_sided_p(membership @ shuffled, support, gp, n)
        minima[j] = p.min()
        exceed += p <= observed
    empirical = (1 + exceed) / (1 + permutations)
    threshold = float(np.quantile(minima, alpha))
    return observed, empirical, threshold


def weight_permutation_pvalues(membership: np.ndarray, weights: np.ndarray, permutations: int,
                               rng: np.random.Generator, alpha: float):
    """The same construction when there are no class labels: permute the graph weights instead.

    The statistic of a pattern is the mean of the graphs' average edge weights over the graphs that
    contain it (Jiang's W_T up to a constant), standardized by its mean and variance under sampling
    without replacement so that patterns of different support are comparable. Each permutation
    shuffles the per-graph weights over the graphs, which keeps every pattern's support and the
    pool's structure and breaks any link between where a pattern occurs and how heavy those graphs
    are. One-sided: a pattern is interesting when it sits in heavy graphs. The family-wise
    threshold is the 1 - alpha quantile of the pool's largest standardized statistic across
    permutations (Westfall-Young). This tests the graph-level weights only; it says nothing about
    the weights of an embedding's own edges, which the dumps do not hold.
    """
    n = membership.shape[1]
    support = membership.sum(axis=1)
    spread = weights.std(ddof=1)
    if spread == 0:
        raise SystemExit("[refused] every graph has the same average weight; the permutation test has no variation")
    # CORRECTED 2026-12-17. A pattern in every graph has a statistic that no permutation can
    # move (its mean is the mean of all graphs), so its p-value is 1 and its standardized value 0.
    # The scale used to be NaN for it: z was NaN, every comparison with NaN is false, and such a
    # pattern got the SMALLEST p-value, 1/(1 + permutations). 79 of the 181 recorded picks of
    # this measure were such patterns. An infinite scale gives z = 0 in every permutation.
    scale = spread * np.sqrt(np.where(support < n, (n - support) / (support * (n - 1)), np.inf))

    def standardized(w: np.ndarray) -> np.ndarray:
        return (membership @ w / support - weights.mean()) / scale

    observed = standardized(weights)
    exceed = np.zeros(len(observed))
    maxima = np.empty(permutations)
    for j in range(permutations):
        z = standardized(rng.permutation(weights))
        exceed += z >= observed - 1e-12
        maxima[j] = np.nanmax(z)
    empirical = (1 + exceed) / (1 + permutations)
    return observed, empirical, float(np.quantile(maxima, 1 - alpha))


# ------------------------------------------------------------------------------------ cells

class Member:
    __slots__ = ("idx", "v", "k", "support", "atw", "wsup", "fitness", "hosts")

    def __init__(self, idx, rec):
        self.idx, self.v, self.k = idx, rec["v"], rec["k"]
        self.support, self.atw, self.wsup, self.fitness = (rec["support"], rec["atw"], rec["wsup"],
                                                           rec["fitness"])
        self.hosts = rec["hosts"]


def cell_front(patterns: list[dict], size_bound: int, min_support: int):
    """Pool of one cell and its front members, as scripts/run_pareto_size.py::rows_for builds them."""
    pool = [Member(i, r) for i, r in enumerate(patterns)
            if r["k"] <= size_bound and r["v"] <= size_bound and r["support"] >= min_support]
    points = [(m.wsup, m.atw, -float(m.v + m.k)) for m in pool]
    front_points = set(pareto_front(points))
    members, seen = [], set()
    for member, point in sorted(zip(pool, points), key=lambda cp: cp[1], reverse=True):
        if point in front_points and point not in seen:
            seen.add(point)
            members.append(member)
    return pool, members


def original_picks(members: list[Member]) -> dict[str, int]:
    front = [(m.wsup, m.atw, -float(m.v + m.k)) for m in members]
    scaled = normalize(front, bounds_of(front))
    return {"ideal": pick_ideal(scaled), "maxmin": pick_maxmin(scaled),
            "weighted": max(range(len(members)), key=lambda i: members[i].fitness)}


def first_max(values) -> int | None:
    best, arg = None, None
    for i, v in enumerate(values):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        if best is None or v > best:
            best, arg = v, i
    return arg


def membership_matrix(pool: list[Member], graphs: int) -> np.ndarray:
    matrix = np.zeros((len(pool), graphs))
    for row, m in enumerate(pool):
        for gid, _count in m.hosts:
            matrix[row, gid] = 1.0
    return matrix


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()

    stored = stored_cells()
    names = args.datasets or sorted(stored)
    rows, reproduction, ties, skipped = [], [], [], []
    for dataset in names:
        header, patterns = read_dump(dataset)
        graphs = header["graphs"]
        labels_raw = header["class_labels"]
        binary = dataset in BINARY and labels_raw is not None
        if binary:
            if sorted(set(labels_raw)) != [-1, 1]:
                raise SystemExit(f"[refused] {dataset}: labels {sorted(set(labels_raw))} are not binary")
            labels = np.array([1.0 if x == 1 else 0.0 for x in labels_raw])
            gp, gm = int(labels.sum()), int(graphs - labels.sum())
        else:
            reason = ("graph labels have 30 classes" if dataset == "Cuneiform"
                      else "the collection carries regression targets, no class labels")
            skipped.append((dataset, reason))
        rng = np.random.default_rng(args.seed)
        done = set()
        in_use = {int(k) for k in header["graph_total_weight"]}
        average = {}
        for position, g in enumerate(load_dataset(ROOT / "data" / f"{dataset}.json")[0]):
            gid = g.graph_id if g.graph_id is not None else position
            if gid in in_use:
                average[gid] = sum(w for _, w in g.edges.values()) / len(g.edges)
        if set(average) != in_use:
            raise SystemExit(f"[refused] {dataset}: graph ids of the dump are not all in the collection")
        average_total = sum(average.values())
        for r in stored[dataset]:
            key = (int(r["size_bound"]), int(r["min_support"]))
            if key in done:
                continue
            done.add(key)
            bound, min_support = key
            pool, members = cell_front(patterns, bound, min_support)
            picks = original_picks(members)
            levels = sorted({m.k for m in members})
            check = {s: next(int(x["picked_edges"]) for x in stored[dataset]
                             if int(x["size_bound"]) == bound and int(x["min_support"]) == min_support
                             and x["selector"] == s) for s in picks}
            ref = next(x for x in stored[dataset] if int(x["size_bound"]) == bound
                       and int(x["min_support"]) == min_support)
            ok = (len(pool) == int(ref["pool_size"]) and len(members) == int(ref["front_size"])
                  and all(members[picks[s]].k == check[s] for s in picks)
                  and "|".join(map(str, levels)) == ref["front_edge_range"])
            reproduction.append((dataset, bound, min_support, ok))
            best = max(m.fitness for m in members)
            lo, hi = levels[0], levels[-1]

            def record(name: str, index: int | None, extra: dict | None = None) -> None:
                if index is None:
                    rows.append({"dataset": dataset, "size_bound": bound, "min_support": min_support,
                                 "selector": name, "defined": 0})
                    return
                m = members[index]
                rows.append({"dataset": dataset, "size_bound": bound, "min_support": min_support,
                             "front_size": len(members), "front_levels": len(levels),
                             "selector": name, "defined": 1, "picked_edges": m.k, "picked_nodes": m.v,
                             "relative_position": (m.k - lo) / (hi - lo) if hi > lo else 1.0,
                             "at_front_max": int(m.k == hi), "fitness": m.fitness,
                             "regret_F": best - m.fitness,
                             "same_edges_as_F": int(m.k == members[picks["weighted"]].k),
                             **(extra or {})})

            for name in ("weighted", "ideal", "maxmin"):
                record("F" if name == "weighted" else name, picks[name])

            # Weighted supports of the literature on weights.
            jiang = [sum(average[g] for g, _ in m.hosts) / average_total for m in members]
            record("Jiang_W", first_max(jiang))
            record("Jiang_wsup", first_max([w * m.support for w, m in zip(jiang, members)]))
            record("MaxPWS_wsup", first_max([m.atw / m.k * m.support for m in members]))

            # Ties on a hull edge of the pool: several maximizers of F with different sizes.
            top = max(m.fitness for m in pool)
            maximizers = [m for m in pool if top - m.fitness <= 1e-9]
            ties.append({"dataset": dataset, "size_bound": bound, "min_support": min_support,
                         "pool_size": len(pool), "maximizers": len(maximizers),
                         "distinct_penalties": len({m.v + m.k for m in maximizers}),
                         "distinct_edge_counts": len({m.k for m in maximizers}),
                         "tie_on_hull_edge": int(len({m.v + m.k for m in maximizers}) > 1),
                         "runner_up_gap": top - max((m.fitness for m in pool
                                                     if top - m.fitness > 1e-9), default=float("nan"))})

            matrix = membership_matrix(pool, graphs)
            position = {m.idx: i for i, m in enumerate(pool)}
            ids = sorted(average)
            w_vec = np.array([average[g] for g in ids])
            index_of = {g: i for i, g in enumerate(ids)}
            wmat = np.zeros((len(pool), len(ids)))
            for row, m in enumerate(pool):
                for gid, _c in m.hosts:
                    wmat[row, index_of[gid]] = 1.0
            z_obs, p_w, threshold_w = weight_permutation_pvalues(wmat, w_vec, args.permutations, rng, args.alpha)
            member_z = [z_obs[position[m.idx]] for m in members]
            member_pw = [p_w[position[m.idx]] for m in members]
            pick_w = min(range(len(members)), key=lambda i: (member_pw[i], -member_z[i], i))
            record("SignificanceWeightPerm", pick_w,
                   {"p_empirical": member_pw[pick_w], "p_observed": float(member_z[pick_w]),
                    "wy_threshold": threshold_w,
                    "wy_significant": int(member_z[pick_w] >= threshold_w),
                    "members_significant": sum(int(z >= threshold_w) for z in member_z)})
            if not binary:
                continue
            host = {}
            counts_a = np.array([sum(1 for g, _ in m.hosts if labels[g] == 1.0) for m in members])
            counts_b = np.array([len(m.hosts) for m in members]) - counts_a
            scores = potin(counts_a, counts_b, gp, gm)
            for name, values in scores.items():
                sign = -1.0 if name in REVERSED else 1.0
                record(f"Potin_{name}", first_max([None if np.isnan(v) else sign * float(v)
                                                   for v in values]))
            observed, empirical, threshold = permutation_pvalues(matrix, labels, args.permutations,
                                                                 rng, args.alpha)
            member_p = [empirical[position[m.idx]] for m in members]
            member_obs = [observed[position[m.idx]] for m in members]
            # Smallest empirical p, ties by the smaller observed p.
            order = min(range(len(members)), key=lambda i: (member_p[i], member_obs[i], i))
            significant = [int(member_obs[i] <= threshold) for i in range(len(members))]
            fisher_order = min(range(len(members)), key=lambda i: (member_obs[i], -members[i].support, i))
            record("SignificanceFisherRank", fisher_order,
                   {"p_observed": member_obs[fisher_order], "wy_threshold": threshold,
                    "wy_significant": int(member_obs[fisher_order] <= threshold),
                    "members_significant": sum(int(p <= threshold) for p in member_obs)})
            record("Significance", order,
                   {"p_observed": member_obs[order], "p_empirical": member_p[order],
                    "wy_threshold": threshold, "wy_significant": significant[order],
                    "members_significant": sum(significant)})
        print(f"[{dataset}] {len(done)} cells, binary labels: {binary}", flush=True)

    bad = [r for r in reproduction if not r[3]]
    print(f"[reproduction] {len(reproduction)} cells recomputed from the dumps, {len(bad)} differ from "
          f"results/pareto_size_*.csv")
    if bad or not reproduction:
        raise SystemExit(f"[refused] {bad[:5]}")

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "size_bound", "min_support", "front_size", "front_levels", "selector", "defined",
              "picked_edges", "picked_nodes", "relative_position", "at_front_max", "fitness", "regret_F",
              "same_edges_as_F", "p_observed", "p_empirical", "wy_threshold", "wy_significant",
              "members_significant"]
    with (OUT / "selection_measures_cells.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()
                             if k in fields})
    summary = []
    for scope in ("all", "binary") + tuple(names):
        by: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            if scope == "all" or (scope == "binary" and r["dataset"] in BINARY) or r["dataset"] == scope:
                by[r["selector"]].append(r)
        for selector, group in by.items():
            defined = [r for r in group if r["defined"]]
            wide = [r for r in defined if r["front_levels"] >= 3]
            summary.append({
                "scope": scope, "selector": selector, "cells": len(group), "defined": len(defined),
                "mean_relative_position": (sum(r["relative_position"] for r in defined) / len(defined)
                                           if defined else ""),
                "at_front_max": sum(r["at_front_max"] for r in defined),
                "wide_cells": len(wide), "at_front_max_on_wide": sum(r["at_front_max"] for r in wide),
                "mean_regret_F": (sum(r["regret_F"] for r in defined) / len(defined) if defined else ""),
                "max_regret_F": max((r["regret_F"] for r in defined), default=""),
                "same_edges_as_F": sum(r["same_edges_as_F"] for r in defined)})
    with (OUT / "selection_measures_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        for r in summary:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    with (OUT / "hull_edge_ties.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ties[0]), lineterminator="\n")
        writer.writeheader()
        for r in ties:
            writer.writerow({k: (f"{v:.9f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"[ok] {len(rows)} selector rows, {len(summary)} summary rows, {len(ties)} cells for ties")
    for dataset, reason in skipped:
        print(f"[skipped] class-association measures and significance on {dataset}: {reason}")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    (OUT / "selection_measures.provenance.json").write_text(json.dumps({
        "command": ["python", "scripts/run_selection_measures.py", *sys.argv[1:]], "commit": commit,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__,
        "permutations": args.permutations, "seed": args.seed, "alpha": args.alpha,
        "skipped": skipped, "dumps": sorted(Path(p).name for p in glob.glob(str(DUMPS / "*.jsonl.gz")))},
        indent=1) + "\n", encoding="utf-8", newline="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
