"""The methodology's production R/h estimators and Algorithm-5 selection rules."""

from itertools import combinations
import math

import networkx as nx
import numpy as np

from main.common_utils.mrf import compile_structure


R_SCORE = "PROJECTED_L2_TAYLOR_R_V1"
INITIALIZATION = "FEDERATED_ALGORITHM_5_V1"
SIZE = ("group_size", 0, "", 0)


def projected_r(pair, left, right, noisy_count, *, variance_pair, variance_left,
                variance_right, variance_count, stability_minimum):
    """Raw signed independent sketches; no clipping before noise corrections."""
    if noisy_count <= stability_minimum:
        return 0.0
    a, b, c = np.asarray(left), np.asarray(right), np.asarray(pair)
    n = float(noisy_count)
    norm_c = np.sum(c * c) - c.size * variance_pair
    norm_a = np.sum(a * a) - a.size * variance_left
    norm_b = np.sum(b * b) - b.size * variance_right
    cross = np.dot(c.reshape(-1), np.outer(a, b).reshape(-1))
    value = (norm_c - 2 * (1 / n - variance_count / n ** 3) * cross
             + (1 / n ** 2 - 3 * variance_count / n ** 4) * norm_a * norm_b)
    if not math.isfinite(float(value)):
        raise FloatingPointError("nonfinite Taylor R-score")
    return float(value)


def cached_h(counts, expected):
    return float(np.abs(np.asarray(counts) - np.asarray(expected)).sum())


def projected_h(raw, expected_projection, variance):
    raw = np.asarray(raw)
    return float(np.square(raw - expected_projection).sum() - raw.size * variance)


def useful(total: float, cells: int, aggregate_sigma: float, lambda_usefulness: float) -> bool:
    if cells < 1 or total < 0 or aggregate_sigma < 0:
        raise ValueError("invalid usefulness inputs")
    return total / cells >= lambda_usefulness * math.sqrt(2 / math.pi) * aggregate_sigma


def affinity(scores: dict, a, b):
    return 0.0 if a == b else scores[tuple(sorted((a, b)))]


def cfs(target, scope, scores):
    conditions = tuple(attr for attr in scope if attr != target)
    relevance = math.fsum(affinity(scores, target, attr) for attr in conditions)
    redundancy = math.fsum(affinity(scores, a, b) for a in conditions for b in conditions if a != b)
    return relevance / math.sqrt(len(scope) + redundancy)


def cfs_winners(candidates, targets, scores):
    winners, diagnostics = set(), []
    for target in targets:
        relevant = [scope for scope in candidates if target in scope]
        if not relevant:
            diagnostics.append({"target": target, "status": "no_useful_candidate"})
            continue
        winner = min(relevant, key=lambda scope: (-cfs(target, scope, scores), scope))
        winners.add(winner)
        diagnostics.append({"target": target, "winner": winner, "score": cfs(target, winner, scores)})
    return tuple(sorted(winners)), diagnostics


def next_attribute(remaining, completed, domains, scores):
    """Pinned get_next_attr, with required canonical tie-breaking."""
    return min(remaining, key=lambda a: (-math.fsum(affinity(scores, a, b) for b in completed)
                                         / math.sqrt(domains[a]), a))


def conditioning_scope(target, completed, domains, scores, selection, max_factor_cells):
    candidates = [a for a in completed if a != SIZE]
    candidates.sort(key=lambda a: (-affinity(scores, target, a), a))
    if selection["single_clique"]:
        selected = []
        cells = domains[target] * domains[SIZE]
        for attr in candidates:
            if cells * domains[attr] > max_factor_cells:
                break
            selected.append(attr)
            cells *= domains[attr]
    else:
        count = selection["clique_attribute_count"]
        same = [a for a in candidates if a[0] == "child" and a[1] == target[1]][:count // 2]
        other = [a for a in candidates if a not in same and not (a[0] == "child" and a[1] == target[1])]
        selected = same + other[:count - len(same)]
    return tuple(sorted(set(selected) | {target, SIZE}))


def candidate_scopes(attrs, domains, selection, permutation_order, required_positions=(), inter=False):
    """Complete upstream-style bounded-arity enumeration; no candidate truncation."""
    result = []
    for arity in range(1, min(len(attrs), selection["max_marginal_attributes"]) + 1):
        for scope in combinations(sorted(attrs), arity):
            if SIZE not in scope:
                continue
            positions = {a[1] for a in scope if a[0] == "child"}
            if len(positions) > permutation_order or not set(required_positions) <= positions:
                continue
            if inter and (not positions or not any(a[0] == "parent" for a in scope)):
                continue
            # Upstream get_candidiate_list uses a strict domain-cell bound.
            if math.prod(domains[a] for a in scope) < selection["max_candidate_domain_cells"]:
                result.append(scope)
    return tuple(result)


def attribute_graph(domains, scores, *, target=None, single_clique=False, hard_scopes=(),
                    max_factor_cells, max_total_clique_cells):
    """Pinned AttributeGraph.local_search_by_R, expressed without raw data access."""
    if target is None and SIZE in domains and len(domains) > 1:
        # PrivMRF first searches the non-size graph with limits divided by
        # |A_size|, then adds size to every clique (PrivPetal.py:1295-1313).
        size = domains[SIZE]
        reduced = {a: d for a, d in domains.items() if a != SIZE}
        structure = attribute_graph(reduced, scores, single_clique=single_clique,
            hard_scopes=tuple(s for s in hard_scopes if SIZE not in s),
            max_factor_cells=max_factor_cells // size,
            max_total_clique_cells=max_total_clique_cells // size)
        return compile_structure(domains, tuple(tuple(sorted((*c, SIZE))) for c in structure["cliques"]),
                                 max_factor_cells, max_total_clique_cells)
    attrs = tuple(sorted(domains))
    graph = nx.Graph()
    graph.add_nodes_from(attrs)
    if single_clique:
        graph.add_edges_from(combinations(attrs, 2))
    elif target is not None:
        graph.add_edges_from((a, target) for a in attrs if a != target)
        graph.add_edges_from((a, SIZE) for a in attrs if a != SIZE)
    for scope in hard_scopes:
        graph.add_edges_from(combinations(scope, 2))

    def plan(g):
        return compile_structure(domains, tuple(tuple(sorted(e)) for e in g.edges) + tuple((a,) for a in attrs),
                                 max_factor_cells, max_total_clique_cells)

    current = plan(graph)
    if not single_clique:
        candidates = list(combinations(attrs, 2))
        candidates.sort(key=lambda e: (-affinity(scores, *e), e))
        while candidates:
            accepted = False
            for edge in candidates:
                proposal = graph.copy()
                proposal.add_edge(*edge)
                try:
                    proposed = plan(proposal)
                except ValueError:
                    continue  # Matched scientific clique/parameter limits, not host/GPU capacity.
                induced = set(e for clique in proposed["cliques"] for e in combinations(clique, 2))
                score = math.fsum(affinity(scores, *e) for e in induced)
                if score > 0:
                    graph, current = proposal, proposed
                    candidates.remove(edge)
                    accepted = True
                    break
            if not accepted:
                break
    return current
