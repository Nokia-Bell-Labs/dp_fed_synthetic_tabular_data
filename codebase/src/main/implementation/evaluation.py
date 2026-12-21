from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack
from scipy.stats import t as student_t

from .config import ExperimentConfig
from .data import RelationalSchema, load_manifest


@dataclass(frozen=True)
class Relations:
    parent: pd.DataFrame
    child: pd.DataFrame


def integrity_report(relations: Relations, schema: RelationalSchema,
                     max_group_size: int | None = None) -> dict:
    result = {}
    for role in ("parent", "child"):
        table = getattr(schema, role)
        frame = getattr(relations, role)
        required = set(table.file_column_order)
        missing = sorted(required - set(frame.columns))
        result[f"{role}_missing_columns"] = missing
        if missing:
            continue
        key = frame[table.primary_key]
        result[f"{role}_null_keys"] = int(key.isna().sum())
        result[f"{role}_duplicate_keys"] = int(key.duplicated().sum())
    if not result["parent_missing_columns"] and not result["child_missing_columns"]:
        fk = relations.child[schema.child.foreign_key]
        result["null_foreign_keys"] = int(fk.isna().sum())
        result["orphans"] = int((~fk.isin(relations.parent[schema.parent.primary_key])).sum())
        sizes = fk.value_counts()
        result["oversized_groups"] = (int((sizes > max_group_size).sum())
                                       if max_group_size is not None else 0)
    result["passed"] = not any(bool(value) for value in result.values())
    return result


def require_integrity(relations: Relations, schema: RelationalSchema,
                      max_group_size: int | None = None) -> dict:
    report = integrity_report(relations, schema, max_group_size)
    ignored = {"passed"}
    if any(bool(value) for key, value in report.items() if key not in ignored):
        raise ValueError(f"trusted evaluation integrity failure: {report}")
    return report


def load_reference(config: ExperimentConfig, schema: RelationalSchema) -> tuple[Relations, dict]:
    """Pool raw clients only inside this explicitly trusted benchmark evaluator."""
    if not config.values["input"]["public_benchmark"]:
        raise ValueError("this notebook loader requires input.public_benchmark=true")
    parents, children = [], []
    cap = config.values["mechanism"]["max_group_size"]
    affected = removed = original_children = 0
    for client in load_manifest(config.manifest_path):
        local = Relations(pd.read_csv(client.parent), pd.read_csv(client.child))
        require_integrity(local, schema)
        sizes = local.child.groupby(schema.child.foreign_key).size()
        affected += int((sizes > cap).sum())
        original_children += len(local.child)
        ordered = local.child.sort_values(schema.child.primary_key, kind="stable")
        retained = ordered.groupby(schema.child.foreign_key, sort=False).head(cap)
        removed += len(local.child) - len(retained)
        parents.append(local.parent)
        children.append(retained)
    relations = Relations(pd.concat(parents, ignore_index=True), pd.concat(children, ignore_index=True))
    report = require_integrity(relations, schema, cap)
    return relations, {"integrity": report, "clipped_parents": affected, "removed_children": removed,
                       "original_child_rows": original_children, "retained_child_rows": len(relations.child),
                       "real_parent_rows": len(relations.parent), "zero_child_parents_retained": True,
                       "clipping_rule": "stable ascending child primary key; retain first max_group_size"}


def load_synthetic(directory: str | Path, schema: RelationalSchema, max_group_size: int) -> Relations:
    """Load unchanged outputs and check only relational structure."""
    directory = Path(directory)
    relations = Relations(pd.read_csv(directory / "synthetic_parent.csv"),
                          pd.read_csv(directory / "synthetic_child.csv"))
    require_integrity(relations, schema, max_group_size)
    for role in ("parent", "child"):
        if tuple(getattr(relations, role).columns) != getattr(schema, role).file_column_order:
            raise ValueError(f"synthetic {role} output columns differ from the declared order")
    return relations


def group_sizes(relations: Relations, schema: RelationalSchema) -> np.ndarray:
    counts = relations.child.groupby(schema.child.foreign_key).size()
    return relations.parent[schema.parent.primary_key].map(counts).fillna(0).to_numpy(dtype=np.int64)


def generate_workload(schema: RelationalSchema, max_group_size: int, count: int, seed: int,
                      *, selectivity: float = 0.2, size_ratio: float = 0.2,
                      allow_id_only_parent: bool = False) -> list[dict]:
    """Balanced categorical queries using upstream PrivPetal predicate semantics.

    Accepted subsets contain at least one value. Two child predicates share
    attribute names. Size intervals use upstream's start/end construction.
    As upstream, int(max_group_size * size_ratio) can be zero for tiny caps;
    such size intervals match no groups. Use a larger ratio for those experiments.
    Domains and population preparation remain those of the local one-FK schema.
    """
    if not np.isfinite(selectivity) or not 0 < selectivity <= 1:
        raise ValueError("selectivity must be in (0, 1]")
    if not np.isfinite(size_ratio) or not 0 < size_ratio <= 1:
        raise ValueError("size_ratio must be in (0, 1]")
    if count < 4 or count % 4:
        raise ValueError("query count must be a positive multiple of four")
    id_only = allow_id_only_parent and not schema.parent.attributes
    if max_group_size < 2 or len(schema.child.attributes) < 2 or (not id_only and len(schema.parent.attributes) < 2):
        raise ValueError("the four-family workload needs cap >= 2 and two modeled attributes per table")
    width = int(max_group_size * size_ratio)
    rng = np.random.default_rng(seed)
    workload = []
    for index in range(count):
        c, arity = ((1, 1), (1, 2), (2, 1), (2, 2))[index % 4]
        total_tests = (c + 1) * arity

        def choose_attributes(domains):
            names = tuple(domains)
            return [names[int(i)] for i in rng.choice(len(names), size=arity, replace=False)]

        def predicate(domains, names):
            result = []
            for name in names:
                size = domains[name]
                accepted_count = max(1, int(selectivity ** (1 / total_tests) * size))
                accepted = sorted(int(value) for value in rng.choice(size, size=accepted_count, replace=False))
                result.append([name, accepted])
            return result

        child_names = choose_attributes(schema.child.domains)
        child_predicates = [predicate(schema.child.domains, child_names) for _ in range(c)]
        parent_predicate = [] if id_only else predicate(schema.parent.domains, choose_attributes(schema.parent.domains))
        start = int(max_group_size * rng.random()) - width + 2
        workload.append({"query_id": index, "s": start, "size_range": [start, start + width],
                         "c": c, "predicate_arity": arity, "attribute_tests": c * arity + len(parent_predicate),
                         "parent_predicate": parent_predicate, "child_predicates": child_predicates})
    return workload


def generate_exact_workload(schema: RelationalSchema, max_group_size: int, count: int, seed: int,
                      *, selectivity: float = 0.2) -> list[dict]:
    """Balanced exact-size queries with the existing categorical predicates.

    Specialize upstream evaluate_2table_*individual_relative.py size_init to
    width one: floor(cap * U) - 1 + 2, hence s is uniform on 1..cap.
    This is an exact-size adaptation; upstream itself generates intervals.
    Do not condition s on c or observed populations: s=1 with c=2 is retained
    as a zero-answer query. Zero-child parents cannot satisfy either family.
    Keep the four-family cap/attribute constraints and minimum-one-value rule.
    """
    if not np.isfinite(selectivity) or not 0 < selectivity <= 1:
        raise ValueError("selectivity must be in (0, 1]")
    if count < 4 or count % 4:
        raise ValueError("query count must be a positive multiple of four")
    if max_group_size < 2 or min(len(schema.parent.attributes), len(schema.child.attributes)) < 2:
        raise ValueError("the four-family workload needs cap >= 2 and two modeled attributes per table")
    rng = np.random.default_rng(seed)
    workload = []
    for index in range(count):
        c, arity = ((1, 1), (1, 2), (2, 1), (2, 2))[index % 4]
        total_tests = (c + 1) * arity

        def choose_attributes(domains):
            names = tuple(domains)
            return [names[int(i)] for i in rng.choice(len(names), size=arity, replace=False)]

        def predicate(domains, names):
            result = []
            for name in names:
                size = domains[name]
                accepted_count = max(1, int(selectivity ** (1 / total_tests) * size))
                accepted = sorted(int(value) for value in rng.choice(size, size=accepted_count, replace=False))
                result.append([name, accepted])
            return result

        child_names = choose_attributes(schema.child.domains)
        child_predicates = [predicate(schema.child.domains, child_names) for _ in range(c)]
        parent_predicate = predicate(schema.parent.domains, choose_attributes(schema.parent.domains))
        size = int(max_group_size * rng.random()) + 1
        workload.append({"query_id": index, "s": size,
                         "c": c, "predicate_arity": arity, "attribute_tests": total_tests,
                         "parent_predicate": parent_predicate, "child_predicates": child_predicates})
    return workload


def answer_workload(relations: Relations, schema: RelationalSchema, workload: list[dict]) -> np.ndarray:
    """Count parents once, scanning only children of eligible parents.

    Child rows are indexed by parent once per call. New workloads use half-open
    size_range; legacy s-only queries remain exact. Two-child queries require
    distinct children, including when their predicates overlap.
    """
    require_integrity(relations, schema)
    parent, child = relations.parent, relations.child
    owner = pd.Index(parent[schema.parent.primary_key]).get_indexer(child[schema.child.foreign_key])
    sizes = np.bincount(owner, minlength=len(parent))
    child_order = np.argsort(owner, kind="stable")
    offsets = np.concatenate(([0], np.cumsum(sizes)))

    def mask(frame, predicate, rows):
        selected = np.ones(len(rows), dtype=bool)
        for attr, accepted in predicate:
            selected &= frame[attr].iloc[rows].isin(accepted).to_numpy()
        return selected

    answers = np.zeros(len(workload), dtype=np.int64)
    for index, query in enumerate(workload):
        if query["c"] not in (1, 2) or len(query["child_predicates"]) != query["c"]:
            raise ValueError("workload must supply c=1 or c=2 child predicates")
        predicates = [query["parent_predicate"], *query["child_predicates"]]
        if any(len(accepted) == 0 for predicate in predicates for _, accepted in predicate):
            continue
        if "size_range" in query:
            start, end = query["size_range"]
            size_match = (sizes >= start) & (sizes < end)
        else:
            size_match = sizes == query["s"]
        eligible = np.flatnonzero(size_match & (sizes >= query["c"]))
        eligible = eligible[mask(parent, query["parent_predicate"], eligible)]
        if not len(eligible):
            continue

        # Expand only the selected parents' contiguous ranges in child_order.
        # No full child-table membership scan is needed per query.
        lengths = sizes[eligible]
        local_offsets = np.concatenate(([0], np.cumsum(lengths)))
        compact_owner = np.repeat(np.arange(len(eligible)), lengths)
        positions = (np.arange(local_offsets[-1])
                     + np.repeat(offsets[eligible] - local_offsets[:-1], lengths))
        rows = child_order[positions]
        selected = mask(child, query["child_predicates"][0], rows)
        first = np.bincount(compact_owner[selected], minlength=len(eligible))
        if query["c"] == 1:
            satisfied = first > 0
        else:
            second_mask = mask(child, query["child_predicates"][1], rows)
            second = np.bincount(compact_owner[second_mask], minlength=len(eligible))
            overlap = np.bincount(compact_owner[selected & second_mask], minlength=len(eligible))
            satisfied = first * second - overlap > 0
        answers[index] = np.count_nonzero(satisfied)
    return answers


def query_errors(real_answers, synthetic_answers, real_parent_count: int,
                 workload: list[dict], *, synthetic_parent_count: int | None = None) -> pd.DataFrame:
    """RQE with optional upstream population normalization.

    Pass synthetic_parent_count to compare parent match rates on the real
    population scale. Omission retains raw-count behavior for existing callers.
    """
    if real_parent_count <= 0:
        raise ValueError("Equation 8 requires a nonempty real reference population")
    actual = np.asarray(real_answers, dtype=float)
    generated = np.asarray(synthetic_answers, dtype=float)
    if actual.shape != (len(workload),) or generated.shape != actual.shape:
        raise ValueError("query answers must match the workload")
    if np.any(~np.isfinite(actual)) or np.any(~np.isfinite(generated)) or np.any(actual < 0) or np.any(generated < 0):
        raise ValueError("count query answers must be finite and nonnegative")
    if synthetic_parent_count is not None:
        if not np.isfinite(synthetic_parent_count) or synthetic_parent_count <= 0:
            raise ValueError("population normalization requires a positive synthetic parent count")
        normalized = generated * (real_parent_count / synthetic_parent_count)
    else:
        normalized = generated
    return pd.DataFrame({
        "query_id": [query["query_id"] for query in workload], "s": [query["s"] for query in workload],
        "size_range": [query.get("size_range") for query in workload],
        "c": [query["c"] for query in workload],
        "predicate_arity": [query["predicate_arity"] for query in workload],
        "real_answer": actual, "synthetic_answer": generated,
        "normalized_synthetic_answer": normalized,
        "relative_query_error": np.abs(normalized - actual) / np.maximum(actual, 0.01 * real_parent_count),
    })


def size_errors(real: Relations, synthetic: Relations, schema: RelationalSchema, cap: int) -> dict:
    if cap < 1:
        raise ValueError("group-size cap must be positive")
    result = {}
    for role in ("parent", "child"):
        a, b = len(getattr(real, role)), len(getattr(synthetic, role))
        result[f"{role}_row_count_error"] = abs(a - b) / max(a, b, 1)
    a, b = group_sizes(real, schema), group_sizes(synthetic, schema)
    if np.any(a > cap) or np.any(b > cap):
        raise ValueError("do not clip invalid output groups during evaluation")
    if len(a) == 0 or len(b) == 0:
        # No probability distribution exists for an empty parent population.
        result.update(group_size_error=np.nan, zero_child_frequency_error=np.nan,
                      group_size_status="undefined_empty_parent_population")
    else:
        pa, pb = np.bincount(a, minlength=cap + 1) / len(a), np.bincount(b, minlength=cap + 1) / len(b)
        result.update(group_size_error=float(np.abs(np.cumsum(pa)[:-1] - np.cumsum(pb)[:-1]).sum() / cap),
                      zero_child_frequency_error=float(abs(pa[0] - pb[0])), group_size_status="defined")
    return result


def _wasserstein(p: np.ndarray, q: np.ndarray, shape: tuple[int, int], ordinal: tuple[bool, bool],
                 support: tuple[np.ndarray, ...], scales: tuple[float, ...]) -> float:
    """Exact sparse transport on the public product metric; no dense cost matrix.

    The graph construction is adapted from legacy/common_utils/evaluation.py.
    Categorical mismatch costs one; ordinal gaps use a fixed public scale.
    """
    if np.array_equal(p, q):
        return 0.0
    d0, d1 = shape
    nodes = d0 * d1
    edges = []
    for axis, (domain, is_ordinal) in enumerate(zip(shape, ordinal)):
        if domain <= 1:
            continue
        for fixed in range(shape[1 - axis]):
            cells = [value * d1 + fixed if axis == 0 else fixed * d1 + value for value in range(domain)]
            if is_ordinal:
                gaps = np.diff(support[axis].astype(float)) / scales[axis]
                edges.extend((a, b, float(gap)) for a, b, gap in zip(cells[:-1], cells[1:], gaps))
            else:
                edges.extend((cell, nodes, 0.5) for cell in cells)
                nodes += 1
    rows, cols, values, costs = [], [], [], []
    for index, (a, b, cost) in enumerate(edges):
        rows.extend((a, b)); cols.extend((index, index)); values.extend((1.0, -1.0)); costs.append(cost)
    incidence = coo_matrix((values, (rows, cols)), shape=(nodes, len(edges))).tocsr()
    balance = np.zeros(nodes)
    balance[: d0 * d1] = p - q
    solved = linprog(costs + costs, A_eq=hstack((incidence, -incidence), format="csr"),
                     b_eq=balance, bounds=(0, None), method="highs")
    if not solved.success:
        raise RuntimeError(f"exact Wasserstein solve failed: {solved.message}")
    return max(0.0, float(solved.fun))


def marginal_errors(real: Relations, synthetic: Relations, schema: RelationalSchema,
                    ordinal_attributes: tuple[str, ...]) -> pd.DataFrame:
    """One-way total variation and diameter-normalized two-way Wasserstein.

    Only original modeled attributes are evaluated. Empty distributions are
    explicitly unavailable; callers must not silently drop them from summaries.
    Empirical support includes every observed value in both tables. No domain
    membership checks, row dropping, clipping, or remapping are performed.
    Ordinal distances retain the schema's fixed scale and may exceed one.
    """
    allowed = {f"{role}.{name}" for role in ("parent", "child") for name in getattr(schema, role).domains}
    if not set(ordinal_attributes) <= allowed:
        raise ValueError("ordinal declarations must name modeled parent.<column>/child.<column> attributes")
    require_integrity(real, schema)
    require_integrity(synthetic, schema)
    details = []
    for role in ("parent", "child"):
        domains = getattr(schema, role).domains
        actual, generated = getattr(real, role), getattr(synthetic, role)
        for arity in (1, 2):
            for attrs in combinations(domains, arity):
                shape = tuple(domains[attr] for attr in attrs)
                row = {"relation": role, "attributes": list(attrs), "arity": arity,
                       "metric": "total_variation" if arity == 1 else "normalized_wasserstein"}
                if actual.empty or generated.empty:
                    row.update(error=np.nan, status="undefined_empty_relation")
                else:
                    support = tuple(np.unique(np.concatenate([actual[attr].to_numpy(),
                                                               generated[attr].to_numpy()])) for attr in attrs)
                    shape = tuple(len(values) for values in support)
                    def distribution(frame):
                        coordinates = np.vstack([pd.Index(values).get_indexer(frame[attr])
                                                 for attr, values in zip(attrs, support)])
                        indices = np.ravel_multi_index(coordinates, shape)
                        return np.bincount(indices, minlength=int(np.prod(shape))).astype(float) / len(frame)
                    p, q = distribution(actual), distribution(generated)
                    if arity == 1:
                        error = 0.5 * np.abs(p - q).sum()
                    else:
                        ordinal = tuple(f"{role}.{attr}" in ordinal_attributes for attr in attrs)
                        scales = tuple(max(domains[attr] - 1, 1) for attr in attrs)
                        for values, is_ordinal in zip(support, ordinal):
                            if is_ordinal and not np.isfinite(values.astype(float)).all():
                                raise ValueError("ordinal transport requires finite numerical coordinates")
                        # Keep the original normalization for valid data. A formerly
                        # constant axis becomes active if new values are observed.
                        diameter = sum(domains[attr] > 1 or size > 1 for attr, size in zip(attrs, shape))
                        error = _wasserstein(p, q, shape, ordinal, support, scales) / diameter if diameter else 0.0
                    row.update(error=float(error), status="defined")
                details.append(row)
    return pd.DataFrame(details)


def summarize_repetitions(run_means: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Student-t intervals across synthesis runs, not across individual queries.

    The caller explicitly chooses the confidence level and freezes this
    construction in the evaluation protocol before reporting a benchmark.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0,1)")
    keys = ["method", "epsilon", "delta", "c", "predicate_arity"]
    if run_means.duplicated([*keys, "run_id"]).any():
        raise ValueError("one mean per independent synthesis run and workload family is required")
    rows = []
    for group, values in run_means.groupby(keys, dropna=False):
        errors = values["relative_query_error"].to_numpy(dtype=float)
        if not np.all(np.isfinite(errors)):
            raise ValueError("run means must be finite")
        n = len(errors)
        sd = float(errors.std(ddof=1)) if n > 1 else np.nan
        mean = float(errors.mean())
        half_width = float(student_t.ppf((1 + confidence) / 2, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
        rows.append(dict(zip(keys, group), repetitions=n, mean=mean, std=sd,
                         confidence=confidence, ci_low=mean-half_width, ci_high=mean+half_width,
                         uncertainty_status="estimated" if n > 1 else "unavailable_single_run"))
    return pd.DataFrame(rows)