"""Public representation, release-envelope and resource planning."""

from dataclasses import asdict
import csv
from itertools import combinations
import math
from pathlib import Path

import networkx as nx

from .config import ExperimentConfig, canonical_id
from .data import Attribute, expanded_domains, factorize_schema, load_manifest, load_schema
from main.common_utils.privacy import mu_from_epsilon_delta, identity
from .measurement import full_measurement_key, scope_key
from .selection import SIZE, candidate_scopes


def build_public_schema_plan(config: ExperimentConfig) -> dict:
    """Resolve the representation only; this is not a full release/resource preflight.

    The complete planner calls this helper for its representation section;
    callers of this helper alone have not performed release/resource preflight.
    """
    schema = load_schema(config.schema_path)
    clients = load_manifest(config.manifest_path)
    mechanism = config.values["mechanism"]
    factors = factorize_schema(schema, mechanism["factorization_threshold"], mechanism["factor_size"])
    domains = expanded_domains(factors, mechanism["max_group_size"], mechanism["permutation_order"])
    support = []
    for factor in factors:
        if not factor.factorized:
            continue
        high, low = factor.component_domains
        positions = (0,) if factor.role == "parent" else range(
            1, min(mechanism["max_group_size"], mechanism["permutation_order"]) + 1)
        for position in positions:
            support.append({
                "scope": [asdict(Attribute(factor.role, position, factor.column, component)) for component in (0, 1)],
                "cells": high * low, "valid_cells": factor.domain_size,
                "invalid_cells": high * low - factor.domain_size,
                "rule": "high * factor_size + low < original_domain_size",
                "factor_size": factor.factor_size,
            })
    representation = {
        "schema_hash": schema.schema_hash,
        "factorization": [asdict(factor) for factor in factors],
        "attributes": [{"attribute": asdict(attr), "semantic_id": attr.semantic_id, "domain_size": size}
                       for attr, size in domains.items()],
        "validity_factors": support,
        "group_bins": sorted((sorted(block) for block in mechanism["group_bins"]), key=lambda block: block[0]),
        "max_group_size": mechanism["max_group_size"],
        "permutation_order": mechanism["permutation_order"],
    }
    return {
        "status": "public_schema_plan_only",
        "full_preflight_complete": False,
        "config_hash": config.config_hash,
        "representation_hash": canonical_id("public-representation-v1", representation),
        "representation": representation,
        "clients": [{"client_id": item.client_id, "parent": str(item.parent), "child": str(item.child)}
                    for item in clients],
        "output_directory": str(config.output_dir),
        "private_rows_loaded": False,
    }


def stage_slots(candidates, targets):
    """Bound distinct fresh CFS sources by matching targets to source classes.

    The histogram already supplies SIZE. Bijections of child positions denote
    one reusable full source. Matching is exact for this incidence constraint,
    not a claim that every matching is reachable under shared CFS scores.
    """
    graph = nx.Graph()
    left = [("target", a) for a in targets]
    graph.add_nodes_from(left, bipartite=0)
    for scope in candidates:
        if scope == (SIZE,):
            continue
        right = ("scope", full_measurement_key(scope))
        for target in targets:
            if target in scope:
                graph.add_edge(("target", target), right)
    matching = nx.algorithms.bipartite.maximum_matching(graph, top_nodes=left)
    return sum(node in matching for node in left)


def distribute_slots(caps, limit):
    """Deterministic public round-robin quotas; unused slots are not transferred."""
    quotas = [0] * len(caps)
    remaining = min(limit, sum(caps))
    while remaining:
        for i, cap in enumerate(caps):
            if quotas[i] < cap:
                quotas[i] += 1
                remaining -= 1
                if not remaining:
                    break
    return quotas


def bootstrap_schedule(attribute_count, iterations):
    """Pinned PrivMRF's total floor(d/2) queries distributed over rounds."""
    queries = attribute_count // 2
    if queries < iterations:
        return [1] * queries
    return [queries // iterations + int(i < queries % iterations) for i in range(iterations)]


def learning_caps(candidates, selection, *, bootstrap=False, schedule=None):
    """Public upper envelope; no private score or observed cache size is used.

    Every completed nonempty round consumes at least min(n, screen, winners)
    candidate scopes: winners and anything they make reusable are removed.
    Even with fewer independent sources, a reused winner still consumes its
    ranked position, rather than being replaced by an additional fresh query.
    Bootstrap CFS necessarily acquires at least one useful non-size source if
    any non-size fresh candidates can survive its identical usefulness gate.
    """
    scopes = tuple(s for s in candidates if s != (SIZE,))
    count = len(scopes)
    unique = len({full_measurement_key(s) for s in scopes})
    guaranteed = int(bootstrap and count > 0)
    remaining = max(0, count - guaranteed)
    full, screen = 0, 0
    rounds = []
    schedule = ([selection["marginal_queries_per_iteration"]] * selection["structure_learning_iterations"]
                if schedule is None else schedule)
    for limit in schedule:
        screened = min(remaining, selection["screening_candidates_per_iteration"])
        winners = min(screened, limit)
        rounds.append({"remaining_scopes": remaining, "screen_cap": screened, "winner_cap": winners})
        screen += screened
        full += winners
        remaining -= winners
    return {"screen": screen, "full": min(full, max(0, unique - guaranteed)),
            "candidate_scope_count": count, "distinct_full_sources": unique,
            "guaranteed_bootstrap_sources": guaranteed, "rounds": rounds}


def target_candidates(candidates, target, position, domains, max_factor_cells):
    """Necessary public conditions for a clique of a sequential target model.

    Target and SIZE are universal vertices in that graph, so every maximal
    clique contains both, even when its measured subset omits the target.
    """
    return tuple(s for s in candidates
                 if all(a[0] != "child" or a[1] <= position + 1 for a in s)
                 and math.prod(domains[a] for a in set(s) | {target, SIZE}) <= max_factor_cells)


def physical_shape(scope, domains, dependency=False):
    return tuple(domains[a] if dependency or a != SIZE else 1 for a in scope)


def blocks_for(scope, bins):
    minimum = len({a[1] for a in scope if a[0] == "child"})
    return tuple(valid for block in bins if (valid := tuple(s for s in block if s >= minimum)))


def _public_row_counts(config, clients):
    declared = config.values["resources"].get("client_row_bounds")
    if declared is not None:
        if set(declared) != {client.client_id for client in clients}:
            raise ValueError("client_row_bounds must cover exactly the declared clients")
        return declared, "declared_public_upper_bounds"
    if not config.values["input"]["public_benchmark"]:
        raise ValueError("private population bounds are required")
    counts = {}
    for client in clients:
        row = {}
        for role in ("parent", "child"):
            with getattr(client, role).open(newline="", encoding="utf-8") as stream:
                reader = csv.reader(stream)
                next(reader)
                row[role + "_rows"] = sum(1 for _ in reader)
        counts[client.client_id] = row
    return counts, "trusted_public_benchmark_counts"


def build_plan(config: ExperimentConfig, *, inspect_devices: bool = True) -> dict:
    """Enumerate public measurement scopes and reject infeasible resources.

    This function does not reserve ledger slots, load client DataFrames, or
    acquire measurements. Trusted benchmark row counting is a separate action.
    """
    if config.values["method"] == "original_privpetal":
        from .original_adapter import preflight_original
        return preflight_original(config, inspect_devices=inspect_devices)
    schema = load_schema(config.schema_path)
    clients = load_manifest(config.manifest_path)
    values = config.values
    mechanism, selection = values["mechanism"], values["selection"]
    bins = tuple(sorted((tuple(sorted(b)) for b in mechanism["group_bins"]), key=lambda b: b[0]))
    factors = factorize_schema(schema, mechanism["factorization_threshold"], mechanism["factor_size"])
    domains = {scope_key(a): d for a, d in expanded_domains(factors, mechanism["max_group_size"],
                                                          mechanism["permutation_order"]).items()}
    parent = tuple(a for a in domains if a[0] == "parent")
    child = tuple(a for a in domains if a[0] == "child" and a[1] == 1)
    attrs = tuple(sorted(domains))
    order = min(mechanism["permutation_order"], mechanism["max_group_size"])
    candidates = candidate_scopes(attrs, domains, selection, order)
    # Every scope must also fit the matched scientific factor bound.
    factor_limit = min(values["mrf"]["max_factor_cells"], values["mrf"]["max_total_clique_cells"])
    candidates = tuple(s for s in candidates if math.prod(domains[a] for a in s) <= factor_limit)
    initial = {
        "parent": tuple(s for s in candidates if set(s) <= set(parent) | {SIZE}),
        "child": tuple(s for s in candidates if set(s) <= set(child) | {SIZE}),
        "inter": tuple(s for s in candidates if set(s) <= set(parent) | set(child) | {SIZE}
                       and any(a[0] == "parent" for a in s) and any(a[0] == "child" for a in s)),
    }
    targets = {"parent": tuple(sorted((*parent, SIZE))), "child": tuple(sorted((*child, SIZE))),
               "inter": tuple(sorted((*parent, *child, SIZE)))}
    for position in range(2, order + 1):
        name = f"intra-{position}"
        initial[name] = tuple(s for s in candidates if not any(a[0] == "parent" for a in s)
                              and {a[1] for a in s if a[0] == "child"} == set(range(1, position + 1)))
        targets[name] = tuple(a for a in attrs if a[0] == "child" and a[1] == position)
    upstream_init = values["privacy"].get("initialization_mode", "uniform") == "upstream"
    weights = dict(values["privacy"]["family_budget_weights"])
    if upstream_init:
        quarter = weights.pop("initialization") / 4
        weights.update(initial_parent_full=.9 * quarter, initial_child_full=.9 * quarter,
                       initial_inter_full=quarter, initial_intra_full=quarter,
                       initial_parent_screen=.1 * quarter, initial_child_screen=.1 * quarter)
    def initial_family(name):
        component = name if name in ("parent", "child", "inter") else "intra"
        return f"initial_{component}_full" if upstream_init else "initial_full"

    dependency = {}
    for pair in combinations(attrs, 2):
        blocks = blocks_for(pair, bins)
        for scope in ((pair[0],), (pair[1],), pair):
            key = identity("dependency-template", [scope, blocks])
            dependency[key] = {"scope": scope, "bins": blocks}
    stages = {"group_size": {"family": "group_size", "cap": 1},
              "dependency": {"family": "dependency", "cap": len(dependency)}}
    for name, scopes in initial.items():
        stages[f"init/{name}/cfs"] = {"family": initial_family(name), "cap": stage_slots(scopes, targets[name])}
    split_screening = upstream_init or "bootstrap_screen" in values["privacy"]["family_budget_weights"]
    bootstrap_screen = "bootstrap_screen" if split_screening else "model_screen"
    refinement_screen = "refinement_screen" if split_screening else "model_screen"
    cap_derivations = {}
    bootstrap_schedules = {}
    for name in ("parent", "child"):
        schedule = bootstrap_schedule(len(targets[name]), selection["structure_learning_iterations"]) if upstream_init else None
        if schedule is not None:
            bootstrap_schedules[f"init/{name}/full"] = schedule
        caps = learning_caps(initial[name], selection, bootstrap=True, schedule=schedule)
        cap_derivations[f"init/{name}"] = caps
        stages[f"init/{name}/screen"] = {"family": f"initial_{name}_screen" if upstream_init else bootstrap_screen, "cap": caps["screen"]}
        stages[f"init/{name}/full"] = {"family": initial_family(name), "cap": caps["full"]}
    jobs = []
    refinement_sources = set()
    for position in range(mechanism["max_group_size"]):
        for target in child:
            job_id = f"child/{position}/{identity('target', target)}"
            applicable = target_candidates(candidates, target, position, domains, factor_limit)
            if not applicable:
                raise ValueError(f"no publicly feasible candidates for target {target}")
            caps = learning_caps(applicable, selection)
            cap_derivations[job_id] = caps
            refinement_sources.update(full_measurement_key(s) for s in applicable if s != (SIZE,))
            stages[job_id + "/screen"] = {"family": refinement_screen, "cap": caps["screen"]}
            stages[job_id + "/full"] = {"family": "refinement_full", "cap": caps["full"]}
            jobs.append({"job_id": job_id, "position": position, "target": target})
    refinement_schedule = {}
    if "refinement_limits" in selection:
        limits = selection["refinement_limits"]
        full_quotas = distribute_slots([stages[j["job_id"] + "/full"]["cap"] for j in jobs],
                                      limits["full_releases"])
        screen_quotas = distribute_slots([
            stages[j["job_id"] + "/screen"]["cap"] if full_quotas[i] else 0
            for i, j in enumerate(jobs)], limits["screen_releases"])
        for i, job in enumerate(jobs):
            key = job["job_id"]
            stages[key + "/full"]["cap"] = min(full_quotas[i], screen_quotas[i])
            stages[key + "/screen"]["cap"] = screen_quotas[i]
            refinement_schedule[key] = {"full_releases": stages[key + "/full"]["cap"],
                                        "screen_releases": screen_quotas[i]}
    privacy = values["privacy"]
    mu = (0.0 if values["method"] == "federated_non_dp" else
          mu_from_epsilon_delta(privacy["epsilon_target"], privacy["delta_target"]))
    stage_family_caps = {family: sum(stage["cap"] for stage in stages.values() if stage["family"] == family)
                         for family in weights}
    initial_sources = {full_measurement_key(s) for scopes in initial.values() for s in scopes if s != (SIZE,)}
    family_caps = dict(stage_family_caps)
    if not upstream_init:
        family_caps["initial_full"] = min(family_caps["initial_full"], len(initial_sources))
    family_caps["refinement_full"] = min(family_caps["refinement_full"], len(refinement_sources))
    calibration_caps = dict(family_caps)
    if upstream_init:
        # Preserve native attribute-count denominators even if reuse lowers the
        # enforceable number of fresh releases. Unused capacity stays unspent.
        for name in ("parent", "child"):
            d = len(targets[name])
            calibration_caps[initial_family(name)] = d + d // 2
        calibration_caps[initial_family("inter")] = len(targets["inter"])
        calibration_caps[initial_family("intra")] = len(child) * (order - 1)
    for stage in stages.values():
        family = stage["family"]
        if family_caps[family] > calibration_caps[family]:
            raise ValueError("release cap exceeds calibration allowance")
        stage["mu"] = math.sqrt(mu * mu * weights[family] / calibration_caps[family]) if stage["cap"] and calibration_caps[family] else 0.0
    rows, row_source = _public_row_counts(config, clients)
    execution, resources, mrf = values["execution"], values["resources"], values["mrf"]
    participating = ("pooled",) if values["method"] == "pooled" else tuple(c.client_id for c in clients)
    projection = values["projection"]
    dependency_cells = 0
    for template in dependency.values():
        dependency_cells += len(template["bins"]) * projection["r_component_dimension"] ** len(template["scope"])
    largest_full = max((len(blocks_for(s, bins)) * math.prod(physical_shape(s, domains)) for s in candidates), default=0)
    largest_rollup = max(((math.prod(domains[a] + 1 for a in s) - 1)
                          * math.perm(order, len({a[1] for a in s if a[0] == "child"})) for s in candidates), default=0)
    full_count = sum(cap for family, cap in family_caps.items() if family.endswith("_full"))
    screen_count = sum(cap for family, cap in family_caps.items() if family.endswith("_screen"))
    source_bytes = 8 * (mechanism["max_group_size"] + 1 + dependency_cells
                        + screen_count * len(bins) * projection["h_dimension"]
                        + full_count * (2 * largest_full + largest_rollup))
    parent_width = sum(len(f.component_domains) for f in factors if f.role == "parent")
    child_width = sum(len(f.component_domains) for f in factors if f.role == "child")
    raw_bytes = sum(bound["parent_rows"] * (parent_width + len(schema.parent.attributes) + 6) * 8
                    + bound["child_rows"] * (child_width + len(schema.child.attributes) + 6) * 8 for bound in rows.values())
    # Includes potentials, targets, old/new line-search states, beliefs, and
    # bidirectional messages. Capacity estimates are explicit upper envelopes.
    # Include base, expanded-gradient, and trial clique buffers for line search.
    fit_bytes = 8 * 15 * mrf["max_total_clique_cells"]
    chunk_bytes = execution["npm_chunk_tuples"] * (selection["max_marginal_attributes"] + 4) * 8
    # Central acquisition keeps the same response/sum layout as visible
    # aggregation, plus one temporary Gaussian block during in-place noising.
    central_dp = values["method"] == "federated_central_dp"
    largest_release = largest_full
    if central_dp:
        largest_release = max(largest_full, mechanism["max_group_size"] + 1,
                              len(bins) * projection["h_dimension"],
                              max((len(t["bins"]) * projection["r_component_dimension"] ** len(t["scope"])
                                   for t in dependency.values()), default=0))
    serialization_bytes = 8 * largest_release * (len(participating) + 2 + int(central_dp))
    template_bytes = sum(len(s) * 128 + 128 for s in candidates)
    # The retained parent bootstrap and child bootstrap can coexist in one
    # worker; later synthesis permits one resident target per worker.
    resident_fits = max(2, execution["mrf_processes"])
    host_bytes = math.ceil(1.25 * (source_bytes + raw_bytes + resident_fits * fit_bytes
                                 + execution["client_processes"] * chunk_bytes + serialization_bytes + template_bytes))
    gpu_bytes = {}
    if execution["device"] == "cuda":
        for index in range(execution["mrf_processes"]):
            gpu = execution["gpu_ids"][index % len(execution["gpu_ids"]) ]
            gpu_bytes[gpu] = gpu_bytes.get(gpu, 0) + math.ceil(1.25 * fit_bytes) + 512 * 1024 ** 2
        if execution["mrf_processes"] == 1:
            gpu_bytes[execution["gpu_ids"][0]] += math.ceil(1.25 * fit_bytes)
    failures = []
    if source_bytes > resources["max_server_measurement_bytes"]:
        failures.append(f"retained measurement envelope {source_bytes} exceeds max_server_measurement_bytes")
    if host_bytes > resources["max_host_bytes"]:
        failures.append(f"whole-run host estimate {host_bytes} exceeds max_host_bytes")
    for gpu, required in gpu_bytes.items():
        if required > resources["max_bytes_per_gpu"]:
            failures.append(f"GPU {gpu} concurrent estimate {required} exceeds max_bytes_per_gpu")
    if inspect_devices and execution["device"] == "cuda":
        import cupy
        for gpu, required in gpu_bytes.items():
            if gpu >= cupy.cuda.runtime.getDeviceCount():
                failures.append(f"logical GPU {gpu} is not visible")
            else:
                with cupy.cuda.Device(gpu):
                    free, _ = cupy.cuda.runtime.memGetInfo()
                    if free < required:
                        failures.append(f"logical GPU {gpu} has insufficient currently free memory")
    return {"status": "failed" if failures else "passed", "failures": failures,
            "method": values["method"], "schema_hash": schema.schema_hash, "config_hash": config.config_hash,
            "representation": build_public_schema_plan(config)["representation"],
            "domains": domains, "candidates": candidates, "initial_candidates": initial, "initial_targets": targets,
            "dependency_templates": dependency, "jobs": jobs, "stages": stages, "family_caps": family_caps,
            "stage_family_caps": stage_family_caps, "cap_derivations": cap_derivations,
            "effective_family_budget_weights": weights, "calibration_caps": calibration_caps,
            "bootstrap_schedules": bootstrap_schedules, "refinement_schedule": refinement_schedule,
            "distinct_full_source_caps": {"initial_full": len(initial_sources), "refinement_full": len(refinement_sources)},
            "mu_cap": mu, "participants": participating, "group_bins": bins,
            "measurement_transport": privacy["transport"],
            "noise_location": "trusted_coordinator_after_sum" if central_dp else "measurement_workers",
            "aggregate_variance_multiplier": 1 if central_dp else len(participating),
            "resources": {"host_bytes": host_bytes, "server_measurement_bytes": source_bytes,
                          "acquisition_buffer_bytes": serialization_bytes,
                          "client_partition_bytes": raw_bytes, "per_fit_bytes": fit_bytes,
                          "gpu_concurrent_bytes": gpu_bytes, "row_bounds": rows, "row_bound_source": row_source,
                          "allocator_margin": 1.25, "cuda_context_bytes_per_process": 512 * 1024 ** 2},
            "release_caps_basis": "public source classes, mandatory bootstrap reuse, target cliques and round consumption",
            "release_caps_status": "proved_public_upper_envelopes_not_global_adaptive_maxima",
            "private_measurements_acquired": 0}