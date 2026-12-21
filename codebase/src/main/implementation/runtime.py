"""One-FK scientific pipeline; the trusted broker noises exact client sums."""

from __future__ import annotations

from dataclasses import asdict
from itertools import combinations
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd

from main.common_utils.privacy import NON_DP_MECHANISM, CENTRAL_MECHANISM, Descriptor, Ledger, identity
from .config import ExperimentConfig
from .data import factorize_schema, load_manifest, load_schema
from .execution import ClientPool, MRFPool
from .measurement import Broker, make_projection, public_seed
from .planning import blocks_for, build_plan, physical_shape
from .selection import (INITIALIZATION, R_SCORE, SIZE, attribute_graph, cached_h, cfs_winners,
                        conditioning_scope, next_attribute, projected_h, projected_r, useful)


def json_value(value):
    if isinstance(value, dict):
        return {(key if isinstance(key, str) else json.dumps(key, separators=(",", ":"))): json_value(item)
                for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value):
    path.write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Coordinator:
    def __init__(self, config: ExperimentConfig, plan: dict, clients: ClientPool, models: MRFPool):
        self.config, self.plan, self.clients, self.models = config, plan, clients, models
        self.values = config.values
        self.domains = plan["domains"]
        self.bins = plan["group_bins"]
        central_ledger = None
        if self.values["method"] == "federated_central_dp":
            stages = {stage: (entry["family"], entry["cap"], entry["mu"])
                      for stage, entry in plan["stages"].items()}
            central_ledger = Ledger("trusted_coordinator", plan["mu_cap"], stages, plan["family_caps"],
                                    participants=plan["participants"])
        self.broker = Broker(clients, config.values["resources"]["max_server_measurement_bytes"],
                             central_ledger=central_ledger, non_dp=self.values["method"] == "federated_non_dp")
        self.slots = {stage: 0 for stage in plan["stages"]}
        self.family_used = {family: 0 for family in plan["family_caps"]}
        self.decisions = []
        self.fits = []
        self.job_timings = {}
        self.affinities = {}
        self.model_index = 0
        self.graphs = {}
        self.added = {}

    def descriptor(self, scope, stage, *, release_type="full", bins=None, dependency=False, round=0):
        scope = tuple(sorted(scope))
        stage_config = self.plan["stages"][stage]
        slot = self.slots[stage]
        if slot >= stage_config["cap"]:
            raise PermissionError(f"predeclared stage slots exhausted: {stage}")
        family = stage_config["family"]
        if self.family_used[family] >= self.plan["family_caps"][family]:
            raise PermissionError(f"predeclared family slots exhausted: {family}")
        bins = self.bins if bins is None else bins
        shape = physical_shape(scope, self.domains, dependency)
        meta = {}
        sensitivity = 1.0
        if release_type == "projected":
            projection_config = self.values["projection"]
            if dependency:
                kind = "kronecker_gaussian"
                components = (projection_config["r_component_dimension"],) * len(scope)
                dimension = math.prod(components)
                seed = projection_config["public_seed"]
            else:
                kind, components = "gaussian", ()
                dimension = projection_config["h_dimension"]
                seed = public_seed(projection_config["public_seed"], [stage, round, slot, scope])
            projection = make_projection(scope, shape, kind, dimension, seed, components)
            sensitivity = projection.sensitivity
            meta = {"projection_kind": kind, "projection_dimension": dimension, "projection_seed": seed,
                    "projection_hash": projection.hash, "projection_component_dimensions": components}
        self.slots[stage] += 1
        self.family_used[family] += 1
        if self.values["method"] == "federated_central_dp":
            meta["mechanism_version"] = CENTRAL_MECHANISM
        if self.values["method"] == "federated_non_dp":
            meta["mechanism_version"] = NON_DP_MECHANISM
        return Descriptor(schema_hash=self.plan["schema_hash"], family=stage_config["family"], purpose=stage,
                          stage=stage, round=round, slot=slot, scope=scope, bins=bins, shape=shape,
                          release_type=release_type, mu=stage_config["mu"],
                          sensitivity=sensitivity * self.plan.get("root_sensitivity", 1.0),
                          clients=self.plan["participants"], **meta)

    def dependencies(self):
        group = self.broker.acquire(self.descriptor((), "group_size", release_type="group_size"))
        sources = {}
        for key, template in sorted(self.plan["dependency_templates"].items()):
            desc = self.descriptor(template["scope"], "dependency", release_type="projected",
                                   bins=template["bins"], dependency=True)
            sources[key] = self.broker.acquire(desc)
        raw_histogram = group.raw[0]
        for pair in combinations(sorted(self.domains), 2):
            bins = blocks_for(pair, self.bins)
            objects = [sources[identity("dependency-template", [scope, bins])]
                       for scope in ((pair[0],), (pair[1],), pair)]
            left, right, joint = objects
            terms = []
            for i, block in enumerate(bins):
                terms.append(projected_r(joint.raw[i], left.raw[i], right.raw[i],
                                         raw_histogram[list(block)].sum(),
                                         variance_pair=joint.aggregate_variance,
                                         variance_left=left.aggregate_variance,
                                         variance_right=right.aggregate_variance,
                                         variance_count=len(block) * group.aggregate_variance,
                                         stability_minimum=self.values["selection"]["noisy_count_stability_minimum"]))
            estimate = 0.5 * math.fsum(terms)
            self.affinities[pair] = max(0.0, estimate)
            self.decisions.append({"kind": R_SCORE, "pair": pair, "estimate": estimate, "affinity": max(0.0, estimate)})

    def _full_sigma(self, stage):
        if self.values["method"] == "federated_non_dp":
            return 0.0
        mu = self.plan["stages"][stage]["mu"]
        if self.values["method"] == "federated_central_dp":
            return self.plan.get("root_sensitivity", 1.0) / mu if mu else math.inf
        return self.plan.get("root_sensitivity", 1.0) * math.sqrt(len(self.plan["participants"])) / mu if mu else math.inf

    def _useful(self, scope, stage):
        bins = blocks_for(scope, self.bins)
        sizes = [s for block in bins for s in block]
        total = float(self.broker.histogram[sizes].sum())
        cells = len(bins) * math.prod(physical_shape(scope, self.domains))
        return useful(total, cells, self._full_sigma(stage), self.values["selection"]["lambda_usefulness"])

    def acquire_full(self, scope, stage, round=0):
        minimum = len({a[1] for a in scope if a[0] == "child"})
        cached = self.broker.lookup(scope, minimum)
        if cached is not None:
            return cached
        source = self.broker.acquire(self.descriptor(scope, stage, bins=blocks_for(scope, self.bins), round=round))
        self.broker.register_full(source, self.domains)
        return self.broker.lookup(scope, minimum)

    def _model_masks(self, domains, minimum):
        masks = {(SIZE,): np.arange(domains[SIZE]) >= minimum}
        if not self.values["mechanism"].get("hard_domain_support", True):
            return masks
        schema = load_schema(self.config.schema_path)
        factors = factorize_schema(schema, self.values["mechanism"]["factorization_threshold"],
                                    self.values["mechanism"]["factor_size"])
        for factor in factors:
            if not factor.factorized:
                continue
            positions = (0,) if factor.role == "parent" else range(1, self.values["mechanism"]["permutation_order"] + 1)
            for position in positions:
                scope = tuple((factor.role, position, factor.column, c) for c in (0, 1))
                if any(a in domains for a in scope):
                    for attr, size in zip(scope, factor.component_domains):
                        domains[attr] = size
                    masks[scope] = factor.validity_mask()
        return masks

    def create_model(self, job_id, attrs, minimum, target=None):
        domains = {a: self.domains[a] for a in attrs}
        masks = self._model_masks(domains, minimum)
        mrf = self.values["mrf"]
        graph = attribute_graph(domains, self.affinities, target=target,
                                single_clique=self.values["selection"]["single_clique"], hard_scopes=tuple(masks),
                                max_factor_cells=mrf["max_factor_cells"], max_total_clique_cells=mrf["max_total_clique_cells"])
        self.models.assign(job_id, self.model_index)
        self.model_index += 1
        self.models.call("create", job_id, {"domains": domains, "scopes": graph["cliques"], "masks": masks,
                                         "max_factor_cells": mrf["max_factor_cells"],
                                         "max_total_clique_cells": mrf["max_total_clique_cells"]})
        self.graphs[job_id] = graph
        self.added[job_id] = {(SIZE,)}
        histogram = self.broker.histogram.astype(float).copy()
        histogram[:minimum] = 0
        total = float(histogram.sum())
        if total <= 0:
            raise ValueError("cannot construct a model for an empty DP group-size population")
        self.models.call("add", job_id, {"scope": (SIZE,), "probabilities": histogram / total,
                                       "source_id": next(iter(self.broker.sources))})
        return domains, graph, total

    def _add(self, job_id, scope, minimum):
        marginal = self.broker.lookup(scope, minimum)
        if marginal is None:
            return False
        total = float(marginal.counts.sum())
        if total <= 0:
            return False
        candidates = {scope}
        for (derived_scope, sizes), value in self.broker.marginals.items():
            if value.source_id == marginal.source_id and any(set(derived_scope) <= set(c)
                    for c in self.graphs[job_id]["cliques"]):
                candidates.add(derived_scope)
        added = False
        for candidate in sorted(candidates):
            value = self.broker.lookup(candidate, minimum)
            if value is None or value.counts.sum() <= 0:
                continue
            added |= self.models.call("add", job_id, {"scope": candidate,
                            "probabilities": value.counts / value.counts.sum(), "source_id": value.source_id})
            self.added[job_id].add(candidate)
        return added

    def _fit(self, job_id, total, asynchronous=False, *, intermediate=False):
        tick = time.perf_counter()
        mrf = self.values["mrf"]
        limit = mrf.get("intermediate_max_iterations", mrf["max_iterations"]) if intermediate else mrf["max_iterations"]
        args = {"total": total, "max_iterations": limit, "tolerance": mrf["tolerance"],
                "stopping_rule": mrf.get("stopping_rule", "loss_stagnation")}
        if asynchronous:
            self.models.submit("fit", job_id, args)
        else:
            self.fits.append({"job_id": job_id, **self.models.call("fit", job_id, args)})
        self.job_timings[job_id]["fit_call_wall_seconds"] += time.perf_counter() - tick

    def model_candidates(self, graph, universe):
        return tuple(s for s in universe if any(set(s) <= set(c) for c in graph["cliques"]))

    def learn(self, job_id, scopes, minimum, total, screen_stage, full_stage, *, bootstrap=False, async_final=False):
        profile = self.job_timings.setdefault(job_id, {"fit_call_wall_seconds": 0.0})
        tick = time.perf_counter()
        fit_before = profile["fit_call_wall_seconds"]
        chosen = {(SIZE,)}
        # Bootstrap CFS winners were acquired before calling this method.
        cached = [s for s in scopes if self.broker.has_marginal(s, minimum)]
        winners, decisions = cfs_winners(cached, tuple(sorted(set(a for s in scopes for a in s))), self.affinities)
        self.decisions.extend({"job": job_id, "kind": "cached_cfs", **item} for item in decisions)
        for scope in winners:
            if self._add(job_id, scope, minimum):
                chosen.add(scope)
        self._fit(job_id, total, intermediate=True)
        selection = self.values["selection"]
        remaining_cached = [s for s in cached if s not in self.added[job_id]]
        for round in range(selection["existing_structure_learning_iterations"]):
            if not remaining_cached:
                break
            marginals = self.models.call("marginals", job_id, remaining_cached)
            ranked = sorted(remaining_cached, key=lambda s: (-cached_h(self.broker.lookup(s, minimum).counts,
                                                                       total * marginals[s]), s))
            for scope in ranked[:selection["existing_marginal_queries_per_iteration"]]:
                self._add(job_id, scope, minimum)
                chosen.add(scope)
                remaining_cached.remove(scope)
            remaining_cached = [s for s in remaining_cached if s not in self.added[job_id]]
            self._fit(job_id, total, intermediate=True)
        profile["cached_learning_wall_seconds"] = (time.perf_counter() - tick
            - (profile["fit_call_wall_seconds"] - fit_before))
        tick = time.perf_counter()
        fresh = [s for s in scopes if s not in chosen and not self.broker.has_marginal(s, minimum)
                 and self._useful(s, full_stage)]
        profile["fresh_filter_wall_seconds"] = time.perf_counter() - tick
        profile["eligible_fresh_candidates"] = len(fresh)
        profile["candidate_scopes"] = len(scopes)
        profile["cached_candidate_scopes"] = len(cached)
        tick = time.perf_counter()
        fit_before = profile["fit_call_wall_seconds"]
        schedule = self.plan.get("bootstrap_schedules", {}).get(full_stage,
            [selection["marginal_queries_per_iteration"]] * selection["structure_learning_iterations"])
        bounded = job_id in self.plan.get("refinement_schedule", {})
        if bounded:
            profile["uncached_candidates_before_usefulness"] = sum(
                s not in chosen and not self.broker.has_marginal(s, minimum) for s in scopes)
            profile["refinement_limits"] = self.plan["refinement_schedule"][job_id]
        def available(stage):
            spec = self.plan["stages"][stage]
            return min(spec["cap"] - self.slots[stage],
                       self.plan["family_caps"][spec["family"]] - self.family_used[spec["family"]])
        final_fitted = False
        for round, winner_limit in enumerate(schedule):
            if bounded and (available(full_stage) <= 0 or available(screen_stage) <= 0):
                profile["refinement_stop"] = "public_limit_exhausted"
                profile["unprocessed_eligible_candidates"] = len(fresh)
                break
            # A preceding full winner can supply lower-dimensional/permuted
            # candidates. They are cached constraints, not fresh h-screens.
            fresh = [s for s in fresh if not self.broker.has_marginal(s, minimum)]
            if not fresh:
                break
            rng = np.random.default_rng(public_seed(self.values["randomness"]["experiment_seed"], [job_id, "candidates", round]))
            count = min(len(fresh), selection["screening_candidates_per_iteration"])
            if bounded:
                count = min(count, available(screen_stage))
                winner_limit = min(winner_limit, available(full_stage))
            sampled = sorted(fresh[i] for i in rng.choice(len(fresh), size=count, replace=False))
            expected = self.models.call("marginals", job_id, sampled)
            ranked = []
            for scope in sampled:
                bins = tuple(filtered for block in blocks_for(scope, self.bins)
                             if (filtered := tuple(s for s in block if s >= minimum)))
                desc = self.descriptor(scope, screen_stage, release_type="projected", bins=bins, round=round)
                projection = make_projection(scope, desc.shape, desc.projection_kind, desc.projection_dimension,
                                             desc.projection_seed, desc.projection_component_dimensions)
                source = self.broker.acquire(desc)
                axis = scope.index(SIZE)
                score = 0.0
                for block, raw in zip(desc.bins, source.raw):
                    # The comparison MRF is fixed before this fresh screen.
                    # Its scope includes size; collapse each binned size slice.
                    predicted = np.take(expected[scope], block, axis=axis).sum(axis=axis, keepdims=True) * total
                    score += projected_h(raw, projection.apply(predicted), source.aggregate_variance)
                ranked.append((score, scope))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            for score, scope in ranked[:winner_limit]:
                if self.broker.has_marginal(scope, minimum):
                    # Keep its ranked slot; do not backfill with an extra query.
                    # A previous winner in this batch already released it.
                    source = self.broker.lookup(scope, minimum)
                    self.decisions.append({"job": job_id, "round": round, "kind": "full_winner_reuse",
                                           "scope": scope, "source_id": source.source_id})
                else:
                    self.acquire_full(scope, full_stage, round)
                self._add(job_id, scope, minimum)
                chosen.add(scope)
                fresh.remove(scope)
                self.decisions.append({"job": job_id, "round": round, "kind": "projected_h_winner", "scope": scope, "score": score})
            fresh = [s for s in fresh if not self.broker.has_marginal(s, minimum)]
            is_final = not fresh or round == len(schedule) - 1
            if async_final and is_final:
                # All source decisions are committed before this final fit.
                self._fit(job_id, total, asynchronous=True)
                profile["fresh_learning_wall_seconds"] = (time.perf_counter() - tick
                    - (profile["fit_call_wall_seconds"] - fit_before))
                if bounded:
                    profile["refinement_full_releases"] = self.slots[full_stage]
                    profile["refinement_screen_releases"] = self.slots[screen_stage]
                return True
            self._fit(job_id, total, intermediate=not is_final)
            final_fitted = is_final
        # No fresh winners (or exhausted release limits) must not leave a model
        # at its intermediate cap. Continue from its existing fitted state.
        pending = False
        if "intermediate_max_iterations" in self.values["mrf"] and not final_fitted:
            self._fit(job_id, total, asynchronous=async_final)
            pending = async_final
        if bounded:
            profile["refinement_full_releases"] = self.slots[full_stage]
            profile["refinement_screen_releases"] = self.slots[screen_stage]
        profile["fresh_learning_wall_seconds"] = (time.perf_counter() - tick
            - (profile["fit_call_wall_seconds"] - fit_before))
        return pending

    def initialize(self, existing_parents=None):
        parent_job = "bootstrap/parent"
        for name in ("parent", "child"):
            minimum = 0 if name == "parent" else 1
            if self.broker.histogram[minimum:].sum() == 0:
                continue
            scopes = self.plan["initial_candidates"][name]
            domains, graph, total = self.create_model(f"bootstrap/{name}", self.plan["initial_targets"][name], minimum)
            scopes = self.model_candidates(graph, scopes)
            useful_scopes = [s for s in scopes if self._useful(s, f"init/{name}/cfs")]
            winners, decisions = cfs_winners(useful_scopes, self.plan["initial_targets"][name], self.affinities)
            self.decisions.extend({"kind": INITIALIZATION, "stage": name, **d} for d in decisions)
            for scope in winners:
                self.acquire_full(scope, f"init/{name}/cfs")
            self.learn(f"bootstrap/{name}", scopes, minimum, total, f"init/{name}/screen", f"init/{name}/full", bootstrap=True)
            if name == "child":
                self.models.call("drop", "bootstrap/child")
        for name, scopes in self.plan["initial_candidates"].items():
            if name in ("parent", "child"):
                continue
            useful_scopes = [s for s in scopes if self._useful(s, f"init/{name}/cfs")]
            winners, decisions = cfs_winners(useful_scopes, self.plan["initial_targets"][name], self.affinities)
            self.decisions.extend({"kind": INITIALIZATION, "stage": name, **d} for d in decisions)
            for scope in winners:
                self.acquire_full(scope, f"init/{name}/cfs")
        self.broker.freeze_initial()
        if existing_parents is not None:
            if self.broker.histogram.sum() == 0:
                if len(existing_parents):
                    raise ValueError("cannot condition existing parents on an empty DP population")
                return {a: np.empty(0, dtype=np.int64) for a in self.plan["initial_targets"]["parent"]}
            schema = load_schema(self.config.schema_path)
            evidence = {}
            for factor in factorize_schema(schema, self.values["mechanism"]["factorization_threshold"],
                                            self.values["mechanism"]["factor_size"]):
                if factor.role == "parent":
                    for c, values in enumerate(factor.encode(existing_parents[factor.column].to_numpy())):
                        evidence[("parent", 0, factor.column, c)] = values
            if evidence and len(existing_parents):
                sizes = self.models.call("substitute", parent_job, {"target": SIZE, "evidence": evidence,
                    "seed": public_seed(self.values["randomness"]["experiment_seed"], "conditional-size"),
                    "chunk_rows": self.values["execution"]["npm_chunk_tuples"]})["samples"]
            else:
                sizes = self.models.call("sample", parent_job, {"count": len(existing_parents),
                    "seed": public_seed(self.values["randomness"]["experiment_seed"], "conditional-size")})[SIZE]
            self.models.call("drop", parent_job)
            return {**evidence, SIZE: sizes}
        count = int(self.broker.histogram.sum())
        if count == 0:
            return {a: np.empty(0, dtype=np.int64) for a in self.plan["initial_targets"]["parent"]}
        result = self.models.call("sample", parent_job, {"count": count,
                                  "seed": public_seed(self.values["randomness"]["experiment_seed"], "parent-sampling")})
        self.models.call("drop", parent_job)
        return result

    def synthesize_children(self, parents):
        generated = {}
        parent_values = {a: value for a, value in parents.items() if a[0] != "child"}
        current_attrs = tuple(a for a in self.domains if a[0] == "child" and a[1] == 1)
        cap = self.values["mechanism"]["max_group_size"]
        order = self.values["mechanism"]["permutation_order"]
        for position in range(cap):
            rows = np.flatnonzero(parents[SIZE] > position)
            for attr in current_attrs:
                generated[position, attr[2], attr[3]] = np.full(len(parents[SIZE]), -1, dtype=np.int64)
            if not len(rows):
                continue
            existing = {a: value[rows] for a, value in parent_values.items()}
            for relative in range(2, min(order, position + 1) + 1):
                earlier = position - relative + 1
                for attr in current_attrs:
                    existing[("child", relative, attr[2], attr[3])] = generated[earlier, attr[2], attr[3]][rows]
            remaining = set(current_attrs)
            waiting = []

            def finish_first():
                job_id, target, domains, attrs, pending = waiting.pop(0)
                wait_started = time.perf_counter()
                if pending:
                    self.fits.append({"job_id": job_id, **self.models.receive(job_id)})
                profile = self.job_timings[job_id]
                profile["final_fit_wait_wall_seconds"] = time.perf_counter() - wait_started
                sample_started = time.perf_counter()
                evidence = {a: existing[a] for a in domains if a in existing and existing[a] is not None}
                sampling = self.models.call("substitute", job_id, {"target": target, "evidence": evidence,
                    "seed": public_seed(self.values["randomness"]["experiment_seed"], [job_id, "sampling"]),
                    "chunk_rows": self.values["execution"]["npm_chunk_tuples"]})
                profile["sampling_wall_seconds"] = time.perf_counter() - sample_started
                profile["sampling"] = sampling["diagnostics"]
                samples = sampling["samples"]
                profile["fit_worker_seconds"] = sum(f["runtime_seconds"] for f in self.fits if f["job_id"] == job_id)
                # Flush completed jobs so a scheduler timeout retains useful profiling evidence.
                with (self.config.output_dir / "child_job_timings.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(json_value({"job_id": job_id, **profile}), allow_nan=False) + "\n")
                generated[position, target[2], target[3]][rows] = samples
                existing[target] = samples
                self.decisions.append({"kind": "target_order", "position": position, "target": target, "conditioning": attrs})
                self.models.call("drop", job_id)

            while remaining:
                worker = self.model_index % len(self.models.workers)
                while worker in self.models.pending:
                    finish_first()
                target = next_attribute(remaining, tuple(existing), self.domains, self.affinities)
                job_id = f"child/{position}/{identity('target', target)}"
                model_started = time.perf_counter()
                attrs = conditioning_scope(target, existing, self.domains, self.affinities, self.values["selection"],
                                           self.values["mrf"]["max_factor_cells"])
                domains, graph, total = self.create_model(job_id, attrs, position + 1, target)
                scopes = self.model_candidates(graph, self.plan["candidates"])
                scopes = tuple(s for s in scopes if len({a[1] for a in s if a[0] == "child"}) <= position + 1)
                self.job_timings[job_id] = {"fit_call_wall_seconds": 0.0,
                    "model_and_candidate_wall_seconds": time.perf_counter() - model_started}
                pending = self.learn(job_id, scopes, position + 1, total, job_id + "/screen", job_id + "/full", async_final=True)
                existing[target] = None
                remaining.remove(target)
                waiting.append((job_id, target, domains, attrs, pending))
                if not pending:
                    while waiting:
                        finish_first()
            while waiting:
                finish_first()
        return generated

    def reconstruct(self, parents, children, existing_parents=None):
        allow_invalid = not self.values["mechanism"].get("hard_domain_support", True)
        schema = load_schema(self.config.schema_path)
        factors = factorize_schema(schema, self.values["mechanism"]["factorization_threshold"],
                                    self.values["mechanism"]["factor_size"])
        count = len(parents[SIZE])
        parent_keys = (np.arange(count, dtype=np.int64) if existing_parents is None
                       else existing_parents[schema.parent.primary_key].to_numpy())
        parent = pd.DataFrame({schema.parent.primary_key: parent_keys})
        for factor in factors:
            if factor.role == "parent":
                parent[factor.column] = factor.decode(tuple(parents[("parent", 0, factor.column, c)]
                                                           for c in range(len(factor.component_domains))),
                    allow_domain_violations=allow_invalid)
        frames = []
        offset = 0
        for position in range(self.values["mechanism"]["max_group_size"]):
            rows = np.flatnonzero(parents[SIZE] > position)
            frame = pd.DataFrame({schema.child.primary_key: np.arange(offset, offset + len(rows), dtype=np.int64),
                                  schema.child.foreign_key: parent_keys[rows]})
            offset += len(rows)
            for factor in factors:
                if factor.role == "child":
                    frame[factor.column] = factor.decode(tuple(children[position, factor.column, c][rows]
                                                              for c in range(len(factor.component_domains))),
                    allow_domain_violations=allow_invalid)
            frames.append(frame)
        child = pd.concat(frames, ignore_index=True)
        parent, child = parent.loc[:, list(schema.parent.file_column_order)], child.loc[:, list(schema.child.file_column_order)]
        from .evaluation import Relations, group_sizes, require_integrity
        relations = Relations(parent, child)
        integrity = require_integrity(relations, schema, self.values["mechanism"]["max_group_size"])
        if not np.array_equal(group_sizes(relations, schema), parents[SIZE]):
            raise RuntimeError("reconstructed child counts differ from sampled parent sizes")
        return relations, integrity


def run_experiment(config: ExperimentConfig):
    if config.values["method"] == "original_privpetal":
        from .original_adapter import run_original
        return run_original(config)
    started = time.perf_counter()
    plan = build_plan(config)
    if plan["status"] != "passed":
        raise ValueError("public preflight failed: " + "; ".join(plan["failures"]))
    output = config.output_dir
    if output.exists() and not config.values["output"]["overwrite"]:
        raise FileExistsError(f"output directory already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "resolved_config.json", config.resolved())
    write_json(output / "preflight_report.json", plan)
    schema, clients = load_schema(config.schema_path), load_manifest(config.manifest_path)
    stages = {stage: (entry["family"], entry["cap"], entry["mu"]) for stage, entry in plan["stages"].items()}
    client_pool = model_pool = coordinator = None
    central_dp = config.values["method"] == "federated_central_dp"
    try:
        client_pool = ClientPool(clients, schema, config, plan["mu_cap"], stages, plan["family_caps"])
        model_pool = MRFPool(config.values["execution"])
        coordinator = Coordinator(config, plan, client_pool, model_pool)
        phases = {}
        tick = time.perf_counter()
        (output / "child_job_timings.jsonl").write_text("", encoding="utf-8")
        coordinator.dependencies()
        phases["dependencies"] = time.perf_counter() - tick
        tick = time.perf_counter()
        parents = coordinator.initialize()
        phases["initialization_and_parents"] = time.perf_counter() - tick
        tick = time.perf_counter()
        children = coordinator.synthesize_children(parents)
        phases["children"] = time.perf_counter() - tick
        relations, integrity = coordinator.reconstruct(parents, children)
        delta = config.values["privacy"]["delta_target"]
        if config.values["method"] == "federated_non_dp":
            ledgers = {}
            privacy_report = {"transport": "visible_exact_non_dp", "epsilon": None, "mu": None}
        elif central_dp:
            ledgers = {"trusted_coordinator": coordinator.broker.central_ledger.report(delta)}
            spent = ledgers["trusted_coordinator"]
            privacy_report = {
                "transport": "central_dp", "noise_location": "coordinator_after_sum",
                "coordinator_visibility": "individual_exact_statistics_and_their_sum",
                "protected_observer": "recipients_of_DP_outputs_not_the_coordinator",
                "secure_aggregation": False, "mu": spent["mu"], "epsilon": spent["epsilon"],
                "diagnostics_note": "timings, resource profiles and exact-reference evaluations are trusted diagnostics, not DP releases",
            }
        else:
            ledgers = client_pool.ledgers(delta)
            privacy_report = {
                "transport": "local_dp" if config.values["method"] == "federated" else "one_trusted_curator",
                "mu": max(ledger["mu"] for ledger in ledgers.values()),
                "epsilon": max(ledger["epsilon"] for ledger in ledgers.values()),
            }
        resources = {"clients": client_pool.resources(), "mrf_workers": model_pool.resources(),
                     "coordinator_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                         * (1 if sys.platform == "darwin" else 1024)}
        report = {"method": config.values["method"], "config_hash": config.config_hash,
                  "schema_hash": schema.schema_hash, "status": "completed", "validation_status": "not_acceptance_validated",
                  "elapsed_seconds": time.perf_counter() - started, "phase_seconds": phases,
                  "privacy": {"accountant": "MU_GDP", "adjacency": "add_remove_root_closure",
                              **privacy_report, "delta": delta,
                              "composition_note": "additional private invocations compose; output directories do not reset privacy"},
                  "measurement": coordinator.broker.report(), "decisions": coordinator.decisions,
                  "mrf_fits": coordinator.fits, "job_timings": coordinator.job_timings,
                  "resources": resources,
                  "synthetic_rows": {"parent": len(relations.parent), "child": len(relations.child)}}
        if config.values["method"] == "federated_non_dp":
            report["privacy"] = {"mode": "non_dp", "guarantee": "No DP guarantee",
                                 "accountant": None, "epsilon": None, "delta": None,
                                 "transport": "visible_exact_non_dp", "noise_location": "none"}
        relations.parent.to_csv(output / "synthetic_parent.csv", index=False)
        relations.child.to_csv(output / "synthetic_child.csv", index=False)
        if config.values["method"] != "federated_non_dp":
            write_json(output / "privacy_ledger.json", ledgers)
        write_json(output / "integrity_report.json", integrity)
        write_json(output / "resources.json", resources)
        write_json(output / "run_report.json", report)
        return report
    except BaseException as error:
        failure = {"status": "aborted", "error": type(error).__name__ if central_dp else str(error),
                   "privacy_note": "releases may have spent privacy budget; do not retry automatically"}
        if config.values["method"] == "federated_non_dp":
            failure["privacy_note"] = "Non-DP execution; no privacy guarantee"
        if central_dp and coordinator is not None:
            ledger = coordinator.broker.central_ledger.report(config.values["privacy"]["delta_target"])
            write_json(output / "privacy_ledger.json", {"trusted_coordinator": ledger})
            failure["central_reserved_mu_squared"] = ledger["mu_squared"]
        write_json(output / "failure_report.json", failure)
        raise
    finally:
        if model_pool is not None:
            model_pool.close()
        if client_pool is not None:
            client_pool.close()