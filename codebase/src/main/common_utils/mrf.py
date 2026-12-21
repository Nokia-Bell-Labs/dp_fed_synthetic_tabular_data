"""One exact NumPy/CuPy junction-tree MRF over public or DP constraints.

Independent adaptation of PrivPetal commit 1793df8532a8a71393cf66508ed58ed70e8e61e3:
MRF/tools.py (initial-degree triangulation and intersection spanning tree),
MRF/markov_random_field.py (marginal residual descent and 25-step backtracking).
Hard domain support and canonical tie-breaking are required by the methodology.
"""

from __future__ import annotations

from itertools import combinations
import math
import time

import networkx as nx
import numpy as np


def compile_structure(domains: dict, scopes: tuple, max_factor_cells: int, max_total_clique_cells: int) -> dict:
    attrs = tuple(sorted(domains))
    if not attrs or any(type(domains[a]) is not int or domains[a] < 1 for a in attrs):
        raise ValueError("MRF domains must be nonempty positive integers")
    graph = nx.Graph()
    graph.add_nodes_from(attrs)
    for scope in scopes:
        if not scope or len(set(scope)) != len(scope) or not set(scope) <= set(attrs):
            raise ValueError("factor scope is outside the model")
        if math.prod(domains[a] for a in scope) > max_factor_cells:
            raise ValueError(f"factor exceeds max_factor_cells: {scope}")
        graph.add_edges_from(combinations(sorted(scope), 2))
    if not nx.is_chordal(graph):
        # Upstream freezes initial degree ordering before elimination.
        work = graph.copy()
        for node in sorted(attrs, key=lambda a: (graph.degree(a), a)):
            fill = tuple(combinations(sorted(work.neighbors(node)), 2))
            work.add_edges_from(fill)
            graph.add_edges_from(fill)
            work.remove_node(node)
    cliques = tuple(sorted(tuple(sorted(c)) for c in nx.find_cliques(graph)))
    cells = tuple(math.prod(domains[a] for a in c) for c in cliques)
    if max(cells) > max_factor_cells or sum(cells) > max_total_clique_cells:
        raise ValueError(f"exact MRF structure exceeds scientific limits: largest={max(cells)}, total={sum(cells)}")
    cg = nx.Graph()
    cg.add_nodes_from(range(len(cliques)))
    for a, b in combinations(range(len(cliques)), 2):
        cg.add_edge(a, b, weight=len(set(cliques[a]) & set(cliques[b])))
    tree = nx.maximum_spanning_tree(cg)
    edges = tuple(sorted(tuple(sorted(e)) for e in tree.edges))
    for attr in attrs:
        containing = [i for i, c in enumerate(cliques) if attr in c]
        if not nx.is_connected(tree.subgraph(containing)):
            raise RuntimeError("junction tree violates running intersection")
    return {"cliques": cliques, "edges": edges, "clique_cells": cells,
            "largest_clique_cells": max(cells), "total_clique_cells": sum(cells),
            "separator_cells": tuple(math.prod(domains[a] for a in set(cliques[i]) & set(cliques[j]))
                                     for i, j in edges),
            "triangulation": "upstream_initial_degree_canonical_ties",
            "spanning_tree": "maximum_intersection_cardinality_canonical_ties"}


class ExactMRF:
    def __init__(self, domains: dict, scopes: tuple, masks: dict, *, device: str,
                 gpu_id: int | None, max_factor_cells: int, max_total_clique_cells: int):
        self.domains = dict(domains)
        self.attrs = tuple(sorted(domains))
        self.limits = max_factor_cells, max_total_clique_cells
        self.device = device
        self.gpu_id = gpu_id
        if device == "cpu":
            if gpu_id is not None:
                raise ValueError("CPU model cannot bind a GPU")
            self.xp = np
        elif device == "cuda":
            import cupy
            if gpu_id is None or gpu_id < 0 or gpu_id >= cupy.cuda.runtime.getDeviceCount():
                raise ValueError("requested CUDA device is not visible")
            cupy.cuda.Device(gpu_id).use()
            self.xp = cupy
        else:
            raise ValueError("device must be cpu or cuda")
        self.masks = {}
        for scope, values in masks.items():
            if tuple(sorted(scope)) != scope:
                raise ValueError("mask axes must be canonical")
            array = self.xp.asarray(values, dtype=bool)
            if array.shape != tuple(domains[a] for a in scope):
                raise ValueError("mask shape differs from its public scope")
            self.masks[scope] = array
        self.graph_scopes = tuple(scopes)
        self.targets = {}
        self.theta = {}
        self.lineage = {}
        self._compile()
        self.beliefs = None
        self.fit_reports = []

    def _compile(self):
        self.plan = compile_structure(self.domains, tuple(set(self.graph_scopes) | set(self.masks) | set(self.targets)),
                                      *self.limits)
        self.cliques = self.plan["cliques"]
        self.tree = {i: [] for i in range(len(self.cliques))}
        for a, b in self.plan["edges"]:
            self.tree[a].append(b)
            self.tree[b].append(a)
        self.parents = {0: None}
        self.order = [0]
        for node in self.order:
            for neighbor in sorted(self.tree[node]):
                if neighbor not in self.parents:
                    self.parents[neighbor] = node
                    self.order.append(neighbor)

    def to_numpy(self, value):
        return np.asarray(value) if self.device == "cpu" else self.xp.asnumpy(value)

    def _container(self, scope):
        containers = [i for i, c in enumerate(self.cliques) if set(scope) <= set(c)]
        if not containers:
            raise ValueError("requested marginal is not contained in an accepted clique")
        return min(containers, key=lambda i: (self.plan["clique_cells"][i], i))

    def _align(self, values, scope, target):
        return values.reshape(tuple(self.domains[a] if a in scope else 1 for a in target))

    def _lse(self, values, axes=None):
        if axes == ():
            return values.copy()
        xp = self.xp
        maximum = xp.max(values, axis=axes, keepdims=True)
        shift = xp.where(xp.isfinite(maximum), maximum, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = shift + xp.log(xp.sum(xp.exp(values - shift), axis=axes, keepdims=True))
        return xp.squeeze(result, axis=axes)

    def _clique_logs(self, factors):
        xp = self.xp
        logs = [xp.zeros(tuple(self.domains[a] for a in c), dtype=xp.float64) for c in self.cliques]
        for scope, theta in factors.items():
            i = self._container(scope)
            logs[i] += self._align(theta, scope, self.cliques[i])
        return logs

    def calibrate(self, evidence=None, *, clique_logs=None):
        xp = self.xp
        # Copy prepared learned potentials: masks/evidence never mutate the workspace.
        logs = (self._clique_logs(self.theta) if clique_logs is None
                else [value.copy() for value in clique_logs])
        for scope, mask in self.masks.items():
            i = self._container(scope)
            logs[i] += self._align(xp.where(mask, 0.0, -xp.inf), scope, self.cliques[i])
        for attr, value in (evidence or {}).items():
            if attr not in self.domains or value < 0 or value >= self.domains[attr]:
                raise ValueError("conditioning evidence is outside the model domain")
            i = self._container((attr,))
            indicator = xp.full(self.domains[attr], -xp.inf, dtype=xp.float64)
            indicator[value] = 0.0
            logs[i] += self._align(indicator, (attr,), self.cliques[i])
        messages = {}

        def send(source, target):
            clique = self.cliques[source]
            value = logs[source].copy()
            for neighbor in self.tree[source]:
                if neighbor != target:
                    separator = tuple(a for a in clique if a in self.cliques[neighbor])
                    value += self._align(messages[neighbor, source], separator, clique)
            separator = tuple(a for a in clique if a in self.cliques[target])
            axes = tuple(i for i, a in enumerate(clique) if a not in separator)
            result = self._lse(value, axes)
            normalizer = self._lse(result)
            if not math.isfinite(float(normalizer)):
                raise FloatingPointError("model has no valid probability support")
            messages[source, target] = result - normalizer

        for node in reversed(self.order[1:]):
            send(node, self.parents[node])
        for node in self.order:
            for neighbor in self.tree[node]:
                if self.parents.get(neighbor) == node:
                    send(node, neighbor)
        beliefs = []
        for node, clique in enumerate(self.cliques):
            value = logs[node].copy()
            for neighbor in self.tree[node]:
                separator = tuple(a for a in clique if a in self.cliques[neighbor])
                value += self._align(messages[neighbor, node], separator, clique)
            z = self._lse(value)
            if not math.isfinite(float(z)):
                raise FloatingPointError("model has no finite partition function")
            beliefs.append(xp.exp(value - z))
        return tuple(beliefs)

    def marginal(self, scope: tuple, beliefs=None):
        if tuple(sorted(scope)) != scope:
            raise ValueError("marginal scope must be canonical")
        i = self._container(scope)
        beliefs = self.beliefs if beliefs is None else beliefs
        if beliefs is None:
            beliefs = self.calibrate()
        axes = tuple(j for j, a in enumerate(self.cliques[i]) if a not in scope)
        return self.xp.sum(beliefs[i], axis=axes) if axes else beliefs[i].copy()

    def add_constraint(self, scope: tuple, probabilities, source_id: str):
        if tuple(sorted(scope)) != scope:
            raise ValueError("constraint axes must be canonical")
        if scope in self.targets:
            return False
        target = self.xp.asarray(probabilities, dtype=self.xp.float64)
        if target.shape != tuple(self.domains[a] for a in scope):
            raise ValueError("constraint shape differs from its scope")
        if (not bool(self.xp.all(self.xp.isfinite(target))) or bool(self.xp.any(target < 0))
                or not math.isclose(float(target.sum()), 1.0, abs_tol=1e-10)):
            raise ValueError("MRF targets must be reconciled probability distributions")
        self.targets[scope] = target.copy()
        self.theta[scope] = self.xp.zeros_like(target)
        self.lineage[scope] = source_id
        self._compile()
        return True

    def fit(self, *, total: float, max_iterations: int, tolerance: float,
            stopping_rule: str = "loss_stagnation"):
        if stopping_rule not in ("loss_stagnation", "residual"):
            raise ValueError("stopping_rule must be loss_stagnation or residual")
        if total <= 0 or not math.isfinite(total) or max_iterations < 1 or tolerance <= 0:
            raise ValueError("invalid fitting parameters")
        if not self.targets:
            raise ValueError("fitting requires at least one public or DP constraint")
        started = time.perf_counter()
        xp = self.xp

        def evaluate(clique_logs=None):
            beliefs = self.calibrate(clique_logs=clique_logs)
            marginals = {scope: self.marginal(scope, beliefs) for scope in self.targets}
            gradients = {scope: marginals[scope] - target for scope, target in self.targets.items()}
            # Reduce on the device before transferring the two final scalars.
            loss = float(sum(xp.sum(g * g) for g in gradients.values())) / 2
            error = float(xp.max(xp.stack([xp.abs(g).sum() for g in gradients.values()])))
            if not math.isfinite(loss):
                raise FloatingPointError("nonfinite MRF loss")
            return loss, error, gradients, marginals, beliefs

        loss, residual, gradient, marginals, beliefs = evaluate()
        initial = loss
        step = 1.0 / total
        termination = "iteration_limited"
        iterations = 0
        last_checkpoint_loss = None
        for iteration in range(max_iterations):
            if stopping_rule == "residual" and residual <= tolerance:
                termination = "marginal_tolerance"
                break
            previous = self.theta
            checkpoint_loss = loss
            step *= 2.0
            accepted = False
            # Rebuild once per iteration, not once per line-search attempt.
            # Canonical marginal potentials remain the persistent model state.
            base_logs = self._clique_logs(previous)
            gradient_logs = self._clique_logs(gradient)
            for _ in range(25):
                trial_logs = [base - step * direction
                              for base, direction in zip(base_logs, gradient_logs)]
                candidate = evaluate(trial_logs)
                new_loss, _, _, new_marginals, _ = candidate
                directional = float(sum(xp.sum(gradient[s] * (marginals[s] - new_marginals[s]))
                                        for s in self.targets))
                # Count-scale upstream alpha becomes step/total on converting
                # targets/residuals to probabilities. Hard masks remain separate.
                if loss - new_loss >= 0.5 * step / total * directional:
                    accepted = True
                    break
                step *= 0.5
            del base_logs, gradient_logs, trial_logs
            if not accepted:
                termination = "line_search_stalled"
                break
            self.theta = {s: old - step * gradient[s] for s, old in previous.items()}
            loss, residual, gradient, marginals, beliefs = candidate
            iterations = iteration + 1
            # Match upstream's pre-update loss at its logging checkpoints.
            # Keep masks, gradients and line search independent of stopping.
            if stopping_rule == "loss_stagnation" and (iteration % 100 == 0 or iteration == max_iterations - 1):
                if iteration > 0.19 * max_iterations and last_checkpoint_loss is not None:
                    if (last_checkpoint_loss == 0.0 or checkpoint_loss / last_checkpoint_loss > 0.99):
                        termination = "loss_stagnation"
                        break
                last_checkpoint_loss = checkpoint_loss
        if stopping_rule == "residual" and residual <= tolerance:
            termination = "marginal_tolerance"
        self.beliefs = beliefs
        report = {"initial_loss": initial, "final_loss": loss, "max_marginal_l1_residual": residual,
                  "iterations": iterations, "termination": termination,
                  "stopping_rule": stopping_rule, "residual_tolerance_met": residual <= tolerance,
                  "stagnation_check_interval": 100, "stagnation_loss_ratio": 0.99,
                  "stagnation_start_fraction": 0.19,
                  "converged": termination == "marginal_tolerance", "dtype": "float64",
                  "device": self.device, "gpu_id": self.gpu_id, "runtime_seconds": time.perf_counter() - started,
                  "largest_clique_cells": self.plan["largest_clique_cells"],
                  "total_clique_cells": self.plan["total_clique_cells"],
                  "line_search_attempts": 25, "armijo_constant": 0.5,
                  "optimizer": "probability_scale_upstream_marginal_residual_descent"}
        self.fit_reports.append(report)
        return report

    def sample(self, count: int, rng: np.random.Generator) -> dict:
        """Ancestral junction-tree sampling, preserving shared separator values."""
        if count < 0:
            raise ValueError("sample count must be nonnegative")
        beliefs = self.beliefs if self.beliefs is not None else self.calibrate()
        output = {}
        for node in self.order:
            clique = self.cliques[node]
            known = tuple(a for a in clique if a in output)
            new = tuple(a for a in clique if a not in output)
            if not new:
                continue
            for attr in new:
                output[attr] = np.empty(count, dtype=np.int64)
            values = self.to_numpy(beliefs[node])
            if known:
                evidence = np.column_stack([output[a] for a in known])
                groups, inverse = np.unique(evidence, axis=0, return_inverse=True)
            else:
                groups, inverse = np.empty((1, 0), dtype=np.int64), np.zeros(count, dtype=np.int64)
            order = np.argsort(inverse, kind="stable")
            boundaries = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(groups)))]
            for i, group in enumerate(groups):
                rows = order[boundaries[i]:boundaries[i + 1]]
                if not len(rows):
                    continue
                fixed = dict(zip(known, group))
                probabilities = values[tuple(int(fixed[a]) if a in fixed else slice(None) for a in clique)].reshape(-1)
                mass = probabilities.sum()
                if not math.isfinite(mass) or mass <= 0:
                    raise FloatingPointError("sampled evidence has zero model support")
                chosen = rng.choice(len(probabilities), size=len(rows), p=probabilities / mass)
                coordinates = np.unravel_index(chosen, tuple(self.domains[a] for a in new))
                for attr, column in zip(new, coordinates):
                    output[attr][rows] = column
        return output

    def sample_target(self, target, evidence: dict, rng: np.random.Generator, chunk_rows: int, diagnostics: dict | None = None) -> np.ndarray:
        """Substitution when all other target-model attributes already exist."""
        if target in evidence or not set(evidence) <= set(self.attrs) - {target}:
            raise ValueError("substitution evidence must be existing model attributes")
        lengths = {len(v) for v in evidence.values()}
        if len(lengths) != 1 or chunk_rows < 1:
            raise ValueError("invalid substitution evidence")
        count = lengths.pop()
        if diagnostics is not None:
            diagnostics.update(rows=count, path="batched_conditionals", distinct_conditioning_tuples=None,
                               exact_calibrations=0)
        result = np.empty(count, dtype=np.int64)
        xp = self.xp
        if set(evidence) != set(self.attrs) - {target}:
            # A validity factor can require a not-yet-synthesized component.
            # Integrate it with the same exact junction-tree inference engine.
            keys = tuple(sorted(evidence))
            rows = np.column_stack([evidence[a] for a in keys])
            groups, inverse = np.unique(rows, axis=0, return_inverse=True)
            if diagnostics is not None:
                diagnostics.update(path="exact_per_conditioning_tuple",
                                   distinct_conditioning_tuples=len(groups), exact_calibrations=len(groups))
            order = np.argsort(inverse, kind="stable")
            boundaries = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(groups))) ]
            for i, values in enumerate(groups):
                selected = order[boundaries[i]:boundaries[i + 1]]
                beliefs = self.calibrate(dict(zip(keys, map(int, values))))
                probabilities = self.to_numpy(self.marginal((target,), beliefs))
                result[selected] = rng.choice(self.domains[target], len(selected), p=probabilities / probabilities.sum())
            return result
        for start in range(0, count, chunk_rows):
            end = min(count, start + chunk_rows)
            known = {a: xp.asarray(v[start:end], dtype=xp.int64) for a, v in evidence.items()}
            logp = xp.zeros((end - start, self.domains[target]), dtype=xp.float64)
            for scope, value in self.theta.items():
                if target in scope:
                    indices = tuple(xp.arange(self.domains[target])[None, :] if a == target
                                    else known[a][:, None] for a in scope)
                    logp += value[indices]
            for scope, mask in self.masks.items():
                if target in scope:
                    indices = tuple(xp.arange(self.domains[target])[None, :] if a == target
                                    else known[a][:, None] for a in scope)
                    logp += xp.where(mask[indices], 0.0, -xp.inf)
            maximum = logp.max(axis=1, keepdims=True)
            if not bool(xp.all(xp.isfinite(maximum))):
                raise FloatingPointError("synthetic conditioning tuple has no valid support")
            prob = xp.exp(logp - maximum)
            prob /= prob.sum(axis=1, keepdims=True)
            cdf = xp.cumsum(prob, axis=1)
            cdf[:, -1] = 1.0
            uniforms = xp.asarray(rng.random(end - start))
            result[start:end] = self.to_numpy(xp.sum(cdf <= uniforms[:, None], axis=1))
        return result
