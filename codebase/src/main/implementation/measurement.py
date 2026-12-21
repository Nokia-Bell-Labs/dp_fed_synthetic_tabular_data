"""Local statistics, DP sources, and explicit non-private measurements."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations, permutations
import math
import threading

import numpy as np
import pandas as pd

from main.common_utils.npm import LocalPartition, count_npm, histogram
from main.common_utils.privacy import CENTRAL_MECHANISM, NON_DP_MECHANISM, Descriptor, Ledger, identity
from .data import ClientFiles, RelationalSchema, factorize_schema


def scope_key(attr) -> tuple:
    return attr.role, attr.position, attr.column, attr.component


def full_measurement_key(scope: tuple) -> tuple:
    """Identify full NPMs up to bijective renaming of child positions.

    Roots are averaged over ordered draws without replacement, so position
    renaming only permutes tensor axes. Keep attributes grouped by child:
    two attributes of one child are not equivalent to one on each of two.
    This key is scoped to one broker's fixed schema, bins and normalization;
    it must not be used for projected sources with different public matrices.
    """
    fixed = tuple(sorted(a for a in scope if a[0] != "child"))
    positions = sorted({a[1] for a in scope if a[0] == "child"})
    groups = tuple(sorted(tuple(sorted((a[2], a[3]) for a in scope if a[0] == "child" and a[1] == p))
                          for p in positions))
    return fixed, groups


def public_seed(seed: int, semantic) -> int:
    return int(identity("public-random-stream", [seed, semantic])[:16], 16)


@dataclass
class Projection:
    matrices: tuple[np.ndarray, ...]
    kind: str

    @property
    def dimension(self):
        return math.prod(matrix.shape[1] for matrix in self.matrices)

    @property
    def sensitivity(self):
        return math.prod(float(np.linalg.norm(matrix, axis=1).max()) for matrix in self.matrices)

    @property
    def hash(self):
        digest = hashlib.sha256()
        digest.update(self.kind.encode())
        for matrix in self.matrices:
            digest.update(str(matrix.shape).encode())
            digest.update(matrix.astype("<f8", copy=False).tobytes(order="C"))
        return digest.hexdigest()

    def apply(self, values):
        if self.kind == "gaussian":
            return np.asarray(values).reshape(-1) @ self.matrices[0]
        # Contract each factor separately; never materialize the Kronecker matrix.
        result = np.asarray(values)
        for axis, matrix in enumerate(self.matrices):
            result = np.tensordot(result, matrix, axes=(axis, 0))
            result = np.moveaxis(result, -1, axis)
        return result.reshape(-1)


def make_projection(scope: tuple, shape: tuple, kind: str, dimension: int, seed: int,
                    component_dimensions: tuple = ()) -> Projection:
    if kind == "gaussian":
        rng = np.random.default_rng(seed)
        return Projection((rng.normal(size=(math.prod(shape), dimension)) / math.sqrt(dimension),), kind)
    if kind != "kronecker_gaussian" or len(component_dimensions) != len(scope):
        raise ValueError("invalid projected descriptor")
    matrices = []
    for attr, size, width in zip(scope, shape, component_dimensions):
        rng = np.random.default_rng(public_seed(seed, ["R-component", attr]))
        matrices.append(rng.normal(size=(size, width)) / math.sqrt(width))
    projection = Projection(tuple(matrices), kind)
    if projection.dimension != dimension:
        raise ValueError("Kronecker component dimensions do not match the projection width")
    return projection


def load_local_partition(files: tuple[ClientFiles, ...], schema: RelationalSchema, mechanism: dict,
                         row_bounds=None) -> LocalPartition:
    """Called only inside a client worker; pooled mode supplies all client paths."""
    parent_parts, child_parts = [], []
    for paths in files:
        parent, child = pd.read_csv(paths.parent), pd.read_csv(paths.child)
        if row_bounds is not None:
            bound = row_bounds[paths.client_id]
            if len(parent) > bound["parent_rows"] or len(child) > bound["child_rows"]:
                raise ValueError("local population exceeds its declared public resource bound")
        for frame, table in ((parent, schema.parent), (child, schema.child)):
            if not set(table.file_column_order) <= set(frame.columns):
                raise ValueError("invalid local columns")
            if frame[table.primary_key].isna().any() or frame[table.primary_key].duplicated().any():
                raise ValueError("invalid local primary keys")
            for attr, size in table.attributes:
                values = frame[attr].to_numpy()
                if (values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values >= size)) and len(values):
                    raise ValueError("invalid local domain")
        if not child[schema.child.foreign_key].isin(parent[schema.parent.primary_key]).all():
            raise ValueError("local closure violation")
        parent_parts.append(parent)
        child_parts.append(child)
    parent = pd.concat(parent_parts, ignore_index=True)
    child = pd.concat(child_parts, ignore_index=True)
    if parent[schema.parent.primary_key].duplicated().any():
        raise ValueError("pooled root ownership overlaps")
    if child[schema.child.primary_key].duplicated().any():
        raise ValueError("pooled child primary keys overlap")
    # Clipping is by declared child key, independently inside each root.
    child = child.sort_values(schema.child.primary_key, kind="stable")
    child = child.groupby(schema.child.foreign_key, sort=False).head(mechanism["max_group_size"])
    owner = pd.Index(parent[schema.parent.primary_key]).get_indexer(child[schema.child.foreign_key])
    order = np.argsort(owner, kind="stable")
    child = child.iloc[order]
    sizes = np.bincount(owner, minlength=len(parent)).astype(np.int64)
    starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64) if len(parent) else np.empty(0, dtype=np.int64)
    parent_columns, child_columns = {}, {}
    for factor in factorize_schema(schema, mechanism["factorization_threshold"], mechanism["factor_size"]):
        table = parent if factor.role == "parent" else child
        values = table[factor.column].to_numpy(dtype=np.int64)
        for index, column in enumerate(factor.encode(values)):
            (parent_columns if factor.role == "parent" else child_columns)[factor.column, index] = column
    return LocalPartition(parent_columns, child_columns, sizes, starts)


class ClientMeasurements:
    def __init__(self, client_id, files, schema, mechanism, chunk_tuples, mu_cap, stages, row_bounds=None,
                 family_limits=None, *, central_dp=False, non_dp=False, root_sensitivity=1.0):
        if not np.isfinite(root_sensitivity) or root_sensitivity < 1:
            raise ValueError("invalid root contribution bound")
        self.root_sensitivity = root_sensitivity
        self.client_id = client_id
        self.schema_hash = schema.schema_hash
        self.mechanism = dict(mechanism)
        self.chunk_tuples = chunk_tuples
        self.data = load_local_partition(files, schema, mechanism, row_bounds)
        self.sibling_total = None
        if "sibling_size" in stages:
            # load_local_partition retains parent input order, including empty baskets.
            owners = pd.concat([pd.read_csv(f.parent, usecols=["user_id"]) for f in files],
                               ignore_index=True)["user_id"]
            size = pd.Series(self.data.sizes.astype(float) / mechanism["max_group_size"])
            group = size.groupby(owners)
            count = group.size()
            numerator = group.sum()**2 - (size**2).groupby(owners).sum()
            eligible = count >= 2
            self.sibling_total = float((numerator[eligible] / (count[eligible] * (count[eligible]-1))).sum())
        self.non_dp = non_dp
        self.central_dp = central_dp
        self.ledger = None if central_dp or non_dp else Ledger(client_id, mu_cap, stages, family_limits)
        self.used_slots = set()
        self.random = None if central_dp or non_dp else np.random.default_rng()  # never the experiment seed

    def release(self, descriptor: Descriptor) -> list[np.ndarray]:
        if (descriptor.mechanism_version == NON_DP_MECHANISM) != self.non_dp:
            raise PermissionError("descriptor does not match non-DP client mode")
        if (descriptor.mechanism_version == CENTRAL_MECHANISM) != self.central_dp:
            raise PermissionError("descriptor mechanism does not match the client mode")
        if self.client_id not in descriptor.clients:
            raise PermissionError("client is not in the declared participant set")
        if descriptor.schema_hash != self.schema_hash:
            raise PermissionError("descriptor schema does not match the client contract")
        projection = None
        if descriptor.release_type == "projected":
            projection = make_projection(descriptor.scope, descriptor.shape, descriptor.projection_kind,
                                         descriptor.projection_dimension, descriptor.projection_seed,
                                         descriptor.projection_component_dimensions)
            if projection.hash != descriptor.projection_hash or projection.sensitivity * self.root_sensitivity != descriptor.sensitivity:
                raise PermissionError("projection identity or sensitivity mismatch")
        elif descriptor.release_type == "sibling_size":
            if self.sibling_total is None or descriptor.stage != "sibling_size" or descriptor.sensitivity != 1:
                raise PermissionError("unplanned user-level sibling measurement")
        elif descriptor.sensitivity != self.root_sensitivity:
            raise PermissionError("release sensitivity does not match the root contribution bound")
        if descriptor.release_type == "sibling_size":
            exact = [np.array([self.sibling_total])]
        elif descriptor.release_type == "group_size":
            exact = [histogram(self.data, self.mechanism["max_group_size"])]
        else:
            exact = count_npm(self.data, descriptor.scope, descriptor.shape, descriptor.bins,
                              self.mechanism["permutation_order"], self.chunk_tuples)
        # Central expenditure is reserved by the broker before requesting exact
        # replies. Clients retain replay protection, not a local DP claim.
        if self.central_dp or self.non_dp:
            slot = (descriptor.stage, descriptor.slot)
            if slot in self.used_slots:
                raise PermissionError("an exact client response cannot be retried")
            self.used_slots.add(slot)
        else:
            self.ledger.charge(descriptor)
        responses = []
        for block in exact:
            value = projection.apply(block) if projection is not None else block
            if self.central_dp or self.non_dp:
                responses.append(value)
            else:
                responses.append(value + self.random.normal(scale=descriptor.sigma, size=value.shape))
        return responses


def reconcile_histogram(raw: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(raw, dtype=np.float64), 0)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("nonfinite group-size release")
    total = int(np.rint(values.sum()))
    integer = np.floor(values).astype(np.int64)
    remaining = total - int(integer.sum())
    order = np.argsort(-(values - integer), kind="stable")
    integer[order[:remaining]] += 1
    return integer


def simplex(values: np.ndarray, total: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or not math.isfinite(total) or total < 0:
        raise ValueError("invalid simplex input")
    if total == 0:
        return np.zeros_like(values)
    sorted_values = np.sort(values.reshape(-1))[::-1]
    adjusted = np.cumsum(sorted_values) - total
    eligible = np.flatnonzero(sorted_values - adjusted / np.arange(1, len(sorted_values) + 1) > 0)
    rho = eligible[-1]
    threshold = adjusted[rho] / (rho + 1)
    return np.maximum(values - threshold, 0)


@dataclass
class Source:
    descriptor: Descriptor
    raw: tuple[np.ndarray, ...]
    aggregate_variance: float
    reconciled: tuple[np.ndarray, ...] | None = None


@dataclass
class Marginal:
    scope: tuple
    counts: np.ndarray
    source_id: str
    sizes: tuple[int, ...]


class Broker:
    """Serialize source acquisition, reuse, and canonical client aggregation."""

    def __init__(self, clients, max_bytes: int, *, central_ledger: Ledger | None = None, non_dp=False):
        self.clients = clients
        self.non_dp = non_dp
        if central_ledger is not None and central_ledger.participants is None:
            raise ValueError("central acquisition requires a coordinator-owned ledger")
        self.central_ledger = central_ledger
        self.random = np.random.default_rng() if central_ledger is not None else None
        self.max_bytes = max_bytes
        self.sources = {}
        self.marginals = {}
        self.source_bytes = 0
        self.cache_hits = 0
        self.histogram = None
        self.histogram_source_id = None
        self.initial_inventory = None
        self._lock = threading.RLock()

    def acquire(self, descriptor: Descriptor) -> Source:
        with self._lock:
            if (descriptor.mechanism_version == NON_DP_MECHANISM) != self.non_dp:
                raise PermissionError("descriptor does not match non-DP broker mode")
            if (descriptor.mechanism_version == CENTRAL_MECHANISM) != (self.central_ledger is not None):
                raise PermissionError("descriptor mechanism does not match the broker mode")
            if descriptor.source_id in self.sources:
                self.cache_hits += 1
                return self.sources[descriptor.source_id]
            if descriptor.release_type == "group_size":
                cells = sum(len(block) for block in descriptor.bins)
            else:
                cells = len(descriptor.bins) * (descriptor.projection_dimension if descriptor.release_type == "projected"
                                               else math.prod(descriptor.shape))
            required = cells * 8 * (2 if descriptor.release_type == "full" else 1)
            rollup_reservation = 0
            if descriptor.release_type == "full":
                expanded_shape = tuple(len(self.histogram) if attr[0] == "group_size" else size
                                       for attr, size in zip(descriptor.scope, descriptor.shape))
                rollup_reservation = 8 * (math.prod(size + 1 for size in expanded_shape) - 1)
                positions = {attr[1] for attr in descriptor.scope if attr[0] == "child"}
                rollup_reservation *= math.perm(self.clients.permutation_order, len(positions))
            if self.source_bytes + required + rollup_reservation > self.max_bytes:
                raise MemoryError("preflighted server measurement capacity exhausted before acquisition")
            if self.central_ledger is not None:
                self.central_ledger.charge(descriptor)
            replies = self.clients.release(descriptor)
            if tuple(sorted(replies)) != descriptor.clients:
                raise RuntimeError("client dropout or unexpected participant; run aborted")
            aggregate = None
            for client_id in descriptor.clients:
                blocks = replies[client_id]
                if aggregate is None:
                    aggregate = [np.array(value, dtype=np.float64, copy=True) for value in blocks]
                else:
                    if len(blocks) != len(aggregate):
                        raise ValueError("client response block count mismatch")
                    for current, value in zip(aggregate, blocks):
                        if current.shape != value.shape:
                            raise ValueError("client response shape mismatch")
                        current += value
            # Central-DP noise is added in place inside the trusted boundary.
            # The explicit non-DP mode retains the exact aggregate.
            del replies
            if self.central_ledger is not None:
                for current in aggregate:
                    current += self.random.normal(scale=descriptor.sigma, size=current.shape)
            for value in aggregate:
                if not np.all(np.isfinite(value)):
                    raise FloatingPointError("nonfinite aggregated release")
                value.setflags(write=False)
            variance = descriptor.sigma ** 2
            if self.central_ledger is None:
                variance *= len(descriptor.clients)
            source = Source(descriptor, tuple(aggregate), variance)
            if descriptor.release_type == "group_size":
                self.histogram = reconcile_histogram(source.raw[0])
                self.histogram_source_id = descriptor.source_id
            elif descriptor.release_type == "full":
                if self.histogram is None:
                    raise RuntimeError("group histogram must precede full NPMs")
                source.reconciled = tuple(simplex(values, float(self.histogram[list(block)].sum()))
                                          for block, values in zip(descriptor.bins, aggregate))
            if self.central_ledger is not None:
                self.central_ledger.commit(descriptor)
            self.sources[descriptor.source_id] = source
            self.source_bytes += required
            return source

    def register_full(self, source: Source, domains: dict) -> None:
        if source.reconciled is None:
            raise ValueError("only reconciled full NPMs can enter M_all")
        scope = source.descriptor.scope
        size_axes = [i for i, attr in enumerate(scope) if attr[0] == "group_size"]
        shape = tuple(domains[attr] for attr in scope)
        expanded = np.zeros(shape, dtype=np.float64)
        for block, counts in zip(source.descriptor.bins, source.reconciled):
            total = float(self.histogram[list(block)].sum())
            if not total:
                continue
            if size_axes:
                axis = size_axes[0]
                for size in block:
                    index = [slice(None)] * len(scope)
                    index[axis] = size
                    expanded[tuple(index)] += np.squeeze(counts, axis=axis) * self.histogram[size] / total
            else:
                expanded += counts
        sizes = tuple(sorted(size for block in source.descriptor.bins for size in block))
        source_positions = sorted({a[1] for a in scope if a[0] == "child"})
        target_positions = sorted({a[1] for a in domains if a[0] == "child"})
        for positions in permutations(target_positions, len(source_positions)):
            mapping = dict(zip(source_positions, positions))
            renamed = tuple((a[0], mapping[a[1]], a[2], a[3]) if a[0] == "child" else a for a in scope)
            for arity in range(1, len(scope) + 1):
                for indices in combinations(range(len(scope)), arity):
                    unsorted = tuple(renamed[i] for i in indices)
                    subset = tuple(sorted(unsorted))
                    if subset == (("group_size", 0, "", 0),):
                        continue  # The canonical histogram already covers every size.
                    key = (subset, sizes)
                    if key in self.marginals:
                        continue
                    axes = tuple(i for i in range(len(scope)) if i not in indices)
                    derived = expanded.sum(axis=axes) if axes else expanded.copy()
                    derived = derived.transpose(tuple(unsorted.index(a) for a in subset)).copy()
                    if self.source_bytes + derived.nbytes > self.max_bytes:
                        raise MemoryError("preflighted M_all capacity exhausted")
                    self.marginals[key] = Marginal(subset, derived, source.descriptor.source_id, sizes)
                    self.source_bytes += derived.nbytes

    def _available(self, scope: tuple, minimum_size: int):
        if self.histogram is None:
            return None
        size_attr = ("group_size", 0, "", 0)
        augmented = tuple(sorted(set(scope) | {size_attr}))
        needed = set(range(minimum_size, len(self.histogram)))
        if augmented == (size_attr,):
            return Marginal(augmented, self.histogram, self.histogram_source_id,
                            tuple(range(len(self.histogram))))
        for (available, sizes), marginal in self.marginals.items():
            if available == augmented and needed <= set(sizes):
                return marginal
        return None

    def has_marginal(self, scope: tuple, minimum_size: int) -> bool:
        """Probe coverage without copying tensors or recording a consumed hit."""
        return self._available(scope, minimum_size) is not None

    def lookup(self, scope: tuple, minimum_size: int) -> Marginal | None:
        marginal = self._available(scope, minimum_size)
        if marginal is None:
            return None
        size_attr = ("group_size", 0, "", 0)
        counts = marginal.counts.astype(np.float64, copy=True)
        axis = marginal.scope.index(size_attr)
        index = [slice(None)] * counts.ndim
        index[axis] = slice(0, minimum_size)
        counts[tuple(index)] = 0
        if size_attr not in scope:
            counts = counts.sum(axis=axis)
        self.cache_hits += 1
        return Marginal(scope, counts, marginal.source_id, tuple(range(minimum_size, len(self.histogram))))

    def freeze_initial(self):
        self.initial_inventory = [{"scope": scope, "sizes": sizes, "source_id": marginal.source_id}
                                  for (scope, sizes), marginal in sorted(self.marginals.items())]
        self.initial_inventory.insert(0, {"scope": (("group_size", 0, "", 0),),
                                          "sizes": tuple(range(len(self.histogram))),
                                          "source_id": self.histogram_source_id})

    def report(self):
        return {"source_bytes": self.source_bytes, "cache_hits": self.cache_hits,
                "histogram_source_id": self.histogram_source_id,
                "source_count": len(self.sources), "initial_inventory": self.initial_inventory,
                "sources": [{"descriptor": asdict(source.descriptor),
                             "source_id": source.descriptor.source_id,
                             "aggregate_variance": source.aggregate_variance}
                            for source in self.sources.values()],
                "marginal_lineage": [{"scope": scope, "sizes": sizes, "source_id": value.source_id}
                                     for (scope, sizes), value in sorted(self.marginals.items())]}