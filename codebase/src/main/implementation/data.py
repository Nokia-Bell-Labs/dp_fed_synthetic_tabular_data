"""Public one-FK schema, client manifest, and fixed-base domain representation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import canonical_id, fields, integer, load_json, resolve_path, text_value


SCHEMA_VERSION = "fedprivpetal-one-fk-v1"


@dataclass(frozen=True)
class TableSchema:
    table: str
    primary_key: str
    foreign_key: str | None
    attributes: tuple[tuple[str, int], ...]
    file_column_order: tuple[str, ...]

    @property
    def domains(self) -> dict[str, int]:
        return dict(self.attributes)


@dataclass(frozen=True)
class RelationalSchema:
    parent: TableSchema
    child: TableSchema

    @property
    def schema_hash(self) -> str:
        # Attribute order is explicit because it participates in the public schema.
        return canonical_id(SCHEMA_VERSION, asdict(self))


def _table(value: dict, role: str) -> TableSchema:
    required = ("table", "primary_key", "attributes")
    if role == "child":
        required = (*required, "foreign_key")
    fields(value, required, role, optional=("file_column_order",))
    name = text_value(value["table"], f"{role}.table")
    pk = text_value(value["primary_key"], f"{role}.primary_key")
    fk = text_value(value["foreign_key"], "child.foreign_key") if role == "child" else None
    if pk == fk:
        raise ValueError("child primary and foreign keys must be distinct columns")
    attrs = value["attributes"]
    if not isinstance(attrs, dict):
        raise ValueError(f"{role}.attributes must be an object")
    domains = []
    for attr, metadata in attrs.items():
        text_value(attr, "attribute name")
        if attr in (pk, fk):
            raise ValueError("keys cannot be modeled attributes")
        fields(metadata, ("domain_size",), f"{role}.{attr}")
        domains.append((attr, integer(metadata["domain_size"], f"{role}.{attr}.domain_size")))
    expected = (pk, *(() if fk is None else (fk,)), *attrs)
    order = value.get("file_column_order", list(expected))
    if (not isinstance(order, list) or any(not isinstance(column, str) for column in order)
            or len(order) != len(set(order)) or set(order) != set(expected)):
        raise ValueError(f"{role}.file_column_order must contain each declared key and attribute once")
    return TableSchema(name, pk, fk, tuple(domains), tuple(order))


def load_schema(path: str | Path) -> RelationalSchema:
    value = load_json(path)
    fields(value, ("schema_version", "parent", "child"), "schema")
    if value["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    parent, child = _table(value["parent"], "parent"), _table(value["child"], "child")
    if parent.table == child.table:
        raise ValueError("the parent and child must be distinct relations")
    return RelationalSchema(parent, child)


@dataclass(frozen=True)
class ClientFiles:
    client_id: str
    parent: Path
    child: Path


def load_manifest(path: str | Path) -> tuple[ClientFiles, ...]:
    path = Path(path).resolve()
    value = load_json(path)
    fields(value, ("manifest_version", "clients"), "manifest")
    if type(value["manifest_version"]) is not int or value["manifest_version"] != 1:
        raise ValueError("manifest_version must be 1")
    if not isinstance(value["clients"], list) or not value["clients"]:
        raise ValueError("clients must be a nonempty list (individual clients may be empty)")
    clients = []
    for item in value["clients"]:
        fields(item, ("client_id", "parent", "child"), "client")
        clients.append(ClientFiles(text_value(item["client_id"], "client_id"),
                                   resolve_path(path.parent, item["parent"]),
                                   resolve_path(path.parent, item["child"])))
    if len({item.client_id for item in clients}) != len(clients):
        raise ValueError("client IDs must be unique")
    return tuple(sorted(clients, key=lambda item: item.client_id))


@dataclass(frozen=True)
class FactorizedAttribute:
    role: str
    column: str
    domain_size: int
    component_domains: tuple[int, ...]
    factor_size: int

    @property
    def factorized(self) -> bool:
        return len(self.component_domains) == 2

    def encode(self, values) -> tuple[np.ndarray, ...]:
        values = np.asarray(values)
        if (values.dtype.kind not in "iu" or np.any(values < 0)
                or np.any(values >= self.domain_size)):
            raise ValueError("attribute values must be integers within their public domain")
        if not self.factorized:
            return (values.copy(),)
        return values // self.factor_size, values % self.factor_size

    def decode(self, components, *, allow_domain_violations: bool = False) -> np.ndarray:
        if len(components) != len(self.component_domains):
            raise ValueError("wrong number of factor components")
        arrays = tuple(np.asarray(value) for value in components)
        if len({value.shape for value in arrays}) != 1:
            raise ValueError("factor component shapes must agree")
        for value, size in zip(arrays, self.component_domains):
            if value.dtype.kind not in "iu" or np.any(value < 0) or np.any(value >= size):
                raise ValueError("invalid factor component")
        values = arrays[0] * self.factor_size + arrays[1] if self.factorized else arrays[0].copy()
        if not allow_domain_violations and np.any(values >= self.domain_size):
            raise ValueError("invalid factor code; never remap an out-of-domain sample")
        return values

    def validity_mask(self) -> np.ndarray:
        if not self.factorized:
            return np.ones(self.component_domains, dtype=bool)
        high, low = self.component_domains
        return np.arange(high)[:, None] * self.factor_size + np.arange(low)[None, :] < self.domain_size


def factorize_schema(schema: RelationalSchema, threshold: int, factor_size: int) -> tuple[FactorizedAttribute, ...]:
    integer(threshold, "factorization_threshold")
    integer(factor_size, "factor_size")
    result = []
    for role, table in (("parent", schema.parent), ("child", schema.child)):
        for column, size in table.attributes:
            # Pinned PrivPetal's two-component fixed-base representation, with
            # the methodology's hard support for non-exactly-factorable domains.
            domains = ((size + factor_size - 1) // factor_size, factor_size) if size > threshold else (size,)
            result.append(FactorizedAttribute(role, column, size, domains, factor_size))
    return tuple(result)


@dataclass(frozen=True, order=True)
class Attribute:
    """Structured names avoid collisions with arbitrary user column names."""

    role: str
    position: int
    column: str
    component: int

    @property
    def semantic_id(self) -> str:
        return canonical_id("attribute-v1", asdict(self))


SIZE_ATTRIBUTE = Attribute("group_size", 0, "", 0)


def expanded_domains(factors: tuple[FactorizedAttribute, ...], max_group_size: int,
                     permutation_order: int) -> dict[Attribute, int]:
    domains = {SIZE_ATTRIBUTE: max_group_size + 1}
    for factor in factors:
        positions = (0,) if factor.role == "parent" else range(1, min(max_group_size, permutation_order) + 1)
        for position in positions:
            for component, size in enumerate(factor.component_domains):
                domains[Attribute(factor.role, position, factor.column, component)] = size
    return domains


def valid_size_blocks(scope: tuple[Attribute, ...], bins: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    positions = {attr.position for attr in scope if attr.role == "child"}
    minimum_size = len(positions)
    return tuple(valid for block in bins if (valid := tuple(size for size in block if size >= minimum_size)))
