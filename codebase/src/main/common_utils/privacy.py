"""Gaussian-DP accounting for client or trusted-coordinator measurements.

The privacy unit is addition/removal of one root and its retained child closure.
No client-count amplification or deterministic production noise is provided.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

from scipy.optimize import brentq
from scipy.special import log_ndtr


NORMALIZATION = "ORDERED_WITHOUT_REPLACEMENT_ROOT_MASS_ONE_COUNT_SCALE_V1"
NON_DP_MECHANISM = "fedprivpetal-non-dp-v1"
CENTRAL_MECHANISM = "fedprivpetal-trusted-coordinator-gdp-v1"


def identity(kind: str, payload) -> str:
    encoded = json.dumps([kind, payload], sort_keys=True, separators=(",", ":"),
                         allow_nan=False, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def delta_from_mu(epsilon: float, mu: float) -> float:
    if not math.isfinite(epsilon) or epsilon < 0 or not math.isfinite(mu) or mu < 0:
        raise ValueError("epsilon and mu must be finite and nonnegative")
    if mu == 0:
        return 0.0
    a = float(log_ndtr(-epsilon / mu + mu / 2))
    b = epsilon + float(log_ndtr(-epsilon / mu - mu / 2))
    return math.exp(a) * (-math.expm1(min(0.0, b - a)))


def mu_from_epsilon_delta(epsilon: float, delta: float) -> float:
    if not math.isfinite(epsilon) or epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("epsilon must be positive and delta in (0,1)")
    upper = 1.0
    while delta_from_mu(epsilon, upper) < delta:
        upper *= 2
    return float(brentq(lambda mu: delta_from_mu(epsilon, mu) - delta, 0, upper, xtol=1e-14))


def epsilon_from_mu_delta(mu: float, delta: float) -> float:
    if not math.isfinite(mu) or mu < 0 or not 0 < delta < 1:
        raise ValueError("mu must be nonnegative and delta in (0,1)")
    if delta_from_mu(0, mu) <= delta:
        return 0.0
    upper = 1.0
    while delta_from_mu(upper, mu) > delta:
        upper *= 2
    return float(brentq(lambda epsilon: delta_from_mu(epsilon, mu) - delta, 0, upper))


@dataclass(frozen=True)
class Descriptor:
    schema_hash: str
    family: str
    purpose: str
    stage: str
    round: int
    slot: int
    scope: tuple[tuple[str, int, str, int], ...]
    bins: tuple[tuple[int, ...], ...]
    shape: tuple[int, ...]
    release_type: str
    mu: float
    sensitivity: float
    clients: tuple[str, ...]
    projection_kind: str = "none"
    projection_dimension: int = 0
    projection_seed: int = 0
    projection_hash: str = ""
    projection_component_dimensions: tuple[int, ...] = ()
    mechanism_version: str = "fedprivpetal-visible-gdp-v1"
    normalization: str = NORMALIZATION

    def __post_init__(self):
        if self.release_type not in ("group_size", "full", "projected", "sibling_size"):
            raise ValueError("unsupported release type")
        expected = "one-bounded-pair-mean-per-user" if self.release_type == "sibling_size" else NORMALIZATION
        if self.normalization != expected:
            raise ValueError("unsupported normalization")
        if tuple(sorted(set(self.scope))) != self.scope or len(self.shape) != len(self.scope):
            raise ValueError("scope must be canonical and match the domain shape")
        if any(type(size) is not int or size < 1 for size in self.shape):
            raise ValueError("invalid domain shape")
        flat = [size for block in self.bins for size in block]
        if not self.bins or any(not block or tuple(sorted(set(block))) != block for block in self.bins):
            raise ValueError("bins must contain sorted distinct sizes")
        if len(flat) != len(set(flat)) or any(type(size) is not int or size < 0 for size in flat):
            raise ValueError("bins must be disjoint nonnegative sizes")
        if self.clients != tuple(sorted(set(self.clients))) or not self.clients:
            raise ValueError("a descriptor needs a canonical participant set")
        if any(type(value) is not int or value < 0 for value in (self.round, self.slot, self.projection_seed)):
            raise ValueError("round, slot, and projection seed must be nonnegative integers")
        if self.mechanism_version == NON_DP_MECHANISM:
            if self.mu != 0 or not math.isfinite(self.sensitivity) or self.sensitivity <= 0:
                raise ValueError("non-DP measurements require mu=0 and positive finite sensitivity")
        elif any(not math.isfinite(v) or v <= 0 for v in (self.mu, self.sensitivity)):
            raise ValueError("fresh releases require positive finite mu and sensitivity")
        if self.release_type == "projected":
            if (self.projection_kind not in ("gaussian", "kronecker_gaussian")
                    or self.projection_dimension < 1 or not self.projection_hash):
                raise ValueError("projected release requires complete public projection metadata")
        elif self.projection_kind != "none" or self.projection_dimension or self.projection_hash:
            raise ValueError("full releases cannot include projections")

    @property
    def source_id(self) -> str:
        return identity("release-descriptor-v1", asdict(self))

    @property
    def sigma(self) -> float:
        return 0.0 if self.mechanism_version == NON_DP_MECHANISM else self.sensitivity / self.mu


class Ledger:
    """Charge before acquisition; optional participants give central ownership.

    A central charge is a conservative reservation, even if acquisition fails.
    Participant IDs are never replaced by the coordinator's ledger owner ID.
    """

    def __init__(self, client_id: str, mu_cap: float, stage_limits: dict[str, tuple[str, int, float]],
                 family_limits: dict[str, int] | None = None, *,
                 participants: tuple[str, ...] | None = None):
        self.client_id = client_id
        if participants is not None and (not participants or participants != tuple(sorted(set(participants)))):
            raise ValueError("central ledger requires canonical participants")
        self.participants = participants
        self.mu_cap = mu_cap
        self.stage_limits = dict(stage_limits)
        stage_family_caps = {}
        for family, cap, _ in stage_limits.values():
            stage_family_caps[family] = stage_family_caps.get(family, 0) + cap
        self.family_limits = dict(stage_family_caps if family_limits is None else family_limits)
        if (not set(stage_family_caps) <= set(self.family_limits)
                or any(type(cap) is not int or cap < 0 or cap > stage_family_caps.get(family, 0)
                       for family, cap in self.family_limits.items())):
            raise ValueError("invalid public family release limits")
        self.family_used = {family: 0 for family in self.family_limits}
        self.charges: dict[str, dict] = {}
        self.slots: set[tuple[str, int]] = set()

    @property
    def mu_squared(self) -> float:
        return math.fsum(item["mu_squared"] for item in self.charges.values())

    def charge(self, descriptor: Descriptor) -> None:
        if descriptor.mechanism_version == NON_DP_MECHANISM:
            raise PermissionError("non-DP measurements cannot enter a DP ledger")
        if self.participants is not None:
            if descriptor.clients != self.participants or descriptor.mechanism_version != CENTRAL_MECHANISM:
                raise PermissionError("central release does not match the mechanism or participant set")
        elif descriptor.mechanism_version == CENTRAL_MECHANISM:
            raise PermissionError("central releases require a coordinator ledger")
        elif self.client_id not in descriptor.clients:
            raise PermissionError("client is not in the declared participant set")
        if descriptor.source_id in self.charges or (descriptor.stage, descriptor.slot) in self.slots:
            raise PermissionError("a spent release cannot be retried")
        if descriptor.stage not in self.stage_limits:
            raise PermissionError("unplanned release stage")
        family, cap, mu = self.stage_limits[descriptor.stage]
        if descriptor.family != family or descriptor.slot >= cap or descriptor.mu != mu:
            raise PermissionError("release exceeds its predeclared stage envelope")
        if self.family_used[family] >= self.family_limits[family]:
            raise PermissionError("release exceeds its predeclared family envelope")
        expenditure = self.mu_squared + mu * mu
        if expenditure > self.mu_cap ** 2 + 1e-12 * self.mu_cap ** 2:
            raise PermissionError("privacy envelope exhausted")
        self.slots.add((descriptor.stage, descriptor.slot))
        self.family_used[family] += 1
        self.charges[descriptor.source_id] = {
            "stage": descriptor.stage, "family": family, "slot": descriptor.slot,
            "mu_squared": mu * mu, "sensitivity": descriptor.sensitivity, "sigma": descriptor.sigma,
        }
        if self.participants is not None:
            self.charges[descriptor.source_id]["status"] = "reserved"

    def commit(self, descriptor: Descriptor) -> None:
        if self.participants is None:
            raise PermissionError("only central reservations have a commit state")
        charge = self.charges.get(descriptor.source_id)
        if charge is None or charge["status"] != "reserved":
            raise PermissionError("central source must have one uncommitted reservation")
        charge["status"] = "committed"

    def report(self, delta: float) -> dict:
        mu = math.sqrt(self.mu_squared)
        result = {"client_id": self.client_id, "mu": mu, "mu_cap": self.mu_cap,
                "epsilon": epsilon_from_mu_delta(mu, delta), "delta": delta,
                "family_caps": dict(self.family_limits), "family_used": dict(self.family_used),
                "sources": dict(self.charges)}
        if self.participants is not None:
            result.pop("client_id")
            result.update(owner="trusted_coordinator", participants=self.participants,
                          transport="central_dp", mu_squared=self.mu_squared,
                          accounting="conservative_reservations_including_failed_acquisitions")
        return result