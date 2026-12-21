"""Strict config-v2 loading. Parsing never opens private table files."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path


UPSTREAM_COMMIT = "1793df8532a8a71393cf66508ed58ed70e8e61e3"
FAMILIES = ("group_size", "dependency", "initial_full", "model_screen", "refinement_full")


def load_json(path: str | Path) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=pairs, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("JSON root must be an object")
    return value


def fields(value: dict, required, where: str, optional=()) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{where}: missing fields {sorted(missing)}, unknown fields {sorted(unknown)}")


def integer(value, where: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{where} must be an integer >= {minimum}")
    return value


def number(value, where: str, minimum: float = 0.0, strict: bool = True) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{where} must be finite")
    if value < minimum or (strict and value == minimum):
        raise ValueError(f"{where} must be {'>' if strict else '>='} {minimum}")
    return float(value)


def text_value(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a nonempty string")
    return value


def boolean(value, where: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{where} must be boolean")
    return value


def canonical_id(kind: str, payload) -> str:
    encoded = json.dumps([kind, payload], sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_path(base: Path, value: str) -> Path:
    path = Path(text_value(value, "path")).expanduser()
    return (base / path).resolve()


@dataclass(frozen=True)
class ExperimentConfig:
    path: Path
    values: dict
    data_dir: Path
    schema_path: Path
    manifest_path: Path
    output_dir: Path
    upstream_dir: Path | None

    def resolved(self) -> dict:
        result = json.loads(json.dumps(self.values))
        result["input"].update(data_dir=str(self.data_dir), schema=str(self.schema_path),
                               clients=str(self.manifest_path))
        result["output"]["directory"] = str(self.output_dir)
        if self.upstream_dir is not None:
            result["upstream"]["privpetal_dir"] = str(self.upstream_dir)
        return result

    @property
    def config_hash(self) -> str:
        return canonical_id("resolved-config-v2", self.resolved())


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path).resolve()
    raw = load_json(path)
    required = ("config_version", "experiment_name", "method", "input", "output", "privacy",
                "mechanism", "selection", "projection", "mrf", "execution", "resources", "randomness")
    fields(raw, required, "config", optional=("upstream",))
    if type(raw["config_version"]) is not int or raw["config_version"] != 2:
        raise ValueError("config_version must be 2")
    text_value(raw["experiment_name"], "experiment_name")
    method = raw["method"]
    if method not in ("federated", "pooled", "original_privpetal", "federated_central_dp", "federated_non_dp"):
        raise ValueError("unsupported method")
    if (method == "original_privpetal") != ("upstream" in raw):
        raise ValueError("upstream block is required exclusively for original_privpetal")

    inp, out = raw["input"], raw["output"]
    fields(inp, ("data_dir", "schema", "clients", "public_benchmark"), "input")
    fields(out, ("directory", "overwrite"), "output")
    boolean(inp["public_benchmark"], "input.public_benchmark")
    boolean(out["overwrite"], "output.overwrite")
    data_dir = resolve_path(path.parent, inp["data_dir"])
    # schema/clients name files inside data_dir in the methodology's JSON example.
    schema_path = resolve_path(data_dir, inp["schema"])
    manifest_path = resolve_path(data_dir, inp["clients"])
    output_dir = resolve_path(path.parent, out["directory"])

    privacy = raw["privacy"]
    fields(privacy, ("epsilon_target", "delta_target", "transport", "family_budget_weights"), "privacy", optional=("initialization_mode",))
    if method == "federated_non_dp":
        if privacy["epsilon_target"] is not None or privacy["delta_target"] is not None:
            raise ValueError("non-DP epsilon_target and delta_target must be null")
    else:
        number(privacy["epsilon_target"], "epsilon_target")
        delta = number(privacy["delta_target"], "delta_target")
        if delta >= 1:
            raise ValueError("delta_target must be below one")
    expected_transport = "central_dp" if method == "federated_central_dp" else "local_dp"
    if method == "federated_non_dp":
        expected_transport = "visible_exact_non_dp"
    if privacy["transport"] != expected_transport:
        raise ValueError(f"privacy.transport must be {expected_transport} for {method}")
    weights = privacy["family_budget_weights"]
    split_screening = "bootstrap_screen" in weights or "refinement_screen" in weights
    if split_screening and method == "original_privpetal":
        raise ValueError("split screening budgets are not used by native original_privpetal")
    families = tuple(f for f in FAMILIES if f != "model_screen") + ("bootstrap_screen", "refinement_screen") if split_screening else FAMILIES
    initialization_mode = privacy.get("initialization_mode", "uniform")
    if initialization_mode not in ("uniform", "upstream"):
        raise ValueError("initialization_mode must be uniform or upstream")
    if initialization_mode == "upstream":
        if method == "original_privpetal":
            raise ValueError("initialization_mode is only for the shared pipelines")
        families = ("group_size", "dependency", "initialization", "refinement_screen", "refinement_full")
    fields(weights, families, "family_budget_weights")
    for key, value in weights.items():
        number(value, key)
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12, rel_tol=0):
        raise ValueError("family_budget_weights must sum to one")

    mechanism = raw["mechanism"]
    fields(mechanism, ("max_group_size", "group_bins", "permutation_order", "factorization_threshold",
                       "factor_size"), "mechanism", optional=("hard_domain_support",))
    for key in ("max_group_size", "permutation_order", "factorization_threshold", "factor_size"):
        integer(mechanism[key], key)
    if mechanism["permutation_order"] not in (1, 2, 3):
        raise ValueError("permutation_order must be one, two, or three")
    if "hard_domain_support" in mechanism:
        boolean(mechanism["hard_domain_support"], "hard_domain_support")
        if method == "original_privpetal" and not mechanism["hard_domain_support"]:
            raise ValueError("hard_domain_support=false is supported only for the independent methods")
    bins = mechanism["group_bins"]
    if not isinstance(bins, list) or not bins:
        raise ValueError("group_bins must be a nonempty list")
    sizes = []
    for block in bins:
        if not isinstance(block, list) or not block:
            raise ValueError("each group bin must be a nonempty list")
        for size in block:
            integer(size, "group size", 0)
        sizes.extend(block)
    if sorted(sizes) != list(range(mechanism["max_group_size"] + 1)):
        raise ValueError("group_bins must partition zero through max_group_size without overlap")

    selection = raw["selection"]
    count_keys = ("max_marginal_attributes", "max_candidate_domain_cells", "structure_learning_iterations",
                  "marginal_queries_per_iteration", "screening_candidates_per_iteration",
                  "existing_structure_learning_iterations", "existing_marginal_queries_per_iteration",
                  "clique_attribute_count")
    fields(selection, (*count_keys, "single_clique", "lambda_usefulness", "noisy_count_stability_minimum"),
           "selection", optional=("refinement_limits",))
    if "refinement_limits" in selection:
        limits = selection["refinement_limits"]
        fields(limits, ("full_releases", "screen_releases"), "refinement_limits")
        for key in limits:
            integer(limits[key], key, 0)
        if method == "original_privpetal":
            raise ValueError("refinement_limits are only supported by shared pipelines")
        if "refinement_screen" not in weights:
            raise ValueError("refinement_limits require separate refinement_screen budget")
    for key in count_keys:
        integer(selection[key], key)
    boolean(selection["single_clique"], "single_clique")
    number(selection["lambda_usefulness"], "lambda_usefulness")
    number(selection["noisy_count_stability_minimum"], "noisy_count_stability_minimum")
    projection = raw["projection"]
    fields(projection, ("r_component_dimension", "h_dimension", "public_seed"), "projection")
    integer(projection["r_component_dimension"], "r_component_dimension")
    integer(projection["h_dimension"], "h_dimension")
    integer(projection["public_seed"], "public_seed", 0)
    mrf = raw["mrf"]
    fields(mrf, ("max_iterations", "tolerance", "max_factor_cells", "max_total_clique_cells"), "mrf",
           optional=("stopping_rule", "intermediate_max_iterations"))
    if "intermediate_max_iterations" in mrf:
        integer(mrf["intermediate_max_iterations"], "intermediate_max_iterations")
        if method == "original_privpetal":
            raise ValueError("original_privpetal does not support intermediate_max_iterations")
    stopping_rule = mrf.get("stopping_rule", "loss_stagnation")
    if stopping_rule not in ("loss_stagnation", "residual"):
        raise ValueError("mrf.stopping_rule must be loss_stagnation or residual")
    if method == "original_privpetal" and stopping_rule != "loss_stagnation":
        raise ValueError("original_privpetal retains native loss-stagnation stopping")
    for key in ("max_iterations", "max_factor_cells", "max_total_clique_cells"):
        integer(mrf[key], key)
    number(mrf["tolerance"], "tolerance")

    execution = raw["execution"]
    exec_keys = ("device", "mrf_processes", "gpu_ids", "cpu_threads_per_process")
    local_keys = ("client_processes", "npm_chunk_tuples")
    fields(execution, exec_keys if method == "original_privpetal" else (*exec_keys, *local_keys),
           "execution", optional=local_keys if method == "original_privpetal" else ())
    for key in ("mrf_processes", "cpu_threads_per_process", *local_keys):
        if key in execution:
            integer(execution[key], key)
    gpu_ids = execution["gpu_ids"]
    if not isinstance(gpu_ids, list):
        raise ValueError("gpu_ids must be a list")
    for gpu_id in gpu_ids:
        integer(gpu_id, "GPU ID", 0)
    if len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("gpu_ids must be unique")
    device = execution["device"]
    if device not in ("cpu", "cuda") or (device == "cpu" and gpu_ids) or (device == "cuda" and not gpu_ids):
        raise ValueError("CPU requires gpu_ids=[]; CUDA requires at least one logical GPU ID")
    if method == "original_privpetal" and device != "cuda":
        raise ValueError("original_privpetal requires native CUDA")
    resources = raw["resources"]
    fields(resources, ("max_host_bytes", "max_server_measurement_bytes", "max_bytes_per_gpu"),
           "resources", optional=("client_row_bounds", "bypass_native_memory_preflight"))
    if "bypass_native_memory_preflight" in resources:
        boolean(resources["bypass_native_memory_preflight"], "resources.bypass_native_memory_preflight")
        if method != "original_privpetal":
            raise ValueError("bypass_native_memory_preflight is only supported for original_privpetal")
    for key in ("max_host_bytes", "max_server_measurement_bytes", "max_bytes_per_gpu"):
        integer(resources[key], key)
    if "client_row_bounds" in resources:
        bounds = resources["client_row_bounds"]
        if not isinstance(bounds, dict):
            raise ValueError("client_row_bounds must be an object keyed by client ID")
        for client_id, bound in bounds.items():
            text_value(client_id, "bound client ID")
            fields(bound, ("parent_rows", "child_rows"), "client row bound")
            integer(bound["parent_rows"], "parent_rows", 0)
            integer(bound["child_rows"], "child_rows", 0)
    elif not inp["public_benchmark"]:
        raise ValueError("private-mode resource preflight requires resources.client_row_bounds")
    fields(raw["randomness"], ("experiment_seed",), "randomness")
    integer(raw["randomness"]["experiment_seed"], "experiment_seed", 0)

    upstream_dir = None
    if method == "original_privpetal":
        upstream = raw["upstream"]
        budget_keys = ("r_score_budget", "group_size_budget", "initialization_budget", "refinement_budget")
        fields(upstream, ("privpetal_dir", "required_commit", "theta", *budget_keys), "upstream",
               optional=("pipeline", "instacart"))
        pipeline = upstream.get("pipeline", "one_fk")
        if pipeline not in ("one_fk", "instacart"):
            raise ValueError("upstream.pipeline must be one_fk or instacart")
        if (pipeline == "instacart") != ("instacart" in upstream):
            raise ValueError("upstream.instacart is required exclusively for pipeline=instacart")
        if pipeline == "instacart":
            if not inp["public_benchmark"]:
                raise ValueError("the Instacart baseline adapter currently supports public benchmarks only")
            options = upstream["instacart"]
            fields(options, ("max_orders_per_user", "orders_group_bins", "orders_budget_fraction",
                             "catalog_counts_public"), "upstream.instacart")
            cap = integer(options["max_orders_per_user"], "max_orders_per_user")
            fraction = number(options["orders_budget_fraction"], "orders_budget_fraction")
            if fraction >= 1:
                raise ValueError("orders_budget_fraction must be between zero and one")
            if options["catalog_counts_public"] is not True:
                raise ValueError("native catalog reconstruction requires explicitly public count weights")
            blocks = options["orders_group_bins"]
            if (not isinstance(blocks, list) or not blocks or
                    any(not isinstance(b, list) or not b for b in blocks)):
                raise ValueError("orders_group_bins must be nonempty group-size blocks")
            sizes = [integer(s, "orders group size", 0) for b in blocks for s in b]
            if sorted(sizes) != list(range(cap + 1)):
                raise ValueError("orders_group_bins must partition zero through max_orders_per_user")
        if upstream["required_commit"] != UPSTREAM_COMMIT:
            raise ValueError("required_commit must match the pinned PrivPetal revision")
        upstream_dir = resolve_path(path.parent, upstream["privpetal_dir"])
        number(upstream["theta"], "theta")
        for key in budget_keys:
            number(upstream[key], key)
        if not math.isclose(sum(upstream[key] for key in budget_keys), 1.0, abs_tol=1e-12, rel_tol=0):
            raise ValueError("upstream budgets must sum to one")
    return ExperimentConfig(path, raw, data_dir, schema_path, manifest_path, output_dir, upstream_dir)