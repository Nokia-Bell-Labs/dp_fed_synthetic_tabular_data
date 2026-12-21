"""Pinned native PrivPetal runner; no scientific source patches or CPU fallback."""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import pandas as pd

from .config import UPSTREAM_COMMIT
from .data import load_manifest, load_schema


VISIBILITY_LINE = b'os.environ["CUDA_VISIBLE_DEVICES"] = \'0,1\''
ITERABLE_IMPORT = b"from collections import Iterable"


def committed_tree(checkout):
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError("external checkout HEAD does not match the pinned revision")
    return subprocess.check_output(["git", "-C", str(checkout), "archive", "--format=tar", UPSTREAM_COMMIT])


def export_tree(archive, destination):
    """Export committed files only, retaining the checkout and its edits untouched."""
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        for member in stream.getmembers():
            path = destination / member.name
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise ValueError("unsafe committed-tree path")
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                data = stream.extractfile(member).read()
                path.write_bytes(data)
                hashes[member.name] = hashlib.sha256(data).hexdigest()
            else:
                raise ValueError("unexpected non-regular committed-tree member")
    entry = destination / "PrivPetal.py"
    before = entry.read_bytes()
    if before.count(VISIBILITY_LINE) != 1:
        raise ValueError("pinned GPU visibility assignment did not match exactly")
    after = before.replace(VISIBILITY_LINE, b"# GPU visibility is supplied by the external launcher.")
    entry.write_bytes(after)
    # User-approved Python 3.10+ compatibility fix, confined to the export.
    # Match a complete line; never rewrite other collections imports or code.
    factor_path = destination / "MRF" / "cp_factor.py"
    factor_before = factor_path.read_bytes()
    lines = factor_before.splitlines(keepends=True)
    matching = [i for i, line in enumerate(lines) if line.rstrip(b"\r\n") == ITERABLE_IMPORT]
    if len(matching) != 1:
        raise ValueError("pinned Iterable import did not match exactly")
    index = matching[0]
    lines[index] = lines[index].replace(ITERABLE_IMPORT, b"from collections.abc import Iterable", 1)
    factor_after = b"".join(lines)
    factor_path.write_bytes(factor_after)
    execution_hashes = dict(hashes)
    execution_hashes["PrivPetal.py"] = hashlib.sha256(after).hexdigest()
    execution_hashes["MRF/cp_factor.py"] = hashlib.sha256(factor_after).hexdigest()
    return {"committed_file_sha256": hashes,
            "execution_file_sha256": execution_hashes,
            "resource_only_diff": "".join(difflib.unified_diff(before.decode().splitlines(True),
                after.decode().splitlines(True), fromfile="pinned/PrivPetal.py", tofile="execution/PrivPetal.py")),
            "compatibility_patches": [{"file": "MRF/cp_factor.py", "reason": "Python 3.10+ Iterable import",
                "before_sha256": hashes["MRF/cp_factor.py"],
                "after_sha256": execution_hashes["MRF/cp_factor.py"],
                "diff": "".join(difflib.unified_diff(factor_before.decode().splitlines(True),
                    factor_after.decode().splitlines(True), fromfile="pinned/MRF/cp_factor.py",
                    tofile="execution/MRF/cp_factor.py"))}],
            "patched_entrypoint_sha256": hashlib.sha256(after).hexdigest()}


def effective_settings(config):
    values = config.values
    upstream, selection, mrf = values["upstream"], values["selection"], values["mrf"]
    blocks = sorted((sorted(b) for b in values["mechanism"]["group_bins"]), key=lambda b: b[0])
    merged = [b for b in blocks if len(b) > 1]
    if merged and (len(merged) != 1 or merged[0] != list(range(min(merged[0]), values["mechanism"]["max_group_size"] + 1))):
        raise ValueError("native upstream supports singleton bins plus one contiguous tail bin")
    return {
        "exp_name": "native", "data_name": "contract", "epsilon": values["privacy"]["epsilon_target"],
        "theta": upstream["theta"], "R_score_budget": upstream["r_score_budget"],
        "group_size_budget": upstream["group_size_budget"], "init_budget": upstream["initialization_budget"],
        "refine_budget": upstream["refinement_budget"], "size_bins": merged[0] if merged else [],
        "max_attr_num": selection["max_marginal_attributes"], "max_dom_limit": selection["max_candidate_domain_cells"],
        "structure_learning_it": selection["structure_learning_iterations"],
        "marginal_query_num": selection["marginal_queries_per_iteration"] * selection["structure_learning_iterations"],
        "norm_query_number": selection["screening_candidates_per_iteration"],
        "existing_structure_learning_it": selection["existing_structure_learning_iterations"],
        "existing_marginal_query_num": selection["existing_marginal_queries_per_iteration"] * selection["existing_structure_learning_iterations"],
        "clique_attr_num": selection["clique_attribute_count"], "single_clique": selection["single_clique"],
        "max_clique_size": mrf["max_factor_cells"], "max_parameter_size": mrf["max_total_clique_cells"],
        "PrivMRF_clique_size": mrf["max_factor_cells"], "PrivMRF_max_parameter_size": mrf["max_total_clique_cells"],
        "estimate_iter_num": mrf["max_iterations"], "existing_estimate_iter_num": mrf["max_iterations"],
        "final_estimate_iter_num": mrf["max_iterations"], "calculate_edge": True, "learn_MRF": True,
        "sensitivity": 1, "group_size_sensitivity": 1,
    }


def native_environment(config):
    env = dict(os.environ)
    allocated = env.get("CUDA_VISIBLE_DEVICES")
    ids = config.values["execution"]["gpu_ids"]
    if allocated is None:
        visible = [str(gpu) for gpu in ids]
    else:
        tokens = allocated.split(",")
        if any(gpu >= len(tokens) for gpu in ids):
            raise ValueError("requested logical GPU lies outside the launcher allocation")
        visible = [tokens[gpu] for gpu in ids]
    env["CUDA_VISIBLE_DEVICES"] = ",".join(visible)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = str(config.values["execution"]["cpu_threads_per_process"])
    return env


def preflight_original(config, *, inspect_devices=True):
    if config.values["upstream"].get("pipeline", "one_fk") == "instacart":
        from .original_instacart import preflight_instacart
        return preflight_instacart(config, inspect_devices=inspect_devices)
    from .planning import _public_row_counts
    schema, clients = load_schema(config.schema_path), load_manifest(config.manifest_path)
    archive = committed_tree(config.upstream_dir)
    settings, env = effective_settings(config), native_environment(config)
    bounds, source = _public_row_counts(config, clients)
    failures = []
    warnings = []
    bypass_memory = config.values["resources"].get("bypass_native_memory_preflight", False)
    # Native code materializes ordered permutations. Do not borrow the new
    # chunked engine's resource estimate for this different implementation.
    import math
    mechanism = config.values["mechanism"]
    width = len(schema.parent.attributes) + 1 + len(schema.child.attributes) * mechanism["permutation_order"]
    roots = sum(v["parent_rows"] for v in bounds.values())
    permutation_bytes = roots * math.perm(mechanism["max_group_size"],
                                         min(mechanism["permutation_order"], mechanism["max_group_size"])) * width * 8
    fit_bytes = 12 * 8 * config.values["mrf"]["max_total_clique_cells"]
    estimated_host = int(1.25 * (3 * permutation_bytes + config.values["execution"]["mrf_processes"] * fit_bytes))
    if estimated_host > config.values["resources"]["max_host_bytes"]:
        message = "native materialized-permutation host envelope exceeds max_host_bytes"
        if bypass_memory:
            warnings.append(message + "; proceeding because bypass_native_memory_preflight=true")
        else:
            failures.append(message)
    if inspect_devices:
        probe = "import cupy as cp; print(cp.cuda.runtime.getDeviceCount())"
        count = int(subprocess.check_output([sys.executable, "-c", probe], env=env, text=True).strip())
        if count != len(config.values["execution"]["gpu_ids"]):
            failures.append("native CUDA visibility does not match the requested allocation")
    return {"method": "original_privpetal", "status": "failed" if failures else "passed", "failures": failures,
            "warnings": warnings, "native_memory_preflight_bypassed": bypass_memory,
            "config_hash": config.config_hash, "schema_hash": schema.schema_hash, "required_commit": UPSTREAM_COMMIT,
            "archive_sha256": hashlib.sha256(archive).hexdigest(), "effective_upstream_settings": settings,
            "row_bound_source": source, "estimated_host_bytes": estimated_host,
            "private_measurements_acquired": 0, "baseline_runtime": "NATIVE_UPSTREAM_CUDA"}


# This is an external driver, not a replacement scientific implementation.
# All privacy conversion, preprocessing, fitting and synthesis call native APIs.
NATIVE_DRIVER = r'''
import json
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
import MRF
import PrivPetal
import utils

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    invocation = json.loads(Path("invocation.json").read_text())
    data = PrivPetal.Data.load_data("data/contract")
    m = invocation["mechanism"]
    settings = invocation["settings"]
    settings["budget"] = MRF.tools.get_privacy_budget(invocation["epsilon"], delta=invocation["delta"])
    h_attrs = [a for a in data.h_domain.attr_list if data.h_domain.dict[a]["size"] > m["factorization_threshold"]]
    i_attrs = [a for a in data.i_domain.attr_list if data.i_domain.dict[a]["size"] > m["factorization_threshold"]]
    fact, h_map, i_map = data.factorize(h_attrs, m["factor_size"], i_attrs, m["factor_size"])
    fact.get_group_data([-1], m["max_group_size"])
    fact.prepare_data(m["max_group_size"], m["max_group_size"], m["permutation_order"])
    model = PrivPetal.PrivPetal()
    h, i = model.run(fact, settings, process_num=invocation["process_num"])
    h_values = utils.tools.factorize_back(h[:, 1:], h_map, m["factor_size"], data.h_domain)
    i_values = utils.tools.factorize_back(i[:, 1:-1], i_map, m["factor_size"], data.i_domain)
    pd.DataFrame(np.concatenate([h[:, [0]], h_values], axis=1), columns=data.h_df.columns).to_csv("native_parent.csv", index=False)
    pd.DataFrame(np.concatenate([i[:, [0]], i_values, i[:, [-1]]], axis=1), columns=data.i_df.columns).to_csv("native_child.csv", index=False)
    Path("effective.json").write_text(json.dumps(model.config, indent=2))
'''


def canonical_pooled_table(clients, role, table):
    """Make native input order independent of client and within-client row order."""
    frame = pd.concat([pd.read_csv(getattr(client, role)) for client in clients], ignore_index=True)
    keys = frame[table.primary_key]
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError(f"pooled {role} primary keys must be unique and nonmissing")
    columns = [table.primary_key, *dict(table.attributes)]
    if role == "child":
        columns.append(table.foreign_key)
    return frame.sort_values(table.primary_key, kind="stable").reset_index(drop=True)[columns]


def run_original(config):
    if config.values["upstream"].get("pipeline", "one_fk") == "instacart":
        from .original_instacart import run_instacart
        return run_instacart(config)
    from .runtime import write_json
    from .evaluation import Relations, integrity_report
    started = time.perf_counter()
    plan = preflight_original(config)
    if plan["status"] != "passed":
        raise ValueError("native preflight failed: " + "; ".join(plan["failures"]))
    output = config.output_dir
    if output.exists() and not config.values["output"]["overwrite"]:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "resolved_config.json", config.resolved())
    write_json(output / "preflight_report.json", plan)
    schema, clients = load_schema(config.schema_path), load_manifest(config.manifest_path)
    env = native_environment(config)
    with tempfile.TemporaryDirectory(prefix="synrel-native-") as temporary:
        execution = Path(temporary)
        provenance = export_tree(committed_tree(config.upstream_dir), execution)
        data_dir = execution / "data" / "contract"
        data_dir.mkdir(parents=True, exist_ok=True)
        for role, table, name in (("parent", schema.parent, "household"), ("child", schema.child, "individual")):
            frame = canonical_pooled_table(clients, role, table)
            frame.to_csv(data_dir / (name + ".csv"), index=False)
            write_json(data_dir / (name + "_domain.json"), {a: {"size": d, "type": "discrete"} for a, d in table.attributes})
        for name in ("temp", "log"):
            (execution / name).mkdir(exist_ok=True)
        invocation = {"settings": effective_settings(config), "mechanism": config.values["mechanism"],
                      "epsilon": config.values["privacy"]["epsilon_target"], "delta": config.values["privacy"]["delta_target"],
                      "process_num": config.values["execution"]["mrf_processes"]}
        write_json(execution / "invocation.json", invocation)
        (execution / "native_driver.py").write_text(NATIVE_DRIVER)
        # Native output includes exact preprocessing statistics. Only declared
        # public benchmarks may retain it outside the trusted temporary tree.
        with (execution / "native.log").open("w") as log:
            result = subprocess.run([sys.executable, "-u", "native_driver.py"], cwd=execution, env=env, stdout=log, stderr=log)
        native_log = None
        native_model_logs = None
        if config.values["input"]["public_benchmark"]:
            native_log = str(output / "native.log")
            shutil.copyfile(execution / "native.log", native_log)
            # A distinct folder prevents mixing logs from overwritten runs.
            native_model_logs = tempfile.mkdtemp(prefix="native_model_logs-", dir=output)
            for model_log in sorted((execution / "log").glob("native_*.txt")):
                shutil.copyfile(model_log, Path(native_model_logs) / model_log.name)
        if result.returncode:
            write_json(output / "failure_report.json", {"status": "aborted", "returncode": result.returncode, **provenance,
                       "native_log": native_log, "native_model_logs": native_model_logs,
                       "privacy_note": "native execution may have spent budget; no automatic retry"})
            detail = (f"see {native_log}" if native_log else
                      "raw upstream logs are not exported for private input")
            raise RuntimeError(f"native upstream execution failed (exit code {result.returncode}); {detail}")
        relations = Relations(pd.read_csv(execution / "native_parent.csv"), pd.read_csv(execution / "native_child.csv"))
        integrity = integrity_report(relations, schema, config.values["mechanism"]["max_group_size"])
        relations.parent.to_csv(output / "synthetic_parent.csv", index=False,
                                columns=list(schema.parent.file_column_order))
        relations.child.to_csv(output / "synthetic_child.csv", index=False,
                               columns=list(schema.child.file_column_order))
        report = {"method": "original_privpetal", "status": "completed", "official_original_baseline": True,
                  "baseline_runtime": "NATIVE_UPSTREAM_CUDA", "config_hash": config.config_hash,
                  "pooled_input_order": "ascending primary key per table (canonical-v1)",
                  "schema_hash": schema.schema_hash, "required_commit": UPSTREAM_COMMIT, **provenance,
                  "native_log": native_log, "native_model_logs": native_model_logs,
                  "effective_upstream_settings": json.loads((execution / "effective.json").read_text()),
                  "scheduler_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "wrapper_visible_devices": env["CUDA_VISIBLE_DEVICES"], "process_num": invocation["process_num"],
                  "cpu_threads_per_process": config.values["execution"]["cpu_threads_per_process"],
                  "elapsed_seconds": time.perf_counter() - started,
                  "matching_boundary": ["native central accountant and budget split", "native R/h scores and query scheduling",
                    "native preprocessing, including group clipping and zero-child behavior",
                    "native factorization has no new hard-support masks", "native optimizer stopping and weight clipping"],
                  "validation_status": "not_acceptance_validated"}
        write_json(output / "integrity_report.json", integrity)
        write_json(output / "run_report.json", report)
        return report
