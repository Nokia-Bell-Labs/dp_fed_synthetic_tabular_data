"""Trusted public benchmark preparation, separate from private workers."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import fields, integer, load_json, number, resolve_path
from .data import SCHEMA_VERSION, load_schema
from .partitioning import biased_partitions


def prepare(path):
    path = Path(path).resolve()
    settings = load_json(path)
    if settings.get("pipeline") == "instacart":
        from .prepare_instacart import prepare_instacart
        return prepare_instacart(path, settings)
    fields(settings, ("public_benchmark", "input_directory", "output_directory", "parent_rows", "clients",
                      "seed", "child_chunk_rows"), "preparation",
           optional=("client_percentages", "source_schema", "holdout_fraction", "partition_bias"))
    if settings["public_benchmark"] is not True:
        raise ValueError("this pooling/preparation entry point is for trusted public benchmarks only")
    for key in ("clients", "child_chunk_rows"):
        integer(settings[key], key)
    integer(settings["seed"], "seed", 0)
    if settings["parent_rows"] is not None:
        integer(settings["parent_rows"], "parent_rows")
    holdout_fraction = number(settings.get("holdout_fraction", 0), "holdout_fraction", strict=False)
    if holdout_fraction >= 1:
        raise ValueError("holdout_fraction must be in [0, 1)")
    ratios = None
    if "client_percentages" in settings:
        percentages = settings["client_percentages"]
        if not isinstance(percentages, list) or len(percentages) != settings["clients"]:
            raise ValueError("client_percentages must contain one positive percentage per client")
        percentages = [number(value, f"client_percentages[{i}]")
                       for i, value in enumerate(percentages)]
        if any(value > 100 for value in percentages):
            raise ValueError("client_percentages entries must be <= 100")
        total = math.fsum(percentages)
        if not math.isclose(total, 100.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("client_percentages must sum to 100")
        ratios = np.array(percentages, dtype=float) / total
    source = resolve_path(path.parent, settings["input_directory"])
    output = resolve_path(path.parent, settings["output_directory"])
    if output.exists():
        raise FileExistsError("preparation never overwrites an existing dataset")
    if "source_schema" in settings:
        schema_path = resolve_path(source, settings["source_schema"])
        load_schema(schema_path)
        schema = load_json(schema_path)
        for role in ("parent", "child"):
            table = schema[role]
            with (source / (table["table"] + ".csv")).open(newline="") as stream:
                columns = next(csv.reader(stream))
            expected = {table["primary_key"], *table["attributes"]}
            if role == "child":
                expected.add(table["foreign_key"])
            if len(columns) != len(expected) or set(columns) != expected:
                raise ValueError("source CSV columns must match the declared schema")
            table["file_column_order"] = columns
    else:
        schema = {"schema_version": SCHEMA_VERSION}
        for role, name in (("parent", "household"), ("child", "individual")):
            with (source / (name + ".csv")).open(newline="") as stream:
                columns = next(csv.reader(stream))
            domains = load_json(source / (name + "_domain.json"))
            keys = {"HOUSEHOLD", "INDIVIDUAL"}
            attrs = [column for column in columns if column not in keys]
            if set(attrs) != set(domains):
                raise ValueError("public domain declarations must match every modeled CSV column")
            schema[role] = {"table": name, "primary_key": "HOUSEHOLD" if role == "parent" else "INDIVIDUAL",
                            "attributes": {a: {"domain_size": integer(domains[a]["size"], a)} for a in attrs},
                            "file_column_order": columns}
            if role == "child":
                schema[role]["foreign_key"] = "HOUSEHOLD"
    parent_pk = schema["parent"]["primary_key"]
    child_pk = schema["child"]["primary_key"]
    child_fk = schema["child"]["foreign_key"]
    parent_path = source / (schema["parent"]["table"] + ".csv")
    child_path = source / (schema["child"]["table"] + ".csv")
    parent = pd.read_csv(parent_path)
    if parent[parent_pk].isna().any() or parent[parent_pk].duplicated().any():
        raise ValueError("source root primary keys must be unique and nonmissing")
    count = len(parent) if settings["parent_rows"] is None else settings["parent_rows"]
    if count > len(parent):
        raise ValueError("requested root sample exceeds the source population")
    rng = np.random.default_rng(settings["seed"])
    selected = rng.permutation(len(parent))[:count]
    holdout_count = math.floor(count * holdout_fraction)
    if holdout_fraction > 0 and not 0 < holdout_count < count:
        raise ValueError("holdout_fraction must reserve at least one parent and leave training parents")
    training_count = count - holdout_count
    held_out = selected[training_count:]
    selected = selected[:training_count]
    if ratios is None:
        partitions = np.array_split(selected, settings["clients"])
    else:
        quotas = training_count * ratios
        sizes = np.floor(quotas).astype(np.int64)
        remainder = training_count - int(sizes.sum())
        order = np.argsort(-(quotas - sizes), kind="stable")
        sizes[order[:remainder]] += 1
        partitions = np.split(selected, np.cumsum(sizes)[:-1])
    partition_report = {"mode": "balanced_random" if ratios is None else "unequal_random"}
    if "partition_bias" in settings:
        partitions, partition_report = biased_partitions(
            parent, selected, settings["clients"], ratios, schema,
            settings["partition_bias"], settings["seed"])
    owners = np.full(len(parent), -1, dtype=np.int64)
    owners[held_out] = settings["clients"]
    for index, positions in enumerate(partitions):
        owners[positions] = index
    source_keys = pd.Index(parent[parent_pk])
    output.mkdir(parents=True)
    holdout = None
    if holdout_count:
        holdout = {"parent": "holdout_parent.csv", "child": "holdout_child.csv",
                   "parent_rows": holdout_count, "child_rows": 0}
        parent.loc[owners == settings["clients"]].to_csv(output / holdout["parent"], index=False)
        pd.DataFrame(columns=schema["child"]["file_column_order"]).to_csv(
            output / holdout["child"], index=False)
    manifest, summaries = [], []
    for index in range(settings["clients"]):
        client_id = f"client-{index + 1:02d}"
        parent_name, child_name = f"{client_id}_parent.csv", f"{client_id}_child.csv"
        subset = parent.loc[owners == index]
        subset.to_csv(output / parent_name, index=False)
        pd.DataFrame(columns=schema["child"]["file_column_order"]).to_csv(output / child_name, index=False)
        manifest.append({"client_id": client_id, "parent": parent_name, "child": child_name})
        summaries.append({"client_id": client_id, "parent_rows": len(subset), "child_rows": 0})
    seen_child_keys = set()
    for chunk in pd.read_csv(child_path, chunksize=settings["child_chunk_rows"]):
        if chunk[child_pk].isna().any() or chunk[child_pk].duplicated().any():
            raise ValueError("source child primary keys must be unique and nonmissing")
        chunk_keys = set(chunk[child_pk])
        if seen_child_keys.intersection(chunk_keys):
            raise ValueError("child primary keys overlap across source chunks")
        seen_child_keys.update(chunk_keys)
        root_positions = source_keys.get_indexer(chunk[child_fk])
        if np.any(root_positions < 0):
            raise ValueError("source contains orphan child rows")
        chunk_owners = owners[root_positions]
        if holdout is not None:
            subset = chunk.loc[chunk_owners == settings["clients"]]
            subset.to_csv(output / holdout["child"], mode="a", header=False, index=False)
            holdout["child_rows"] += len(subset)
        for index, client in enumerate(manifest):
            subset = chunk.loc[chunk_owners == index]
            subset.to_csv(output / client["child"], mode="a", header=False, index=False)
            summaries[index]["child_rows"] += len(subset)
    artifacts = {"schema.json": schema, "clients.json": {"manifest_version": 1, "clients": manifest},
                 "preparation_report.json": {"public_benchmark": True, "settings": settings,
                    "clients": summaries, "root_aligned": True, "zero_child_roots_retained": True,
                    "clipping": "none; deterministic per-root clipping happens in measurement/evaluation",
                    "source_directory": str(source)}}
    artifacts["preparation_report.json"]["split"] = {
        "seed": settings["seed"], "holdout_fraction": holdout_fraction,
        "selected_parent_rows": count, "training_parent_rows": training_count,
        "partition": partition_report,
        "holdout": holdout, "rounding": "floor(selected_parent_rows * holdout_fraction)",
    }
    for name, value in artifacts.items():
        (output / name).write_text(json.dumps(value, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(prepare(args.config))