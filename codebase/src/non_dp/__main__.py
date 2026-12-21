"""Explicit non-DP entry point; never silently converts a DP configuration."""
import argparse
import json

from main.implementation.config import load_config
from main.implementation.planning import build_plan
from main.implementation.runtime import json_value, run_experiment


def main():
    parser = argparse.ArgumentParser(description="Non-DP federated California baseline")
    parser.add_argument("operation", choices=("preflight", "run-experiment"))
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if config.values["method"] != "federated_non_dp":
        parser.error("requires method=federated_non_dp; DP configurations are not converted")
    result = build_plan(config) if args.operation == "preflight" else run_experiment(config)
    print(json.dumps(json_value(result), indent=2, allow_nan=False))
    return 0 if result["status"] in ("passed", "completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
