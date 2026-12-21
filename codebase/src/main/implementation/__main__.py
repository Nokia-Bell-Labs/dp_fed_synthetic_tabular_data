"""Exactly one JSON configuration; no scientific command-line overrides."""

import argparse
import json

from .config import load_config
from .planning import build_plan
from .runtime import json_value, run_experiment


def main():
    parser = argparse.ArgumentParser(description="One-FK Federated PrivPetal research implementation")
    parser.add_argument("operation", choices=("preflight", "run-experiment"))
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.operation == "preflight":
        result = build_plan(config)
        print(json.dumps(json_value(result), indent=2, allow_nan=False))
        return 0 if result["status"] == "passed" else 1
    result = run_experiment(config)
    print(json.dumps({"status": result["status"], "output_directory": str(config.output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
