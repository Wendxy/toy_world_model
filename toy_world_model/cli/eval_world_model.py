from __future__ import annotations

import argparse

from toy_world_model.runtime import prepare_runtime_environment


def main() -> None:
    prepare_runtime_environment()
    from toy_world_model.evaluation.eval_world_model import evaluate_world_model
    from toy_world_model.training.utils import load_config

    parser = argparse.ArgumentParser(description="Evaluate a trained world model.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    args = parser.parse_args()
    config = load_config(args.config)
    evaluate_world_model(config)


if __name__ == "__main__":
    main()
