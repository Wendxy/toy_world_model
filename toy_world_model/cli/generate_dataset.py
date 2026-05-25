from __future__ import annotations

import argparse

from toy_world_model.runtime import prepare_runtime_environment


def main() -> None:
    prepare_runtime_environment()
    from toy_world_model.data.generate_dataset import generate_dataset
    from toy_world_model.envs import ToyBlockWorldConfig
    from toy_world_model.training.utils import load_config

    parser = argparse.ArgumentParser(description="Generate the ToyBlockWorld dataset.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    args = parser.parse_args()
    config = load_config(args.config)
    env_config = ToyBlockWorldConfig(**config.get("env", {}))
    generate_dataset(
        output_dir=config["output_dir"],
        num_trajectories=int(config.get("num_trajectories", 1000)),
        split_counts=config.get("split_counts"),
        seed=int(config.get("seed", 7)),
        env_config=env_config,
        source_name=config.get("source_name", "scripted"),
    )


if __name__ == "__main__":
    main()
