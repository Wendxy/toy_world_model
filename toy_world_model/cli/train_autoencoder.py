from __future__ import annotations

import argparse

from toy_world_model.runtime import prepare_runtime_environment


def main() -> None:
    prepare_runtime_environment()
    from toy_world_model.training.train_autoencoder import train_autoencoder
    from toy_world_model.training.utils import load_config

    parser = argparse.ArgumentParser(description="Train the autoencoder or VAE stage.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    args = parser.parse_args()
    config = load_config(args.config)
    train_autoencoder(config)


if __name__ == "__main__":
    main()
