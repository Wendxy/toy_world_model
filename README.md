# ToyBlockWorld MVP

ToyBlockWorld is a top-down block-pushing environment and latent world-model pipeline for testing whether a learned latent state can replace an explicit simulator state in a simple interactive physics world.

## What is implemented

- A seeded top-down `64x64` block-pushing simulator with a circular agent, `2-4` rotating rectangular blocks, fixed walls, friction, hidden-state logging, and RGB rendering.
- Dataset generation that writes `frames/*.png`, `actions.json`, `states.json`, and `metadata.json` for each trajectory.
- Recursive data loading so training can consume both `scripted` bulk data and `human` recorded data from the same dataset root.
- `FrameDataset` for AE/VAE training and `SequenceDataset` for dynamics, rollout, evaluation, and probing.
- MVP world model: deterministic CNN autoencoder, residual MLP latent dynamics, single-frame input.
- Research V1 model: 3-frame VAE encoder, residual GRU latent dynamics, rollout training.
- Baselines: copy-frame, no-action latent dynamics, and a pixel-space predictor.
- Training/evaluation CLIs, qualitative artifact generation, probe training for position, angle, and collision targets, and a playable pygame recorder.

## Project layout

```text
configs/
toy_world_model/
tests/
docs/
```

## Install

```bash
python3 -m pip install -e .
```

If you prefer a non-editable install:

```bash
python3 -m pip install .
```

The current project expects a `torch` build that is compatible with `numpy<2`, so the package metadata pins that range explicitly.

## Generate the dataset

```bash
generate_dataset --config configs/generate_dataset.yaml
```

This writes scripted policy trajectories under:

```text
data/block_push_v1/
  train/scripted/
  val/scripted/
  test/scripted/
```

## Record human gameplay

```bash
play_toyblockworld --config configs/play_human.yaml
```

Controls:

- `WASD` or arrow keys: move one discrete step by default
- `Space`: advance one no-op step
- `R`: toggle recording
- `N`: reset episode
- `C`: toggle rollout vs counterfactual model preview when `predict_checkpoint` is set
- `P`: toggle the prediction panel on/off when `predict_checkpoint` is set
- `Q` or `Esc`: quit

Human recordings are written under:

```text
data/block_push_v1/train/human/
```

Each saved human trajectory also includes a `preview.gif` animation for quick inspection before training.

If you set `predict_checkpoint` in `configs/play_human.yaml`, the viewer loads the trained checkpoint and shows a live prediction panel beside the real world. `prediction_mode: rollout` shows repeated-action futures, and `prediction_mode: counterfactual` shows one-step predictions for all five actions. The default `step_mode: discrete` advances the simulator only when you press a movement key or `Space`, which makes the preview much easier to inspect.

The trainers load trajectories recursively, so if both `scripted` and `human` directories exist under the same split, both are used automatically.

## Train the MVP pipeline

```bash
train_autoencoder --config configs/train_autoencoder_mvp.yaml
train_world_model --config configs/train_world_model_mvp.yaml
train_probe --config configs/train_probe.yaml
eval_world_model --config configs/eval_world_model.yaml
```

Recommended workflow:

1. Generate scripted policy data for volume.
2. Record human episodes for intentional pushes, recoveries, and edge cases.
3. Train on the shared dataset root so both sources are included automatically.

The default autoencoder configs are intentionally heavier now: more epochs, smaller batches, and more aggressive foreground weighting. Expect them to run longer than the earlier MVP defaults.
The current MVP autoencoder also uses a stronger latent bottleneck (`128`) and a deeper encoder/upsample decoder than the original minimal prototype.

## Autoencoder Debug

For a quick “can the AE even memorize a tiny subset?” check, run:

```bash
train_autoencoder --config configs/train_autoencoder_mvp_overfit.yaml
```

That mode:

- trains on a fixed tiny subset of `8` frames
- reuses the same subset for validation
- runs for `300` epochs by default
- saves reconstruction previews every epoch under `outputs/autoencoder_mvp_overfit/artifacts/`

If those previews do not become sharp, the problem is still in the AE stage and you should not retrain the world model yet.

## Research V1

```bash
train_autoencoder --config configs/train_autoencoder_research.yaml
train_world_model --config configs/train_world_model_research.yaml
```

## Notes

- Hidden simulator state is saved for evaluation only and is not used in the main world-model training path.
- The rollout evaluator saves one-step prediction grids, rollout grids, and GIF artifacts for side-by-side rollouts, prediction-only rollouts, and counterfactual action sweeps under the configured output directory.
- Manual QA is still expected for trajectory quality and action sensitivity.
