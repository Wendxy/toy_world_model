from __future__ import annotations

from pathlib import Path
from typing import Any

from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from torch.utils.data import DataLoader

from toy_world_model.data.dataset import SequenceDataset
from toy_world_model.evaluation.visualization import save_image_grid
from toy_world_model.models import PixelDynamicsPredictor, build_world_model
from toy_world_model.models.world_model import ModelSpec, resolve_model_spec
from toy_world_model.progress import tqdm
from toy_world_model.training.losses import image_reconstruction_loss, kl_divergence, mse_loss
from toy_world_model.training.utils import (
    freeze_module,
    initialize_world_model_from_autoencoder,
    save_metrics,
    save_model_checkpoint,
    select_device,
    to_model_spec_dict,
    training_run_dir,
    unfreeze_module,
)
from toy_world_model.utils import set_global_seed, tensor_to_image


def train_world_model(config: dict[str, Any]) -> dict[str, Any]:
    set_global_seed(int(config.get("seed", 7)))
    device = select_device(config.get("device"))
    run_dir = training_run_dir(config["output_dir"], config["run_name"])
    model_name = config.get("model_name", "mvp")
    batch_size = int(config.get("batch_size", 64))
    show_progress = bool(config.get("progress", True))

    if model_name == "pixel":
        model = PixelDynamicsPredictor(frame_stack=int(config.get("frame_stack", 1))).to(device)
        model_config = {
            "name": "pixel",
            "frame_stack": int(config.get("frame_stack", 1)),
            "action_dim": 5,
            "hidden_dim": 128,
        }
        metrics = _train_pixel_predictor(model, config, device, run_dir, batch_size, model_config, show_progress)
        return metrics

    spec = resolve_model_spec(model_name, config)

    model = build_world_model(spec).to(device)
    initialize_world_model_from_autoencoder(model, config.get("autoencoder_checkpoint"), device)

    history: dict[str, list[float]] = {}
    for stage in config["stages"]:
        stage_name = stage["name"]
        sequence_length = int(stage.get("sequence_length", 1))
        train_dataset = SequenceDataset(
            config["data_root"], split="train", sequence_length=sequence_length, frame_stack=spec.frame_stack
        )
        val_dataset = SequenceDataset(
            config["data_root"], split="val", sequence_length=sequence_length, frame_stack=spec.frame_stack
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        if stage.get("freeze_autoencoder", False):
            freeze_module(model.encoder)
            freeze_module(model.decoder)
        else:
            unfreeze_module(model.encoder)
            unfreeze_module(model.decoder)
        optimizer = torch.optim.AdamW(filter(lambda parameter: parameter.requires_grad, model.parameters()), lr=float(stage.get("learning_rate", 3e-4)))

        train_losses = []
        val_losses = []
        num_epochs = int(stage.get("epochs", 1))
        for epoch in range(num_epochs):
            model.train()
            train_epoch_loss = 0.0
            train_progress = tqdm(
                train_loader,
                desc=f"{stage_name} train {epoch + 1}/{num_epochs}",
                leave=True,
                disable=not show_progress,
            )
            batch_count = 0
            for batch in train_progress:
                optimizer.zero_grad(set_to_none=True)
                loss, _ = _world_model_batch_loss(model, batch, stage, config, device)
                loss.backward()
                optimizer.step()
                train_epoch_loss += float(loss.item())
                batch_count += 1
                train_progress.set_postfix(loss=f"{float(loss.item()):.4f}")
            average_train_loss = train_epoch_loss / max(batch_count, 1)
            train_losses.append(average_train_loss)

            model.eval()
            val_epoch_loss = 0.0
            preview = None
            with torch.no_grad():
                val_progress = tqdm(
                    val_loader,
                    desc=f"{stage_name} val {epoch + 1}/{num_epochs}",
                    leave=False,
                    disable=not show_progress,
                )
                val_batch_count = 0
                for batch_index, batch in enumerate(val_progress):
                    loss, payload = _world_model_batch_loss(model, batch, stage, config, device)
                    val_epoch_loss += float(loss.item())
                    val_batch_count += 1
                    val_progress.set_postfix(loss=f"{float(loss.item()):.4f}")
                    if batch_index == 0:
                        preview = payload
                val_progress.close()
            average_val_loss = val_epoch_loss / max(val_batch_count, 1)
            val_losses.append(average_val_loss)
            train_progress.set_postfix(train_loss=f"{average_train_loss:.4f}", val_loss=f"{average_val_loss:.4f}")
            train_progress.close()
            if preview is not None:
                _save_stage_preview(run_dir / "artifacts" / f"{stage_name}_preview.png", preview)

        history[f"{stage_name}_train_loss"] = train_losses
        history[f"{stage_name}_val_loss"] = val_losses
        save_model_checkpoint(
            run_dir / "checkpoints" / f"{stage_name}.pt",
            model,
            optimizer,
            model_config=to_model_spec_dict(spec),
            training_config=config,
            extra={"stage": stage_name, "history": history},
        )

    save_model_checkpoint(
        run_dir / "checkpoints" / "world_model_final.pt",
        model,
        None,
        model_config=to_model_spec_dict(spec),
        training_config=config,
        extra={"history": history},
    )
    save_metrics(run_dir / "metrics" / "world_model_metrics.json", history)
    return history


def _world_model_batch_loss(
    model: torch.nn.Module,
    batch: dict[str, Any],
    stage: dict[str, Any],
    training_config: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    frames = batch["frames"].to(device)
    actions = batch["actions"].to(device)
    frame_stack = getattr(model, "frame_stack", stage.get("frame_stack", 1))
    image_loss_kwargs = _image_loss_kwargs(training_config, stage)
    current_stack = frames[:, :frame_stack]
    target_current = frames[:, frame_stack - 1]
    encoded = model.encode(current_stack, sample=getattr(model, "variational", False))
    extras: dict[str, torch.Tensor] = {}
    if getattr(model, "variational", False):
        z, mu, logvar = encoded
        extras["mu"] = mu
        extras["logvar"] = logvar
    else:
        z = encoded
    recon = model.decode(z)
    hidden_state = None
    first_prediction_loss = torch.tensor(0.0, device=device)
    rollout_loss = torch.tensor(0.0, device=device)
    latent_loss = torch.tensor(0.0, device=device)
    predicted_frames = []
    gamma = float(stage.get("gamma", 0.9))
    for step in range(actions.shape[1]):
        z, hidden_state = model.predict_next(z, actions[:, step], hidden_state)
        pred_frame = model.decode(z)
        predicted_frames.append(pred_frame)
        target_frame = frames[:, frame_stack + step]
        image_loss = image_reconstruction_loss(pred_frame, target_frame, **image_loss_kwargs)
        if step == 0:
            first_prediction_loss = image_loss
        else:
            rollout_loss = rollout_loss + (gamma ** (step - 1)) * image_loss
        target_stack = frames[:, step + 1 : step + 1 + frame_stack]
        target_encoded = model.encode(target_stack, sample=False)
        if getattr(model, "variational", False):
            target_z = target_encoded[1]
        else:
            target_z = target_encoded
        latent_loss = latent_loss + mse_loss(z, target_z.detach())

    if actions.shape[1] > 1:
        rollout_loss = rollout_loss / (actions.shape[1] - 1)
    latent_loss = latent_loss / actions.shape[1]
    total_loss = (
        float(stage.get("lambda_recon", 1.0)) * image_reconstruction_loss(recon, target_current, **image_loss_kwargs)
        + float(stage.get("lambda_pred", 1.0)) * first_prediction_loss
        + float(stage.get("lambda_latent", 1.0)) * latent_loss
        + float(stage.get("lambda_rollout", 0.0)) * rollout_loss
    )
    if getattr(model, "variational", False):
        total_loss = total_loss + float(stage.get("lambda_kl", 0.001)) * kl_divergence(extras["mu"], extras["logvar"])
    preview = {
        "current": target_current[:8].detach().cpu(),
        "recon": recon[:8].detach().cpu(),
        "target_next": frames[:8, frame_stack].detach().cpu(),
        "pred_next": predicted_frames[0][:8].detach().cpu(),
    }
    return total_loss, preview


def _save_stage_preview(path: Path, preview: dict[str, torch.Tensor]) -> None:
    images = []
    for index in range(preview["current"].shape[0]):
        images.append(tensor_to_image(preview["current"][index]))
        images.append(tensor_to_image(preview["recon"][index]))
        images.append(tensor_to_image(preview["target_next"][index]))
        images.append(tensor_to_image(preview["pred_next"][index]))
    save_image_grid(images, path, columns=4)


def _train_pixel_predictor(
    model: PixelDynamicsPredictor,
    config: dict[str, Any],
    device: torch.device,
    run_dir: Path,
    batch_size: int,
    model_config: dict[str, Any],
    show_progress: bool,
) -> dict[str, Any]:
    sequence_length = int(config.get("sequence_length", 1))
    train_dataset = SequenceDataset(config["data_root"], split="train", sequence_length=sequence_length, frame_stack=model.frame_stack)
    val_dataset = SequenceDataset(config["data_root"], split="val", sequence_length=sequence_length, frame_stack=model.frame_stack)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 3e-4)))
    history = {"train_loss": [], "val_loss": []}
    num_epochs = int(config.get("num_epochs", 2))
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_progress = tqdm(
            train_loader,
            desc=f"pixel train {epoch + 1}/{num_epochs}",
            leave=True,
            disable=not show_progress,
        )
        batch_count = 0
        for batch in train_progress:
            optimizer.zero_grad(set_to_none=True)
            frames = batch["frames"].to(device)
            actions = batch["actions"].to(device)
            current = frames[:, : model.frame_stack]
            target = frames[:, model.frame_stack]
            prediction = model.forward_one_step(current, actions[:, 0])
            loss = image_reconstruction_loss(prediction, target, **_image_loss_kwargs(config))
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())
            batch_count += 1
            train_progress.set_postfix(loss=f"{float(loss.item()):.4f}")
        average_train_loss = train_loss / max(batch_count, 1)
        history["train_loss"].append(average_train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            val_progress = tqdm(
                val_loader,
                desc=f"pixel val {epoch + 1}/{num_epochs}",
                leave=False,
                disable=not show_progress,
            )
            val_batch_count = 0
            for batch in val_progress:
                frames = batch["frames"].to(device)
                actions = batch["actions"].to(device)
                current = frames[:, : model.frame_stack]
                target = frames[:, model.frame_stack]
                prediction = model.forward_one_step(current, actions[:, 0])
                val_loss += float(image_reconstruction_loss(prediction, target, **_image_loss_kwargs(config)).item())
                val_batch_count += 1
                val_progress.set_postfix(loss=f"{float(val_loss / val_batch_count):.4f}")
            val_progress.close()
        average_val_loss = val_loss / max(val_batch_count, 1)
        history["val_loss"].append(average_val_loss)
        train_progress.set_postfix(train_loss=f"{average_train_loss:.4f}", val_loss=f"{average_val_loss:.4f}")
        train_progress.close()
    save_model_checkpoint(
        run_dir / "checkpoints" / "pixel_baseline.pt",
        model,
        optimizer,
        model_config=model_config,
        training_config=config,
        extra={"history": history},
    )
    save_metrics(run_dir / "metrics" / "pixel_baseline_metrics.json", history)
    return history


def _image_loss_kwargs(config: dict[str, Any], stage: dict[str, Any] | None = None) -> dict[str, float]:
    source = config if stage is None else {**config, **stage}
    return {
        "base_weight": float(source.get("image_loss_base_weight", 1.0)),
        "foreground_weight": float(source.get("image_loss_foreground_weight", 8.0)),
        "background_weight": float(source.get("image_loss_background_weight", 0.5)),
        "foreground_threshold": float(source.get("image_loss_foreground_threshold", 0.08)),
    }
