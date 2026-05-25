from __future__ import annotations

from pathlib import Path
from typing import Any

from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from toy_world_model.data.dataset import FrameDataset, SequenceDataset
from toy_world_model.evaluation.visualization import save_image_grid
from toy_world_model.models import build_world_model
from toy_world_model.models.world_model import ModelSpec, resolve_model_spec
from toy_world_model.progress import tqdm
from toy_world_model.training.losses import image_reconstruction_loss, kl_divergence
from toy_world_model.training.utils import save_metrics, save_model_checkpoint, select_device, to_model_spec_dict, training_run_dir
from toy_world_model.utils import set_global_seed, tensor_to_image


def train_autoencoder(config: dict[str, Any]) -> dict[str, Any]:
    set_global_seed(int(config.get("seed", 7)))
    device = select_device(config.get("device"))
    model_name = config.get("model_name", "mvp")
    spec = resolve_model_spec(model_name, config)
    run_dir = training_run_dir(config["output_dir"], config["run_name"])
    model = build_world_model(spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 3e-4)))
    batch_size = int(config.get("batch_size", 64))
    num_epochs = int(config.get("num_epochs", 10))
    train_dataset, val_dataset, dataset_info = _prepare_autoencoder_datasets(spec, config)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_checkpoint = run_dir / "checkpoints" / "autoencoder_best.pt"
    show_progress = bool(config.get("progress", True))
    save_every_epoch = bool(config.get("save_reconstructions_every_epoch", False))
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        beta = _kl_beta(config, epoch)
        progress = tqdm(
            train_loader,
            desc=f"AE train {epoch + 1}/{num_epochs}",
            leave=True,
            disable=not show_progress,
        )
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            inputs, targets = _autoencoder_batch_to_io(batch, spec.frame_stack, device)
            recon, extras = model.reconstruct(inputs, sample_latent=spec.variational)
            loss = image_reconstruction_loss(recon, targets, **_image_loss_kwargs(config))
            if spec.variational:
                loss = loss + beta * kl_divergence(extras["mu"], extras["logvar"])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            batch_count += 1
            progress.set_postfix(loss=f"{float(loss.item()):.4f}", beta=f"{beta:.4f}")
        train_loss = epoch_loss / max(batch_count, 1)
        history["train_loss"].append(train_loss)

        val_loss, val_preview = _validate_autoencoder(
            model,
            val_loader,
            spec.frame_stack,
            device,
            config,
            desc=f"AE val {epoch + 1}/{num_epochs}",
            show_progress=show_progress,
        )
        history["val_loss"].append(val_loss)
        progress.set_postfix(train_loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}", beta=f"{beta:.4f}")
        progress.close()
        if val_preview and save_every_epoch:
            save_image_grid(
                val_preview,
                run_dir / "artifacts" / f"reconstructions_epoch_{epoch + 1:03d}.png",
                columns=4,
            )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_model_checkpoint(
                best_checkpoint,
                model,
                optimizer,
                model_config=to_model_spec_dict(spec),
                training_config=config,
                extra={"best_val_loss": best_val_loss},
            )
            if val_preview:
                save_image_grid(val_preview, run_dir / "artifacts" / "reconstructions.png", columns=4)

    metrics = {"best_val_loss": best_val_loss, **history, **dataset_info}
    save_metrics(run_dir / "metrics" / "autoencoder_metrics.json", metrics)
    return metrics


def _validate_autoencoder(
    model: torch.nn.Module,
    loader: DataLoader,
    frame_stack: int,
    device: torch.device,
    config: dict[str, Any],
    desc: str,
    show_progress: bool,
) -> tuple[float, list]:
    model.eval()
    losses = []
    preview = []
    with torch.no_grad():
        progress = tqdm(loader, desc=desc, leave=False, disable=not show_progress)
        for batch_index, batch in enumerate(progress):
            inputs, targets = _autoencoder_batch_to_io(batch, frame_stack, device)
            recon, extras = model.reconstruct(inputs, sample_latent=False)
            loss = image_reconstruction_loss(recon, targets, **_image_loss_kwargs(config))
            if getattr(model, "variational", False) and extras:
                loss = loss + kl_divergence(extras["mu"], extras["logvar"]) * 0.001
            losses.append(float(loss.item()))
            progress.set_postfix(loss=f"{float(loss.item()):.4f}")
            if batch_index == 0:
                for index in range(min(8, targets.shape[0])):
                    preview.append(tensor_to_image(targets[index].cpu()))
                    preview.append(tensor_to_image(recon[index].cpu()))
        progress.close()
    return float(sum(losses) / max(len(losses), 1)), preview


def _autoencoder_batch_to_io(batch: dict[str, Any], frame_stack: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if "image" in batch:
        image = batch["image"].to(device)
        return image, image
    frames = batch["frames"].to(device)
    inputs = frames[:, :frame_stack]
    targets = frames[:, frame_stack - 1]
    return inputs, targets


def _kl_beta(config: dict[str, Any], epoch: int) -> float:
    target_beta = float(config.get("beta_kl", 0.001))
    warmup_epochs = int(config.get("kl_warmup_epochs", 20))
    if warmup_epochs <= 0:
        return target_beta
    return target_beta * min((epoch + 1) / warmup_epochs, 1.0)


def _image_loss_kwargs(config: dict[str, Any]) -> dict[str, float]:
    return {
        "base_weight": float(config.get("image_loss_base_weight", 1.0)),
        "foreground_weight": float(config.get("image_loss_foreground_weight", 8.0)),
        "background_weight": float(config.get("image_loss_background_weight", 0.5)),
        "foreground_threshold": float(config.get("image_loss_foreground_threshold", 0.08)),
    }


def _prepare_autoencoder_datasets(
    spec: ModelSpec,
    config: dict[str, Any],
) -> tuple[Dataset[Any], Dataset[Any], dict[str, Any]]:
    train_dataset = _build_autoencoder_dataset(spec, config["data_root"], split="train")
    val_dataset = _build_autoencoder_dataset(spec, config["data_root"], split="val")
    dataset_info = {
        "overfit_mode": False,
        "train_dataset_size": len(train_dataset),
        "val_dataset_size": len(val_dataset),
    }
    overfit_num_samples = int(config.get("overfit_num_samples", 0) or 0)
    if overfit_num_samples <= 0:
        return train_dataset, val_dataset, dataset_info

    train_subset_size = min(overfit_num_samples, len(train_dataset))
    train_indices = list(range(train_subset_size))
    train_subset = Subset(train_dataset, train_indices)
    if bool(config.get("overfit_use_train_for_val", True)):
        val_subset = Subset(_build_autoencoder_dataset(spec, config["data_root"], split="train"), train_indices)
    else:
        val_subset_size = min(int(config.get("overfit_val_num_samples", train_subset_size)), len(val_dataset))
        val_subset = Subset(val_dataset, list(range(val_subset_size)))
    dataset_info = {
        "overfit_mode": True,
        "overfit_num_samples": train_subset_size,
        "train_dataset_size": len(train_subset),
        "val_dataset_size": len(val_subset),
    }
    return train_subset, val_subset, dataset_info


def _build_autoencoder_dataset(spec: ModelSpec, data_root: str, split: str) -> Dataset[Any]:
    if spec.frame_stack == 1:
        return FrameDataset(data_root, split=split)
    return SequenceDataset(data_root, split=split, sequence_length=1, frame_stack=spec.frame_stack)
