from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from toy_world_model.utils import ensure_dir


def save_image_grid(images: Iterable[np.ndarray], path: str | Path, columns: int = 4) -> None:
    image_list = [Image.fromarray(image) for image in images]
    if not image_list:
        return
    width, height = image_list[0].size
    rows = (len(image_list) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, rows * height), (255, 255, 255))
    for index, image in enumerate(image_list):
        row = index // columns
        column = index % columns
        canvas.paste(image, (column * width, row * height))
    ensure_dir(Path(path).parent)
    canvas.save(path)


def save_rollout_grid(
    ground_truth: list[np.ndarray],
    prediction: list[np.ndarray],
    path: str | Path,
) -> None:
    rows = []
    error_row = [np.abs(gt.astype(np.int16) - pred.astype(np.int16)).clip(0, 255).astype(np.uint8) for gt, pred in zip(ground_truth, prediction)]
    for image_row in [ground_truth, prediction, error_row]:
        row_image = Image.new("RGB", (len(image_row) * image_row[0].shape[1], image_row[0].shape[0]), (255, 255, 255))
        for index, array in enumerate(image_row):
            row_image.paste(Image.fromarray(array), (index * array.shape[1], 0))
        rows.append(row_image)
    canvas = Image.new("RGB", (rows[0].size[0], rows[0].size[1] * len(rows)), (255, 255, 255))
    for row_index, row_image in enumerate(rows):
        canvas.paste(row_image, (0, row_index * row_image.size[1]))
    ensure_dir(Path(path).parent)
    canvas.save(path)


def save_counterfactual_panel(
    initial_frame: np.ndarray,
    action_predictions: list[tuple[str, np.ndarray]],
    path: str | Path,
) -> None:
    tiles = [Image.fromarray(initial_frame)]
    for action_name, prediction in action_predictions:
        tile = Image.fromarray(prediction)
        tiles.append(ImageOps.expand(tile, border=2, fill=(220, 220, 220)))
    width, height = tiles[0].size
    canvas = Image.new("RGB", (width * len(tiles), height), (255, 255, 255))
    for index, tile in enumerate(tiles):
        canvas.paste(tile, (index * width, 0))
    ensure_dir(Path(path).parent)
    canvas.save(path)


def save_rollout_side_by_side_gif(
    ground_truth: list[np.ndarray],
    prediction: list[np.ndarray],
    path: str | Path,
    duration_ms: int = 250,
) -> None:
    frames = [
        _compose_side_by_side_frame(gt_frame, pred_frame, step_index + 1, right_label="Prediction")
        for step_index, (gt_frame, pred_frame) in enumerate(zip(ground_truth, prediction))
    ]
    _save_gif_frames(frames, path, duration_ms=duration_ms)


def save_prediction_rollout_gif(
    prediction: list[np.ndarray],
    path: str | Path,
    duration_ms: int = 250,
) -> None:
    frames = [
        _compose_single_frame(pred_frame, title=f"Prediction t={step_index + 1}")
        for step_index, pred_frame in enumerate(prediction)
    ]
    _save_gif_frames(frames, path, duration_ms=duration_ms)


def save_counterfactual_gif(
    initial_frame: np.ndarray,
    action_predictions: list[tuple[str, np.ndarray]],
    path: str | Path,
    duration_ms: int = 450,
) -> None:
    frames = [
        _compose_side_by_side_frame(
            initial_frame,
            prediction,
            step_index + 1,
            left_label="Initial",
            right_label=f"Action: {action_name}",
        )
        for step_index, (action_name, prediction) in enumerate(action_predictions)
    ]
    _save_gif_frames(frames, path, duration_ms=duration_ms)


def _save_gif_frames(frames: list[Image.Image], path: str | Path, duration_ms: int) -> None:
    if not frames:
        return
    ensure_dir(Path(path).parent)
    first_frame, *remaining_frames = [frame.convert("P", palette=Image.Palette.ADAPTIVE) for frame in frames]
    first_frame.save(
        path,
        save_all=True,
        append_images=remaining_frames,
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )


def _compose_single_frame(image: np.ndarray, title: str) -> Image.Image:
    frame = Image.fromarray(image)
    return _with_header(frame, title)


def _compose_side_by_side_frame(
    left_image: np.ndarray,
    right_image: np.ndarray,
    step_index: int,
    left_label: str = "Ground Truth",
    right_label: str = "Prediction",
) -> Image.Image:
    left = _with_header(Image.fromarray(left_image), f"{left_label} t={step_index}")
    right = _with_header(Image.fromarray(right_image), f"{right_label} t={step_index}")
    gap = 6
    canvas = Image.new("RGB", (left.width + right.width + gap, max(left.height, right.height)), (255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + gap, 0))
    return canvas


def _with_header(image: Image.Image, label: str) -> Image.Image:
    header_height = 16
    canvas = Image.new("RGB", (image.width, image.height + header_height), (255, 255, 255))
    canvas.paste(image, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, image.width, header_height), fill=(245, 245, 245))
    draw.text((4, 3), label, fill=(32, 32, 32))
    return canvas
