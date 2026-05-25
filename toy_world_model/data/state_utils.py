from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

MAX_BLOCKS = 4


def state_to_probe_targets(
    state: dict[str, Any], image_size: int = 64, max_blocks: int = MAX_BLOCKS, include_velocity: bool = True
) -> dict[str, np.ndarray]:
    agent = state["agent"]
    objects = sorted(state["objects"], key=lambda item: item["id"])
    block_positions = np.zeros((max_blocks, 2), dtype=np.float32)
    block_velocities = np.zeros((max_blocks, 2), dtype=np.float32)
    block_angles = np.zeros((max_blocks, 2), dtype=np.float32)
    collision_flags = np.zeros((max_blocks,), dtype=np.float32)
    presence_mask = np.zeros((max_blocks,), dtype=np.float32)
    block_sizes = np.zeros((max_blocks, 2), dtype=np.float32)

    for index, obj in enumerate(objects[:max_blocks]):
        block_positions[index] = np.array([obj["x"], obj["y"]], dtype=np.float32)
        block_velocities[index] = np.array([obj["vx"], obj["vy"]], dtype=np.float32)
        block_angles[index] = np.array([math.sin(obj["angle"]), math.cos(obj["angle"])], dtype=np.float32)
        collision_flags[index] = float(obj["in_collision"])
        presence_mask[index] = 1.0
        block_sizes[index] = np.array([obj["width"], obj["height"]], dtype=np.float32)

    payload = {
        "agent_position": np.array([agent["x"], agent["y"]], dtype=np.float32),
        "block_positions": block_positions,
        "block_angles": block_angles,
        "collision_flags": collision_flags,
        "presence_mask": presence_mask,
        "block_sizes": block_sizes,
        "num_blocks": np.array([len(objects)], dtype=np.float32),
        "object_mask": render_object_mask_from_state(state, image_size=image_size).astype(np.float32) / 255.0,
    }
    if include_velocity:
        payload["agent_velocity"] = np.array([agent["vx"], agent["vy"]], dtype=np.float32)
        payload["block_velocities"] = block_velocities
    return payload


def render_object_mask_from_state(state: dict[str, Any], image_size: int = 64) -> np.ndarray:
    image = Image.new("L", (image_size, image_size), 0)
    draw = ImageDraw.Draw(image)
    agent = state["agent"]
    radius = agent.get("radius", 0.045)
    x, y = _world_to_pixel(agent["x"], agent["y"], image_size=image_size)
    pixel_radius = int(round(radius * image_size))
    draw.ellipse((x - pixel_radius, y - pixel_radius, x + pixel_radius, y + pixel_radius), fill=255)
    for obj in state["objects"]:
        points = _rectangle_corners(
            obj["x"],
            obj["y"],
            obj["width"],
            obj["height"],
            obj["angle"],
            image_size=image_size,
        )
        draw.polygon(points, fill=255)
    return np.asarray(image, dtype=np.uint8)


def _rectangle_corners(
    center_x: float, center_y: float, width: float, height: float, angle: float, image_size: int
) -> list[tuple[int, int]]:
    half_w = width / 2.0
    half_h = height / 2.0
    base = [(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)]
    cos_theta = math.cos(angle)
    sin_theta = math.sin(angle)
    points = []
    for x, y in base:
        rot_x = cos_theta * x - sin_theta * y + center_x
        rot_y = sin_theta * x + cos_theta * y + center_y
        points.append(_world_to_pixel(rot_x, rot_y, image_size=image_size))
    return points


def _world_to_pixel(x: float, y: float, image_size: int) -> tuple[int, int]:
    return (
        int(round(x * (image_size - 1))),
        int(round(y * (image_size - 1))),
    )
