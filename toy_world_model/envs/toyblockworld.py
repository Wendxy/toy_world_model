from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    import pymunk
except ImportError as exc:  # pragma: no cover - exercised only when dependency is missing
    pymunk = None
    _PYMUNK_IMPORT_ERROR = exc
else:
    _PYMUNK_IMPORT_ERROR = None


ACTION_NAMES = {
    0: "no_op",
    1: "up",
    2: "down",
    3: "left",
    4: "right",
}


@dataclass
class ToyBlockWorldConfig:
    image_size: int = 64
    world_size: float = 1.0
    min_blocks: int = 2
    max_blocks: int = 4
    max_steps: int = 30
    substeps_per_action: int = 8
    action_dt: float = 1.0 / 60.0
    friction: float = 0.85
    linear_damping: float = 0.92
    angular_damping: float = 0.9
    agent_radius: float = 0.045
    agent_speed: float = 1.15
    block_width_range: tuple[float, float] = (0.10, 0.18)
    block_height_range: tuple[float, float] = (0.05, 0.11)
    block_mass_range: tuple[float, float] = (0.8, 1.4)
    max_block_angle: float = math.pi / 6.0
    placement_margin: float = 0.03
    wall_thickness: float = 0.02


class ToyBlockWorld:
    def __init__(self, config: ToyBlockWorldConfig | None = None, seed: int | None = None) -> None:
        if pymunk is None:
            raise ImportError(
                "pymunk is required to use ToyBlockWorld. Install the project dependencies first."
            ) from _PYMUNK_IMPORT_ERROR
        self.config = config or ToyBlockWorldConfig()
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.space: pymunk.Space | None = None
        self.agent_body: pymunk.Body | None = None
        self.agent_shape: pymunk.Circle | None = None
        self.block_bodies: list[pymunk.Body] = []
        self.block_shapes: list[pymunk.Poly] = []
        self.block_specs: list[dict[str, Any]] = []
        self.wall_shapes: list[pymunk.Shape] = []
        self.step_count = 0
        self._last_collision_flags: dict[str, bool] = {}
        self._last_observation: np.ndarray | None = None
        self._last_mask: np.ndarray | None = None

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        last_error: RuntimeError | None = None
        for _ in range(100):
            self.space = pymunk.Space()
            self.space.gravity = (0.0, 0.0)
            self.space.damping = self.config.linear_damping
            self.step_count = 0
            self.block_bodies = []
            self.block_shapes = []
            self.block_specs = []
            self.wall_shapes = []
            try:
                self._build_walls()
                self._build_agent()
                self._build_blocks()
                break
            except RuntimeError as exc:
                last_error = exc
        else:
            raise RuntimeError("Failed to initialize a valid ToyBlockWorld scene.") from last_error
        self._update_collision_flags()
        self._last_observation = self.render()
        self._last_mask = self.render_object_mask()
        return self._last_observation.copy()

    def step(self, action_id: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.space is None or self.agent_body is None:
            raise RuntimeError("ToyBlockWorld.step() called before reset().")
        self.agent_body.velocity = self._action_to_velocity(action_id)
        for _ in range(self.config.substeps_per_action):
            self.space.step(self.config.action_dt)
            self._apply_angular_damping()
        self._clamp_agent()
        self.step_count += 1
        self._update_collision_flags()
        observation = self.render()
        self._last_observation = observation
        self._last_mask = self.render_object_mask()
        info = {
            "action_id": int(action_id),
            "action_name": ACTION_NAMES[int(action_id)],
            "hidden_state": self.get_hidden_state(),
            "object_mask": self._last_mask.copy(),
        }
        reward = 0.0
        terminated = False
        truncated = self.step_count >= self.config.max_steps
        return observation, reward, terminated, truncated, info

    def render(self) -> np.ndarray:
        image = Image.new("RGB", (self.config.image_size, self.config.image_size), (248, 248, 250))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, self.config.image_size - 1, self.config.image_size - 1), outline=(64, 64, 64), width=2)

        for body, spec in zip(self.block_bodies, self.block_specs):
            points = [self._world_to_pixel(point) for point in self._rectangle_corners(body.position, spec["width"], spec["height"], body.angle)]
            draw.polygon(points, fill=tuple(spec["color"]), outline=(30, 30, 30))

        if self.agent_body is None:
            raise RuntimeError("Agent body is unavailable.")
        x, y = self._world_to_pixel(self.agent_body.position)
        radius = int(round(self.config.agent_radius * self.config.image_size))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(55, 102, 255), outline=(20, 20, 20))
        return np.asarray(image, dtype=np.uint8)

    def render_object_mask(self) -> np.ndarray:
        image = Image.new("L", (self.config.image_size, self.config.image_size), 0)
        draw = ImageDraw.Draw(image)
        for body, spec in zip(self.block_bodies, self.block_specs):
            points = [self._world_to_pixel(point) for point in self._rectangle_corners(body.position, spec["width"], spec["height"], body.angle)]
            draw.polygon(points, fill=255)
        if self.agent_body is None:
            raise RuntimeError("Agent body is unavailable.")
        x, y = self._world_to_pixel(self.agent_body.position)
        radius = int(round(self.config.agent_radius * self.config.image_size))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
        return np.asarray(image, dtype=np.uint8)

    def get_hidden_state(self) -> dict[str, Any]:
        if self.agent_body is None:
            raise RuntimeError("ToyBlockWorld.get_hidden_state() called before reset().")
        objects = []
        for body, spec in zip(self.block_bodies, self.block_specs):
            objects.append(
                {
                    "id": spec["id"],
                    "type": "rectangle",
                    "x": float(body.position.x),
                    "y": float(body.position.y),
                    "vx": float(body.velocity.x),
                    "vy": float(body.velocity.y),
                    "angle": float(body.angle),
                    "angular_velocity": float(body.angular_velocity),
                    "width": float(spec["width"]),
                    "height": float(spec["height"]),
                    "mass": float(spec["mass"]),
                    "in_collision": bool(self._last_collision_flags.get(spec["id"], False)),
                }
            )
        return {
            "t": int(self.step_count),
            "seed": self.seed,
            "config": asdict(self.config),
            "agent": {
                "id": "agent",
                "type": "circle",
                "x": float(self.agent_body.position.x),
                "y": float(self.agent_body.position.y),
                "vx": float(self.agent_body.velocity.x),
                "vy": float(self.agent_body.velocity.y),
                "radius": float(self.config.agent_radius),
                "in_collision": bool(self._last_collision_flags.get("agent", False)),
            },
            "objects": objects,
        }

    def _build_walls(self) -> None:
        assert self.space is not None
        world = self.config.world_size
        margin = self.config.wall_thickness
        static_body = self.space.static_body
        wall_points = [
            ((margin, margin), (world - margin, margin)),
            ((world - margin, margin), (world - margin, world - margin)),
            ((world - margin, world - margin), (margin, world - margin)),
            ((margin, world - margin), (margin, margin)),
        ]
        for start, end in wall_points:
            wall = pymunk.Segment(static_body, start, end, margin / 2.0)
            wall.elasticity = 0.2
            wall.friction = self.config.friction
            wall.collision_type = 10
            self.space.add(wall)
            self.wall_shapes.append(wall)

    def _build_agent(self) -> None:
        assert self.space is not None
        mass = 1.0
        radius = self.config.agent_radius
        inertia = pymunk.moment_for_circle(mass, 0.0, radius)
        body = pymunk.Body(mass, inertia)
        body.position = self._sample_point(radius + self.config.placement_margin)
        shape = pymunk.Circle(body, radius)
        shape.friction = self.config.friction
        shape.elasticity = 0.2
        shape.collision_type = 1
        self.space.add(body, shape)
        self.agent_body = body
        self.agent_shape = shape

    def _build_blocks(self) -> None:
        assert self.space is not None
        num_blocks = int(self.rng.integers(self.config.min_blocks, self.config.max_blocks + 1))
        occupied = [self._circle_footprint(self.agent_body.position, self.config.agent_radius + self.config.placement_margin)]
        for index in range(num_blocks):
            width = float(self.rng.uniform(*self.config.block_width_range))
            height = float(self.rng.uniform(*self.config.block_height_range))
            mass = float(self.rng.uniform(*self.config.block_mass_range))
            angle = float(self.rng.uniform(-self.config.max_block_angle, self.config.max_block_angle))
            position, footprint = self._sample_non_overlapping_position(width, height, angle, occupied)
            occupied.append(footprint)
            body = pymunk.Body(mass, pymunk.moment_for_box(mass, (width, height)))
            body.position = position
            body.angle = angle
            shape = pymunk.Poly.create_box(body, size=(width, height))
            shape.friction = self.config.friction
            shape.elasticity = 0.2
            shape.collision_type = 2
            color = [int(channel) for channel in self.rng.integers(80, 220, size=3)]
            spec = {"id": f"block_{index}", "width": width, "height": height, "mass": mass, "color": color}
            self.space.add(body, shape)
            self.block_bodies.append(body)
            self.block_shapes.append(shape)
            self.block_specs.append(spec)

    def _sample_non_overlapping_position(
        self,
        width: float,
        height: float,
        angle: float,
        occupied: list[tuple[float, float, float, float]],
    ) -> tuple[tuple[float, float], tuple[float, float, float, float]]:
        half_width = width / 2.0
        half_height = height / 2.0
        cos_theta = abs(math.cos(angle))
        sin_theta = abs(math.sin(angle))
        aabb_half_width = cos_theta * half_width + sin_theta * half_height + self.config.placement_margin
        aabb_half_height = sin_theta * half_width + cos_theta * half_height + self.config.placement_margin
        for _ in range(2000):
            x, y = self._sample_point(max(aabb_half_width, aabb_half_height) + self.config.wall_thickness)
            candidate = (
                x - aabb_half_width,
                y - aabb_half_height,
                x + aabb_half_width,
                y + aabb_half_height,
            )
            if not any(self._boxes_overlap(candidate, other) for other in occupied):
                return (x, y), candidate
        raise RuntimeError("Failed to sample a non-overlapping block placement.")

    def _sample_point(self, padding: float) -> tuple[float, float]:
        world = self.config.world_size
        return (
            float(self.rng.uniform(padding, world - padding)),
            float(self.rng.uniform(padding, world - padding)),
        )

    def _circle_footprint(self, position: pymunk.Vec2d, radius: float) -> tuple[float, float, float, float]:
        return (position.x - radius, position.y - radius, position.x + radius, position.y + radius)

    def _boxes_overlap(self, first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> bool:
        return not (
            first[2] < second[0] or first[0] > second[2] or first[3] < second[1] or first[1] > second[3]
        )

    def _action_to_velocity(self, action_id: int) -> tuple[float, float]:
        speed = self.config.agent_speed
        mapping = {
            0: (0.0, 0.0),
            1: (0.0, -speed),
            2: (0.0, speed),
            3: (-speed, 0.0),
            4: (speed, 0.0),
        }
        if action_id not in mapping:
            raise ValueError(f"Unknown action_id: {action_id}")
        return mapping[action_id]

    def _apply_angular_damping(self) -> None:
        for body in self.block_bodies:
            body.angular_velocity *= self.config.angular_damping

    def _clamp_agent(self) -> None:
        if self.agent_body is None:
            return
        radius = self.config.agent_radius + self.config.wall_thickness
        x = min(max(self.agent_body.position.x, radius), self.config.world_size - radius)
        y = min(max(self.agent_body.position.y, radius), self.config.world_size - radius)
        self.agent_body.position = (x, y)

    def _update_collision_flags(self) -> None:
        assert self.space is not None
        flags: dict[str, bool] = {"agent": False}
        for spec in self.block_specs:
            flags[spec["id"]] = False
        dynamic_shapes = [self.agent_shape, *self.block_shapes]
        shape_ids = ["agent", *[spec["id"] for spec in self.block_specs]]
        for shape_id, shape in zip(shape_ids, dynamic_shapes):
            if shape is None:
                continue
            for query_info in self.space.shape_query(shape):
                if query_info.shape is shape:
                    continue
                flags[shape_id] = True
                if query_info.shape in dynamic_shapes:
                    other_index = dynamic_shapes.index(query_info.shape)
                    flags[shape_ids[other_index]] = True
        self._last_collision_flags = flags

    def _rectangle_corners(
        self, position: pymunk.Vec2d, width: float, height: float, angle: float
    ) -> list[tuple[float, float]]:
        half_w = width / 2.0
        half_h = height / 2.0
        base = [(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)]
        cos_theta = math.cos(angle)
        sin_theta = math.sin(angle)
        output = []
        for x, y in base:
            rotated_x = cos_theta * x - sin_theta * y + position.x
            rotated_y = sin_theta * x + cos_theta * y + position.y
            output.append((rotated_x, rotated_y))
        return output

    def _world_to_pixel(self, point: tuple[float, float] | pymunk.Vec2d) -> tuple[int, int]:
        if isinstance(point, pymunk.Vec2d):
            x, y = point.x, point.y
        else:
            x, y = point
        pixel_x = int(round(x / self.config.world_size * (self.config.image_size - 1)))
        pixel_y = int(round(y / self.config.world_size * (self.config.image_size - 1)))
        return pixel_x, pixel_y
