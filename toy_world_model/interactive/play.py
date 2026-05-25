from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from toy_world_model.runtime import prepare_runtime_environment

prepare_runtime_environment()

import torch
from PIL import Image, ImageDraw

try:
    import pygame
except ImportError as exc:  # pragma: no cover - exercised only when dependency is missing
    pygame = None
    _PYGAME_IMPORT_ERROR = exc
else:
    _PYGAME_IMPORT_ERROR = None

from toy_world_model.data import allocate_trajectory_dir, save_trajectory
from toy_world_model.envs import ACTION_NAMES, ToyBlockWorld, ToyBlockWorldConfig
from toy_world_model.training.utils import load_model_checkpoint, select_device
from toy_world_model.utils import ensure_dir, image_to_tensor, set_global_seed, tensor_to_image


@dataclass
class PlayConfig:
    data_root: str = "data/block_push_v1"
    split: str = "train"
    source_name: str = "human"
    record_on_start: bool = False
    save_on_quit: bool = True
    save_gif_preview: bool = True
    gif_frame_duration_ms: int | None = None
    gif_filename: str = "preview.gif"
    predict_checkpoint: str | None = None
    predict_device: str | None = None
    prediction_horizon: int = 5
    prediction_mode: str = "rollout"
    step_mode: str = "discrete"
    auto_reset: bool = True
    fps: int = 12
    scale: int = 8
    seed: int | None = None
    window_title: str = "ToyBlockWorld Interactive"
    env: ToyBlockWorldConfig = field(default_factory=ToyBlockWorldConfig)


class LiveWorldModelPreviewer:
    def __init__(
        self,
        model: torch.nn.Module,
        frame_stack: int,
        device: torch.device,
        horizon: int,
        model_label: str,
    ) -> None:
        self.model = model
        self.frame_stack = max(int(frame_stack), 1)
        self.device = device
        self.horizon = max(int(horizon), 1)
        self.model_label = model_label

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        requested_device: str | None,
        horizon: int,
    ) -> "LiveWorldModelPreviewer":
        device = select_device(requested_device)
        model, checkpoint = load_model_checkpoint(checkpoint_path, device=device)
        frame_stack = int(checkpoint["model_config"].get("frame_stack", 1))
        return cls(
            model=model,
            frame_stack=frame_stack,
            device=device,
            horizon=horizon,
            model_label=Path(checkpoint_path).name,
        )

    def build_stack(self, frame_history: list[np.ndarray]) -> torch.Tensor:
        if not frame_history:
            raise ValueError("frame_history must contain at least one frame.")
        history = [frame.copy() for frame in frame_history[-self.frame_stack :]]
        while len(history) < self.frame_stack:
            history.insert(0, history[0].copy())
        frame_tensor = torch.stack([image_to_tensor(frame) for frame in history], dim=0)
        return frame_tensor.unsqueeze(0).to(self.device)

    def predict_rollout(self, frame_history: list[np.ndarray], action_id: int, horizon: int | None = None) -> list[np.ndarray]:
        rollout_horizon = max(int(horizon or self.horizon), 1)
        frame_stack = self.build_stack(frame_history)
        action_tensor = torch.full((1, rollout_horizon), int(action_id), dtype=torch.long, device=self.device)
        action_sequence = torch.nn.functional.one_hot(action_tensor, num_classes=5).float()
        with torch.no_grad():
            predicted_frames, _ = self.model.rollout(frame_stack, action_sequence)
        return [tensor_to_image(predicted_frames[0, step].cpu()) for step in range(predicted_frames.shape[1])]

    def predict_counterfactuals(self, frame_history: list[np.ndarray]) -> list[tuple[str, np.ndarray]]:
        frame_stack = self.build_stack(frame_history)
        predictions: list[tuple[str, np.ndarray]] = []
        with torch.no_grad():
            for action_id, action_name in sorted(ACTION_NAMES.items()):
                action_tensor = torch.tensor([[action_id]], dtype=torch.long, device=self.device)
                action_sequence = torch.nn.functional.one_hot(action_tensor, num_classes=5).float()
                predicted_frames, _ = self.model.rollout(frame_stack, action_sequence)
                predictions.append((action_name, tensor_to_image(predicted_frames[0, 0].cpu())))
        return predictions


class EpisodeRecorder:
    def __init__(self, config: PlayConfig) -> None:
        self.config = config
        self.frames: list[np.ndarray] = []
        self.actions: list[dict[str, Any]] = []
        self.states: list[dict[str, Any]] = []
        self.current_seed: int | None = None

    def start_episode(self, initial_frame: np.ndarray, initial_state: dict[str, Any], seed: int | None) -> None:
        self.frames = [initial_frame.copy()]
        self.actions = []
        self.states = [initial_state]
        self.current_seed = seed

    def append_step(self, action_id: int, frame: np.ndarray, state: dict[str, Any]) -> None:
        self.actions.append(
            {
                "t": len(self.actions),
                "action_id": int(action_id),
                "action_name": ACTION_NAMES[int(action_id)],
            }
        )
        self.frames.append(frame.copy())
        self.states.append(state)

    def has_episode(self) -> bool:
        return len(self.actions) > 0 and len(self.frames) == len(self.actions) + 1 and len(self.states) == len(self.frames)

    def save_current_episode(self, end_reason: str) -> str | None:
        if not self.has_episode():
            return None
        trajectory_dir = allocate_trajectory_dir(
            self.config.data_root,
            self.config.split,
            source_name=self.config.source_name,
        )
        metadata = {
            "seed": self.current_seed,
            "split": self.config.split,
            "source_name": self.config.source_name,
            "control_mode": "human_interactive",
            "trajectory_length": len(self.actions),
            "num_frames": len(self.frames),
            "num_blocks": len(self.states[0]["objects"]) if self.states else 0,
            "end_reason": end_reason,
            "preview_gif": self.config.gif_filename if self.config.save_gif_preview else None,
            "gif_frame_duration_ms": self._gif_frame_duration_ms() if self.config.save_gif_preview else None,
            "env_config": asdict(self.config.env),
        }
        saved_path = save_trajectory(trajectory_dir, self.frames, self.actions, self.states, metadata)
        if self.config.save_gif_preview:
            _save_episode_gif(
                self.frames,
                self.actions,
                saved_path / self.config.gif_filename,
                duration_ms=self._gif_frame_duration_ms(),
            )
        return str(saved_path)

    def _gif_frame_duration_ms(self) -> int:
        if self.config.gif_frame_duration_ms is not None:
            return max(int(self.config.gif_frame_duration_ms), 1)
        return max(int(round(1000 / max(self.config.fps, 1))), 1)


def play_toyblockworld(config_dict: dict[str, Any]) -> None:
    if pygame is None:
        raise ImportError(
            "pygame is required for the interactive viewer. Install the project dependencies first."
        ) from _PYGAME_IMPORT_ERROR

    env_config_dict = config_dict.get("env", {})
    config = PlayConfig(
        data_root=config_dict.get("data_root", "data/block_push_v1"),
        split=config_dict.get("split", "train"),
        source_name=config_dict.get("source_name", "human"),
        record_on_start=bool(config_dict.get("record_on_start", False)),
        save_on_quit=bool(config_dict.get("save_on_quit", True)),
        save_gif_preview=bool(config_dict.get("save_gif_preview", True)),
        gif_frame_duration_ms=config_dict.get("gif_frame_duration_ms"),
        gif_filename=config_dict.get("gif_filename", "preview.gif"),
        predict_checkpoint=config_dict.get("predict_checkpoint"),
        predict_device=config_dict.get("predict_device"),
        prediction_horizon=int(config_dict.get("prediction_horizon", 5)),
        prediction_mode=config_dict.get("prediction_mode", "rollout"),
        step_mode=config_dict.get("step_mode", "discrete"),
        auto_reset=bool(config_dict.get("auto_reset", True)),
        fps=int(config_dict.get("fps", 12)),
        scale=int(config_dict.get("scale", 8)),
        seed=config_dict.get("seed"),
        window_title=config_dict.get("window_title", "ToyBlockWorld Interactive"),
        env=ToyBlockWorldConfig(**env_config_dict),
    )
    ensure_dir(config.data_root)
    if config.seed is not None:
        set_global_seed(config.seed)
    env = ToyBlockWorld(config.env, seed=config.seed)
    recorder = EpisodeRecorder(config)
    predictor = (
        LiveWorldModelPreviewer.from_checkpoint(
            checkpoint_path=config.predict_checkpoint,
            requested_device=config.predict_device,
            horizon=config.prediction_horizon,
        )
        if config.predict_checkpoint
        else None
    )
    prediction_mode = _normalize_prediction_mode(config.prediction_mode)
    step_mode = _normalize_step_mode(config.step_mode)
    prediction_visible = predictor is not None

    pygame.init()
    pygame.font.init()
    panel_width = config.env.image_size * config.scale
    panel_gap = 12
    screen_width = panel_width * (2 if predictor is not None else 1) + (panel_gap if predictor is not None else 0)
    screen = pygame.display.set_mode((screen_width, panel_width + 132))
    pygame.display.set_caption(config.window_title)
    font = pygame.font.Font(None, 22)
    clock = pygame.time.Clock()

    recording = config.record_on_start
    episode_index = 0
    if predictor is not None:
        status_message = f"Loaded predictor {predictor.model_label}"
    else:
        status_message = "Prediction disabled; set predict_checkpoint in config"

    def reset_episode(reason: str | None = None) -> tuple[np.ndarray, dict[str, Any], list[np.ndarray]]:
        nonlocal episode_index, status_message
        if reason is not None and recording:
            saved_path = recorder.save_current_episode(reason)
            if saved_path:
                status_message = f"Saved {saved_path}"
        episode_seed = (config.seed + episode_index) if config.seed is not None else None
        observation = env.reset(seed=episode_seed)
        state = env.get_hidden_state()
        recorder.start_episode(observation, state, episode_seed)
        episode_index += 1
        return observation, state, [observation.copy()]

    observation, state, frame_history = reset_episode(reason=None)
    current_action_id = 0
    running = True

    while running:
        queued_action_id: int | None = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                if config.save_on_quit and recording:
                    saved_path = recorder.save_current_episode("quit")
                    if saved_path:
                        status_message = f"Saved {saved_path}"
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    if config.save_on_quit and recording:
                        saved_path = recorder.save_current_episode("quit")
                        if saved_path:
                            status_message = f"Saved {saved_path}"
                    running = False
                elif event.key == pygame.K_n:
                    observation, state, frame_history = reset_episode(reason="manual_reset")
                    current_action_id = 0
                elif event.key == pygame.K_r:
                    if recording:
                        saved_path = recorder.save_current_episode("recording_toggled_off")
                        recording = False
                        status_message = f"Recording OFF; saved {saved_path}" if saved_path else "Recording OFF"
                    else:
                        recording = True
                        status_message = "Recording ON"
                        observation, state, frame_history = reset_episode(reason=None)
                        current_action_id = 0
                elif predictor is not None and event.key == pygame.K_c:
                    prediction_mode = "counterfactual" if prediction_mode == "rollout" else "rollout"
                    status_message = f"Prediction mode: {prediction_mode}"
                elif predictor is not None and event.key == pygame.K_p:
                    prediction_visible = not prediction_visible
                    status_message = "Prediction panel ON" if prediction_visible else "Prediction panel OFF"
                else:
                    discrete_action = _key_to_action(event.key)
                    if discrete_action is not None and step_mode == "discrete":
                        queued_action_id = discrete_action

        if not running:
            break

        if step_mode == "continuous":
            action_id = _pressed_keys_to_action(pygame.key.get_pressed())
            should_step = True
        else:
            action_id = queued_action_id if queued_action_id is not None else current_action_id
            should_step = queued_action_id is not None

        if should_step:
            observation, _, terminated, truncated, info = env.step(action_id)
            state = info["hidden_state"]
            frame_history.append(observation.copy())
            if predictor is not None:
                frame_history = frame_history[-max(predictor.frame_stack, config.prediction_horizon, 1) :]
            if recording:
                recorder.append_step(action_id, observation, state)
            current_action_id = action_id
        else:
            terminated = False
            truncated = False

        prediction_panel = None
        if predictor is not None and prediction_visible:
            if prediction_mode == "counterfactual":
                prediction_panel = _compose_counterfactual_panel(predictor.predict_counterfactuals(frame_history))
            else:
                prediction_panel = _compose_rollout_panel(
                    predictor.predict_rollout(frame_history, action_id),
                    ACTION_NAMES[action_id],
                )

        _draw_scene(
            screen=screen,
            observation=observation,
            prediction_panel=prediction_panel,
            font=font,
            config=config,
            state=state,
            action_id=current_action_id,
            recording=recording,
            status_message=status_message,
            predictor=predictor,
            prediction_mode=prediction_mode,
            prediction_visible=prediction_visible,
            step_mode=step_mode,
            panel_gap=panel_gap,
        )
        pygame.display.flip()
        clock.tick(config.fps)

        if should_step and (terminated or truncated):
            end_reason = "terminated" if terminated else "max_steps"
            if config.auto_reset:
                observation, state, frame_history = reset_episode(reason=end_reason)
                current_action_id = 0
            else:
                status_message = f"Episode ended: {end_reason}"

    pygame.quit()


def _pressed_keys_to_action(keys: Any) -> int:
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        return 1
    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        return 2
    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        return 3
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        return 4
    return 0


def _key_to_action(key: int) -> int | None:
    if key in (pygame.K_SPACE,):
        return 0
    if key in (pygame.K_UP, pygame.K_w):
        return 1
    if key in (pygame.K_DOWN, pygame.K_s):
        return 2
    if key in (pygame.K_LEFT, pygame.K_a):
        return 3
    if key in (pygame.K_RIGHT, pygame.K_d):
        return 4
    return None


def _draw_scene(
    screen: Any,
    observation: np.ndarray,
    prediction_panel: np.ndarray | None,
    font: Any,
    config: PlayConfig,
    state: dict[str, Any],
    action_id: int,
    recording: bool,
    status_message: str,
    predictor: LiveWorldModelPreviewer | None,
    prediction_mode: str,
    prediction_visible: bool,
    step_mode: str,
    panel_gap: int,
) -> None:
    image_height = config.env.image_size * config.scale
    panel_width = config.env.image_size * config.scale
    screen.fill((8, 8, 12))
    rgb_bytes = observation.tobytes()
    surface = pygame.image.frombuffer(rgb_bytes, (config.env.image_size, config.env.image_size), "RGB")
    scaled = pygame.transform.scale(surface, (panel_width, image_height))
    screen.blit(scaled, (0, 0))
    pygame.draw.rect(screen, (235, 235, 240), (0, 0, panel_width, image_height), 2)
    _draw_panel_label(screen, font, "Actual world", 0)

    if predictor is not None:
        preview_array = prediction_panel if prediction_panel is not None else _compose_message_panel("Prediction paused")
        preview_surface = pygame.image.frombuffer(
            preview_array.tobytes(),
            (preview_array.shape[1], preview_array.shape[0]),
            "RGB",
        )
        preview_scaled = pygame.transform.scale(preview_surface, (panel_width, image_height))
        screen.blit(preview_scaled, (panel_width + panel_gap, 0))
        pygame.draw.rect(screen, (235, 235, 240), (panel_width + panel_gap, 0, panel_width, image_height), 2)
        _draw_panel_label(
            screen,
            font,
            "Predicted world" if prediction_mode == "rollout" else "Counterfactual preview",
            panel_width + panel_gap,
        )

    pygame.draw.rect(screen, (18, 18, 24), (0, image_height, screen.get_width(), 132))

    lines = [
        f"Action: {ACTION_NAMES[action_id]}  Step: {state['t']}/{config.env.max_steps}",
        f"Recording: {'ON' if recording else 'OFF'}  Split: {config.split}  Source: {config.source_name}",
    ]
    if predictor is not None:
        lines.append(
            f"Prediction: {'ON' if prediction_visible else 'OFF'}  Mode: {prediction_mode}  Horizon: {predictor.horizon}  Model: {predictor.model_label}"
        )
        lines.append(
            f"Step mode: {step_mode}  Controls: arrows/WASD move, Space no-op, C preview mode, P panel, R record, N reset, Q quit"
        )
    else:
        lines.append(f"Prediction: disabled  Step mode: {step_mode}")
        lines.append("Controls: arrows/WASD move, Space no-op, R record, N reset, Q quit")
    lines.append(status_message)
    for index, line in enumerate(lines):
        text = font.render(line, True, (238, 238, 242))
        screen.blit(text, (12, image_height + 10 + index * 22))


def _normalize_prediction_mode(mode: str | None) -> str:
    normalized = (mode or "rollout").strip().lower()
    if normalized not in {"rollout", "counterfactual"}:
        return "rollout"
    return normalized


def _normalize_step_mode(mode: str | None) -> str:
    normalized = (mode or "discrete").strip().lower()
    if normalized not in {"discrete", "continuous"}:
        return "discrete"
    return normalized


def _compose_rollout_panel(predicted_frames: list[np.ndarray], action_name: str) -> np.ndarray:
    labeled_frames = [(f"t+{index + 1}", frame) for index, frame in enumerate(predicted_frames)]
    columns = min(3, max(len(labeled_frames), 1))
    return _compose_tiled_panel(labeled_frames, title=f"Predicted rollout | repeat {action_name}", columns=columns)


def _compose_counterfactual_panel(counterfactuals: list[tuple[str, np.ndarray]]) -> np.ndarray:
    return _compose_tiled_panel(counterfactuals, title="One-step counterfactuals", columns=3)


def _compose_message_panel(message: str) -> np.ndarray:
    canvas = Image.new("RGB", (192, 192), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, 20), fill=(230, 230, 230))
    draw.text((8, 4), "Prediction", fill=(32, 32, 32))
    draw.text((12, 92), message, fill=(48, 48, 48))
    return np.asarray(canvas, dtype=np.uint8)


def _draw_panel_label(screen: Any, font: Any, label: str, x_offset: int) -> None:
    text = font.render(label, True, (24, 24, 24))
    background = pygame.Rect(x_offset + 8, 8, text.get_width() + 12, text.get_height() + 6)
    pygame.draw.rect(screen, (245, 245, 245), background, border_radius=3)
    screen.blit(text, (x_offset + 14, 11))


def _compose_tiled_panel(
    labeled_images: list[tuple[str, np.ndarray]],
    title: str,
    columns: int,
) -> np.ndarray:
    if not labeled_images:
        return _compose_message_panel("No predictions")
    tile_width = labeled_images[0][1].shape[1]
    tile_height = labeled_images[0][1].shape[0]
    header_height = 18
    label_height = 14
    columns = max(columns, 1)
    rows = math.ceil(len(labeled_images) / columns)
    canvas = Image.new(
        "RGB",
        (columns * tile_width, header_height + rows * (tile_height + label_height)),
        (255, 255, 255),
    )
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, header_height), fill=(245, 245, 245))
    draw.text((4, 3), title, fill=(32, 32, 32))
    for index, (label, frame) in enumerate(labeled_images):
        row = index // columns
        column = index % columns
        x = column * tile_width
        y = header_height + row * (tile_height + label_height)
        canvas.paste(Image.fromarray(frame), (x, y))
        draw.text((x + 4, y + tile_height + 1), label, fill=(48, 48, 48))
    return np.asarray(canvas, dtype=np.uint8)


def _save_episode_gif(
    frames: list[np.ndarray],
    actions: list[dict[str, Any]],
    path: str | Path,
    duration_ms: int,
) -> None:
    gif_frames = [
        _annotate_gif_frame(frame, frame_index=index, action_name=_action_name_for_frame(actions, index))
        for index, frame in enumerate(frames)
    ]
    first_frame, *remaining_frames = [frame.convert("P", palette=Image.Palette.ADAPTIVE) for frame in gif_frames]
    first_frame.save(
        path,
        save_all=True,
        append_images=remaining_frames,
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )


def _annotate_gif_frame(frame: np.ndarray, frame_index: int, action_name: str) -> Image.Image:
    image = Image.fromarray(frame)
    header_height = 16
    canvas = Image.new("RGB", (image.width, image.height + header_height), (255, 255, 255))
    canvas.paste(image, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, image.width, header_height), fill=(245, 245, 245))
    draw.text((4, 3), f"Frame {frame_index:02d} | {action_name}", fill=(32, 32, 32))
    return canvas


def _action_name_for_frame(actions: list[dict[str, Any]], frame_index: int) -> str:
    if frame_index == 0:
        return "initial"
    action_index = min(frame_index - 1, len(actions) - 1)
    if action_index < 0:
        return "initial"
    return str(actions[action_index]["action_name"])
