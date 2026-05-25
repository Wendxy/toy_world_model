from __future__ import annotations

import numpy as np

from toy_world_model.envs import ToyBlockWorld


def sample_mixed_action(env: ToyBlockWorld, rng: np.random.Generator) -> int:
    policy_bucket = float(rng.random())
    if policy_bucket < 0.10:
        return 0
    if policy_bucket < 0.30:
        return _action_toward_nearest_block(env)
    return int(rng.integers(1, 5))


def _action_toward_nearest_block(env: ToyBlockWorld) -> int:
    state = env.get_hidden_state()
    agent_x = state["agent"]["x"]
    agent_y = state["agent"]["y"]
    objects = state["objects"]
    if not objects:
        return 0
    nearest = min(objects, key=lambda item: (item["x"] - agent_x) ** 2 + (item["y"] - agent_y) ** 2)
    dx = nearest["x"] - agent_x
    dy = nearest["y"] - agent_y
    if abs(dx) > abs(dy):
        return 4 if dx > 0 else 3
    return 2 if dy > 0 else 1
