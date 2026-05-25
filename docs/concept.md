# Concept: Toy Agora-Style World Model with a Learned Latent World State

## 1. Project title

**Learning a Latent World State for Toy Interactive Simulation**

Alternative title:

**Replacing Explicit World State with Learned Latent State in a Toy Agora-Style World Model**

---

## 2. Core idea

This project builds a small world model inspired by an Agora-style architecture, where a system contains:

1. an **initial seed**,
2. a **world state**,
3. a **simulation model** that updates the world over time,
4. a **rendering model** that turns the world state into visual observations,
5. a **display/output** that shows the predicted frame.

The key modification is that the world state is **not manually defined**. Instead of using a fixed symbolic state such as object coordinates, velocities, angles, and collision flags, the project learns a compact latent world state directly from images and actions.

The central hypothesis is:

> A learned latent representation can approximate the role of an explicit world state in a toy interactive environment, provided it is trained for reconstruction, action-conditioned prediction, and temporal consistency.

In simple terms, the model receives rendered frames of a 2D physics environment and the actions applied to it. It must learn an internal representation that is useful for predicting what happens next.

---

## 3. Motivation

Many game engines and simulators maintain an explicit internal world state. For example, a physics engine may store:

- object positions,
- velocities,
- rotations,
- angular velocities,
- collision status,
- object identities,
- constraints,
- contact forces,
- camera pose.

A rendering system then converts this state into images.

This explicit-state design is powerful because it gives direct control and interpretability. However, it also requires the system designer to know in advance what the relevant state variables are. This becomes difficult in complex environments, where the true state may involve many hidden factors.

A learned world model asks a different question:

> Can the model infer a useful internal state from observations alone?

For a toy environment, this means the model should learn from pixels and actions rather than being handed the simulator state. If successful, the latent state should behave like a compressed internal world state.

---

## 4. Main research question

The main research question is:

> Can a learned latent state replace a fixed explicit world-state module in a toy interactive world model?

This can be broken into four smaller questions:

1. **Predictiveness**  
   Does the learned state contain enough information to predict the next frame?

2. **Controllability**  
   Does changing the action produce different and physically plausible future states?

3. **Temporal consistency**  
   Can the model roll forward for multiple steps without immediately collapsing or drifting?

4. **State meaningfulness**  
   Does the latent state encode meaningful physical variables such as object position, velocity, orientation, and collision state?

---

## 5. What the project is trying to prove

The project is not trying to prove that a small toy model can solve full real-world simulation.

The project is trying to provide evidence for a narrower claim:

> In a controlled 2D physics environment, a learned latent state can function as a compact substitute for an explicit world state for prediction, simulation, and rendering.

A successful result would show that:

- the latent state is not merely a visual compression,
- the latent state supports action-conditioned dynamics,
- the latent state can be decoded into future observations,
- the latent space contains recoverable physical structure,
- the system can perform short imagined rollouts.

---

## 6. What the project does not claim

This project does **not** claim that:

- the model understands physics in a human-like way,
- the model generalises to all physical systems,
- a VAE latent is always better than explicit state,
- explicit state modules are unnecessary in real systems,
- the model can replace a real physics engine,
- the learned state is perfectly disentangled or symbolic.

The honest claim is more limited:

> A learned latent state can approximate explicit world-state behaviour under controlled toy conditions.

---

## 7. Proposed environment

The environment is a **2D block-pushing / simple Jenga-style physics environment**.

The environment contains:

- a small number of rectangular blocks,
- one controllable agent or pusher,
- simple gravity or top-down friction depending on the version,
- collisions between objects,
- object rotations,
- random initial configurations,
- discrete or continuous actions.

The environment should be visually simple but dynamically non-trivial.

A good starting version is a top-down block-pushing world:

- canvas size: `64 x 64` or `128 x 128`,
- agent: circular or square pusher,
- objects: 2–5 rectangular blocks,
- actions: move up, down, left, right, no-op, push impulse,
- physics: collision, friction, object displacement, optional rotation.

A stronger version is a side-view simple Jenga environment:

- stacked rectangular blocks,
- gravity,
- a pusher applies force to selected blocks,
- blocks can slide, rotate, fall, or collide,
- model must predict stability and collapse.

The top-down version is easier. The side-view Jenga version is more impressive but harder.

---

## 8. Dataset concept

The dataset is a **trajectory dataset**, not a static image dataset.

Each trajectory contains a sequence of observations and actions:

```text
trajectory_i/
  frame_000.png
  action_000.json
  frame_001.png
  action_001.json
  frame_002.png
  ...
  state_000.json     # hidden label, not used for world-model training
  state_001.json
  state_002.json
```

The model trains on:

```text
frame_t, action_t, frame_{t+1}
```

The hidden simulator state is saved only for evaluation.

The hidden state may include:

```json
{
  "objects": [
    {
      "id": "block_0",
      "x": 0.42,
      "y": 0.61,
      "vx": 0.03,
      "vy": -0.01,
      "angle": 1.20,
      "angular_velocity": 0.10,
      "in_collision": true
    }
  ],
  "agent": {
    "x": 0.20,
    "y": 0.30,
    "vx": 0.01,
    "vy": 0.00
  }
}
```

This hidden state is important because it allows evaluation of whether the latent representation has learned meaningful physical information.

---

## 9. Model concept

The proposed model has three main modules:

```text
Observation Encoder / VAE Encoder
        ↓
Learned Latent World State
        ↓
Action-Conditioned Dynamics Model
        ↓
Predicted Latent World State
        ↓
Decoder / Rendering Model
        ↓
Predicted Future Frame
```

More formally:

```text
x_t → encoder → z_t
z_t, a_t → dynamics → z_{t+1}
z_{t+1} → decoder → predicted x_{t+1}
```

Where:

- `x_t` is the current image frame,
- `a_t` is the action,
- `z_t` is the learned latent world state,
- `z_{t+1}` is the predicted next latent state,
- `predicted x_{t+1}` is the rendered next frame.

The VAE encoder learns to compress the frame into a latent distribution. The dynamics model learns how actions change that latent state. The decoder acts as a renderer.

---

## 10. Why not use a plain VAE only?

A plain VAE learns:

```text
frame → latent → reconstructed frame
```

This only proves that the model can compress and reconstruct images.

A world model needs more than compression. It needs:

```text
current state + action → future state
```

Therefore, the project should not use a standalone VAE as the full world model. The VAE should be only the state encoder and renderer. The actual world-model property comes from the action-conditioned dynamics model.

The minimum viable architecture is:

```text
VAE encoder + latent dynamics model + VAE decoder
```

---

## 11. Key conceptual contribution

The conceptual contribution is the replacement of an explicit state buffer with a learned latent state.

A traditional simulator might use:

```text
world_state = {
  object_positions,
  velocities,
  angles,
  collision_flags
}
```

This project instead uses:

```text
world_state = z_t
```

where `z_t` is learned from visual observations.

The model is not told what position, velocity, or collision means. It must infer useful structure because this structure is necessary for prediction.

---

## 12. Evaluation concept

The learned world state should be evaluated from multiple angles.

### 12.1 Next-frame prediction

The simplest test is whether the model predicts the next frame accurately:

```text
frame_t + action_t → predicted frame_{t+1}
```

Metrics:

- mean squared error,
- mean absolute error,
- SSIM,
- perceptual similarity if needed.

### 12.2 Multi-step rollout quality

The stronger test is whether the model can roll forward multiple steps:

```text
z_t → z_{t+1} → z_{t+2} → z_{t+3} → ...
```

This evaluates whether the learned simulation model remains stable over time.

### 12.3 Latent probing

A linear probe can be trained to predict hidden simulator variables from the learned latent state:

```text
z_t → object position
z_t → velocity
z_t → angle
z_t → collision flag
```

If a simple linear model can recover these variables, it suggests that the latent state contains meaningful physical information.

### 12.4 Action controllability

The same initial frame can be paired with different actions:

```text
action = left  → predicted object moves left
action = right → predicted object moves right
action = no-op → predicted object remains stable
```

This tests whether the model responds correctly to action changes.

---

## 13. Main success criteria

The project is successful if:

1. the model reconstructs current frames with reasonable quality,
2. the model predicts next frames better than a simple baseline,
3. multi-step rollouts remain visually plausible for several steps,
4. different actions produce different plausible futures,
5. linear probes can recover physical state variables from the latent state,
6. ablations show that action conditioning and temporal losses matter.

---

## 14. Baseline comparisons

The project should compare against simple baselines:

### Baseline 1: Copy-current-frame baseline

Prediction:

```text
predicted frame_{t+1} = frame_t
```

This tests whether the model learns anything beyond assuming the world is static.

### Baseline 2: Autoencoder without dynamics

The model reconstructs frames but does not learn action-conditioned future prediction.

### Baseline 3: Deterministic latent autoencoder with dynamics

This removes the VAE stochastic latent and uses a deterministic bottleneck.

### Baseline 4: Pixel-space predictor

A CNN predicts the next frame directly from the current frame and action.

The learned latent model should outperform these baselines in rollout stability and latent interpretability.

---

## 15. Possible ablations

Useful ablations include:

1. **No action input**  
   Tests whether actions are necessary.

2. **No latent consistency loss**  
   Tests whether predicted latents align with encoded next-frame latents.

3. **No KL regularisation**  
   Tests whether the VAE structure matters.

4. **No multi-step rollout loss**  
   Tests whether the model can remain stable beyond one step.

5. **Small latent dimension vs large latent dimension**  
   Tests compression and state capacity.

6. **MLP dynamics vs GRU dynamics vs Transformer dynamics**  
   Tests how much temporal memory is needed.

---

## 16. Why this is a good toy world-model project

This project is valuable because it is small but still tests the key ingredients of world modelling:

- latent state learning,
- action-conditioned transition prediction,
- rendering from internal state,
- temporal rollout,
- state interpretability,
- controllable imagination.

It is also experimentally clean because the environment can provide hidden ground-truth state for evaluation while the model is trained only from pixels and actions.

This makes it much stronger than training on random videos, where actions and true states are unknown.

---

## 17. Recommended scope

The recommended scope is:

### Minimum version

- top-down 2D block-pushing environment,
- 64x64 RGB frames,
- 1 agent and 2–4 blocks,
- discrete actions,
- VAE encoder/decoder,
- MLP or GRU latent dynamics,
- next-frame prediction,
- linear probing.

### Strong version

- side-view Jenga-style environment,
- gravity and collapse dynamics,
- action-conditioned pushing,
- multi-step rollouts,
- latent probing for stability and collision state,
- ablation experiments.

### Very strong version

- multi-view rendering from the same latent state,
- camera-conditioned decoder,
- one latent state renders top view and side view,
- tests whether the latent state behaves like a shared world state.

---

## 18. Final one-paragraph project description

This project investigates whether an explicit hand-designed world-state module can be replaced by a learned latent state in a toy interactive world model. A procedurally generated 2D physics environment is used to produce trajectories of image observations, actions, and hidden simulator states. The model is trained only on frames and actions. A VAE-style encoder maps observations into a compact latent state, an action-conditioned dynamics model predicts the next latent state, and a decoder renders the predicted state back into an image. The learned state is evaluated through next-frame prediction, multi-step rollout quality, action controllability, and linear probing against hidden physical variables such as position, velocity, orientation, and collision status. The goal is to show that learned latent variables can approximate the role of an explicit world state in a controlled toy setting.
