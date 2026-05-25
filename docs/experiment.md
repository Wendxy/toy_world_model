# Experiment Plan: Learned Latent World State in a 2D Physics Environment

## 1. Purpose of the experiment

The purpose of this experiment is to test whether a learned latent representation can function as a world state in a toy interactive environment.

The model receives:

```text
current frame x_t
action a_t
```

and must predict:

```text
future frame x_{t+1}
```

Internally, the model must learn:

```text
x_t → z_t
z_t + a_t → z_{t+1}
z_{t+1} → predicted x_{t+1}
```

The experiment tests whether `z_t` behaves like a compact world state.

---

## 2. Experimental hypothesis

The main hypothesis is:

> A latent state trained with reconstruction, action-conditioned prediction, and temporal consistency losses will encode meaningful physical information and support short-horizon simulation in a toy 2D physics environment.

This leads to four measurable sub-hypotheses:

1. **Prediction hypothesis**  
   The model predicts the next frame better than static and pixel-space baselines.

2. **Rollout hypothesis**  
   The model can generate plausible multi-step future frames for short horizons.

3. **Controllability hypothesis**  
   Different actions from the same initial state produce different plausible futures.

4. **Representation hypothesis**  
   Physical state variables can be recovered from the learned latent state using simple probes.

---

## 3. Environment overview

The environment is a procedurally generated 2D physics world.

Recommended implementation:

```text
Pygame for rendering
Pymunk for 2D rigid-body physics
```

Alternative implementations:

```text
PyBullet for 3D or 2.5D simulation
MuJoCo for more advanced rigid-body control
Godot or Unity for visually richer environments
```

For the first implementation, Pygame + Pymunk is recommended because it is simple, controllable, and easy to export images and hidden state.

---

## 4. Environment version A: top-down block pushing

This is the recommended starting environment.

### 4.1 World layout

The environment is a square 2D arena.

Suggested parameters:

```text
canvas size: 64 x 64 RGB
physics world size: normalised [0, 1] x [0, 1]
number of blocks: 2 to 5
number of agents: 1
walls: fixed boundary walls
friction: enabled
rotation: enabled for blocks
```

Objects:

```text
agent/pusher: small circle or square
blocks: rectangles with random size, colour, mass, and orientation
walls: static boundaries
obstacles: optional fixed rectangles
```

### 4.2 Actions

Use discrete actions first.

Example action set:

```text
0: no-op
1: move up
2: move down
3: move left
4: move right
5: push impulse up
6: push impulse down
7: push impulse left
8: push impulse right
```

Simpler action set:

```text
0: no-op
1: up
2: down
3: left
4: right
```

The action can be represented as a one-hot vector.

```text
a_t ∈ R^A
```

where `A` is the number of discrete actions.

### 4.3 Dynamics

At each step:

1. sample or receive action `a_t`,
2. apply force or velocity update to the agent,
3. advance the physics engine by several substeps,
4. render the world to an image,
5. save the hidden simulator state.

Suggested simulation values:

```text
physics substeps per action: 5 to 10
trajectory length: 20 to 50 steps
frame rate: one rendered frame per action step
```

---

## 5. Environment version B: simple Jenga-style side view

This is the stronger but harder environment.

### 5.1 World layout

The environment contains a small tower of rectangular blocks.

Suggested parameters:

```text
canvas size: 64 x 64 or 128 x 128 RGB
gravity: enabled
number of blocks: 6 to 15
block layout: stacked rows
agent: horizontal pusher
```

### 5.2 Actions

Possible actions:

```text
0: no-op
1: push selected block left
2: push selected block right
3: push lower block left
4: push middle block left
5: push upper block left
6: push lower block right
7: push middle block right
8: push upper block right
```

For simplicity, the action can specify only push direction and pusher height.

Continuous action version:

```text
a_t = [force_x, force_y, contact_y]
```

The discrete version is easier for a first implementation.

### 5.3 Why this environment is better but harder

The Jenga-style world is more impressive because it includes:

- gravity,
- instability,
- collapse,
- rotations,
- contact chains,
- delayed consequences.

However, it is harder because small prediction errors can cause large rollout divergence.

Recommendation:

1. start with top-down block pushing,
2. move to Jenga-style physics after the architecture works.

---

## 6. Dataset specification

The dataset should contain trajectories.

Each trajectory contains:

```text
frames: x_0, x_1, ..., x_T
actions: a_0, a_1, ..., a_{T-1}
hidden states: s_0, s_1, ..., s_T
metadata: random seed, environment configuration
```

The model trains on:

```text
x_t, a_t, x_{t+1}
```

The hidden state is used only for evaluation and probing.

---

## 7. Dataset directory structure

Recommended structure:

```text
data/
  block_push_v1/
    train/
      traj_000000/
        frames/
          000.png
          001.png
          002.png
        actions.json
        states.json
        metadata.json
      traj_000001/
        ...
    val/
      traj_000000/
        ...
    test/
      traj_000000/
        ...
```

Alternative compressed structure:

```text
data/
  block_push_v1/
    train.hdf5
    val.hdf5
    test.hdf5
```

HDF5 or Zarr is better for large datasets. Folder-based PNGs are easier for debugging.

---

## 8. Example action file

```json
{
  "actions": [
    {"t": 0, "action_id": 1, "action_name": "up"},
    {"t": 1, "action_id": 4, "action_name": "right"},
    {"t": 2, "action_id": 0, "action_name": "no_op"}
  ]
}
```

For continuous actions:

```json
{
  "actions": [
    {"t": 0, "force_x": 0.0, "force_y": 1.0},
    {"t": 1, "force_x": 1.0, "force_y": 0.0}
  ]
}
```

---

## 9. Example hidden state file

```json
{
  "states": [
    {
      "t": 0,
      "agent": {
        "x": 0.25,
        "y": 0.50,
        "vx": 0.00,
        "vy": 0.00
      },
      "objects": [
        {
          "id": "block_0",
          "type": "rectangle",
          "x": 0.55,
          "y": 0.50,
          "vx": 0.00,
          "vy": 0.00,
          "angle": 0.10,
          "angular_velocity": 0.00,
          "width": 0.12,
          "height": 0.05,
          "in_collision": false
        }
      ]
    }
  ]
}
```

Important: the model should not receive this file during main training.

---

## 10. Dataset generation protocol

### 10.1 Random initialisation

For each trajectory:

1. sample the number of blocks,
2. sample object positions without overlap,
3. sample object sizes,
4. sample object masses,
5. sample object orientations,
6. sample colours or textures,
7. sample agent position,
8. sample action sequence.

### 10.2 Action sampling

Use a mixture of random and targeted actions.

Pure random actions may produce many boring trajectories where nothing happens. Therefore use:

```text
70% random actions
20% actions directed toward nearest object
10% no-op / stability actions
```

For Jenga-style physics:

```text
50% random pushes
30% pushes near structurally important blocks
20% no-op after push to observe collapse
```

### 10.3 Trajectory length

Recommended:

```text
prototype: 1,000 trajectories × 20 steps
standard: 10,000 trajectories × 30 steps
strong: 50,000 trajectories × 50 steps
```

For a one-week project:

```text
train: 8,000 trajectories
validation: 1,000 trajectories
test: 1,000 trajectories
trajectory length: 20 steps
image size: 64 x 64
```

This gives:

```text
200,000 frames total
190,000 transition pairs approximately
```

---

## 11. Train/validation/test split

Use separate random seeds for each split.

Recommended split:

```text
train: 80%
validation: 10%
test: 10%
```

Do not split frames from the same trajectory across train and test. Entire trajectories should belong to one split.

---

## 12. Out-of-distribution test sets

To test generalisation, create additional test sets.

### OOD-1: More blocks

Train on 2–4 blocks. Test on 5–6 blocks.

### OOD-2: New object colours

Train on one colour palette. Test on unseen colours.

### OOD-3: New object sizes

Train on standard sizes. Test on larger or thinner blocks.

### OOD-4: Longer rollouts

Train on 20-step trajectories. Test on 50-step rollouts.

### OOD-5: Hard interactions

Test on trajectories with more collisions, rotations, or tower collapses.

---

## 13. Model variants

### 13.1 Main model

```text
VAE encoder + action-conditioned latent dynamics + decoder renderer
```

### 13.2 Deterministic autoencoder model

Same as main model but without stochastic VAE sampling.

Purpose:

```text
Tests whether stochastic latent regularisation helps.
```

### 13.3 No-action model

Dynamics model receives only latent state:

```text
z_t → z_{t+1}
```

Purpose:

```text
Tests whether action conditioning matters.
```

### 13.4 Pixel-space predictor

CNN model predicts next frame directly:

```text
x_t, a_t → x_{t+1}
```

Purpose:

```text
Tests whether latent-state modelling improves over direct image prediction.
```

### 13.5 Copy-frame baseline

Prediction:

```text
predicted x_{t+1} = x_t
```

Purpose:

```text
Tests whether the model beats a trivial static-world assumption.
```

---

## 14. Training objectives

The main model should be trained with multiple losses.

### 14.1 Reconstruction loss

The VAE reconstructs the current frame:

```text
x_t → z_t → reconstructed x_t
```

Loss:

```text
L_recon = ||x_t - reconstructed x_t||_1
```

or:

```text
L_recon = binary_cross_entropy(x_t, reconstructed x_t)
```

For simple rendered images, L1 is usually a good starting point.

### 14.2 KL loss

The VAE latent distribution is regularised:

```text
L_KL = KL(q(z_t | x_t) || N(0, I))
```

Use a beta coefficient:

```text
L_VAE = L_recon + beta * L_KL
```

Recommended beta:

```text
start: beta = 0.001 to 0.01
later: beta annealing from 0 to 0.01
```

### 14.3 Latent dynamics loss

Encode the next frame:

```text
z_{t+1}^{enc} = encoder(x_{t+1})
```

Predict the next latent:

```text
z_{t+1}^{pred} = dynamics(z_t, a_t)
```

Loss:

```text
L_latent = ||z_{t+1}^{pred} - stopgrad(z_{t+1}^{enc})||_2^2
```

The stop-gradient prevents the encoder from moving too freely to satisfy the dynamics model.

### 14.4 Future-frame prediction loss

Decode the predicted latent:

```text
predicted x_{t+1} = decoder(z_{t+1}^{pred})
```

Loss:

```text
L_pred = ||x_{t+1} - predicted x_{t+1}||_1
```

### 14.5 Multi-step rollout loss

For longer rollouts:

```text
z_{t+1}^{pred} = dynamics(z_t, a_t)
z_{t+2}^{pred} = dynamics(z_{t+1}^{pred}, a_{t+1})
...
```

Decode each predicted latent and compare with true frames.

Loss:

```text
L_rollout = sum_{k=1}^{K} gamma^{k-1} ||x_{t+k} - predicted x_{t+k}||_1
```

Recommended:

```text
K = 3 to 5 initially
gamma = 0.8 to 1.0
```

### 14.6 Total loss

```text
L_total =
  lambda_recon   * L_recon
+ lambda_KL      * L_KL
+ lambda_latent  * L_latent
+ lambda_pred    * L_pred
+ lambda_rollout * L_rollout
```

Starting weights:

```text
lambda_recon = 1.0
lambda_KL = 0.001
lambda_latent = 1.0
lambda_pred = 1.0
lambda_rollout = 0.5
```

---

## 15. Training schedule

A stable training schedule is important.

### Stage 1: train the VAE

Train encoder and decoder on single frames.

Goal:

```text
learn useful visual compression and reconstruction
```

Input:

```text
x_t
```

Loss:

```text
L_recon + beta * L_KL
```

### Stage 2: train one-step dynamics

Freeze or partially freeze the encoder and train dynamics.

Input:

```text
x_t, a_t, x_{t+1}
```

Loss:

```text
L_latent + L_pred
```

### Stage 3: joint fine-tuning

Train encoder, dynamics, and decoder together.

Loss:

```text
L_total
```

### Stage 4: multi-step rollout training

Train with rollout length `K > 1`.

Start with:

```text
K = 2
```

Then increase:

```text
K = 3, 5, 10
```

This curriculum helps prevent early rollout collapse.

---

## 16. Evaluation metrics

### 16.1 One-step prediction metrics

Use:

```text
MSE
MAE
SSIM
PSNR
```

Report separately for:

```text
all pixels
object pixels only
background pixels only
```

Object-only metrics are useful because most pixels may be static background.

### 16.2 Multi-step rollout metrics

For rollout horizons:

```text
1, 3, 5, 10, 20 steps
```

Report:

```text
MSE@k
SSIM@k
object-position error@k
collision prediction accuracy@k
```

The key result is how quickly error grows with horizon length.

### 16.3 Latent probing metrics

Train linear or shallow MLP probes from latent state to hidden variables.

Probe targets:

```text
agent x, y
object x, y
object velocity vx, vy
object angle
object angular velocity
collision flag
stability/collapse flag for Jenga version
```

Metrics:

```text
R^2 for continuous variables
mean absolute error for positions and velocities
classification accuracy for collision flags
F1 score for rare collision/collapse events
```

Important: probes should be trained after the world model is trained. Probe training should not update the world model.

### 16.4 Controllability metrics

Given the same frame `x_t`, generate predictions under multiple actions:

```text
predicted x_{t+1}^{up}
predicted x_{t+1}^{down}
predicted x_{t+1}^{left}
predicted x_{t+1}^{right}
predicted x_{t+1}^{no-op}
```

Evaluate:

```text
action sensitivity: predictions should change when actions change
physical direction accuracy: predicted movement should match action direction
no-op stability: no-op should produce minimal unnecessary motion
```

### 16.5 Qualitative evaluation

Save visual grids:

```text
current frame
true next frame
predicted next frame
absolute error heatmap
```

For rollouts:

```text
row 1: ground truth sequence
row 2: predicted sequence
row 3: error sequence
```

Qualitative rollout videos are essential for demonstrating world-model behaviour.

---

## 17. Experiment matrix

### Experiment 0: dataset sanity check

Goal:

```text
Verify that generated trajectories contain real interactions.
```

Checks:

- objects move,
- collisions occur,
- actions affect the world,
- hidden states are saved correctly,
- frame-state alignment is correct.

### Experiment 1: VAE reconstruction

Goal:

```text
Check whether the encoder/decoder can represent frames.
```

Metrics:

- reconstruction loss,
- visual samples,
- latent interpolation.

### Experiment 2: one-step prediction

Goal:

```text
Check whether the model predicts x_{t+1} from x_t and a_t.
```

Compare:

- copy-frame baseline,
- pixel predictor,
- VAE dynamics model.

### Experiment 3: multi-step rollout

Goal:

```text
Check whether the model can simulate multiple future steps.
```

Horizons:

```text
1, 3, 5, 10, 20
```

### Experiment 4: action counterfactuals

Goal:

```text
Check whether the model reacts differently to different actions.
```

Method:

- choose the same initial frame,
- apply different action sequences,
- visualise predicted futures.

### Experiment 5: latent probing

Goal:

```text
Check whether z_t contains physical state information.
```

Train probes for:

- position,
- velocity,
- angle,
- collision.

### Experiment 6: ablation study

Goal:

```text
Identify which components matter.
```

Ablations:

- no action input,
- no KL loss,
- no latent dynamics loss,
- no rollout loss,
- deterministic AE instead of VAE,
- smaller latent dimension.

### Experiment 7: OOD generalisation

Goal:

```text
Test whether the learned state generalises beyond training conditions.
```

OOD settings:

- more blocks,
- new colours,
- longer trajectories,
- harder collisions.

### Experiment 8: Jenga-style transfer

Goal:

```text
Test whether the same architecture works on side-view stability dynamics.
```

This is optional and should be attempted after top-down block pushing works.

---

## 18. Expected results

Expected successful behaviour:

- good one-step frame prediction,
- plausible 3–5 step rollouts,
- degraded but still meaningful 10-step rollouts,
- latent probes recover positions well,
- velocity and collision are harder but partially recoverable,
- no-action ablation performs worse in moving scenes,
- rollout loss improves temporal stability.

Expected failure modes:

- blurry predictions,
- objects slowly disappear,
- collisions are missed,
- long rollouts drift,
- latent state encodes appearance but not velocity,
- model ignores action when actions are weak or dataset is imbalanced,
- VAE posterior collapse if KL is too strong.

---

## 19. Key implementation details

### 19.1 Normalisation

Images:

```text
convert RGB to float32
scale to [0, 1]
shape: [B, C, H, W]
```

Actions:

```text
discrete actions → one-hot vector
continuous actions → normalised to [-1, 1]
```

Hidden states:

```text
normalise positions to [0, 1]
normalise velocities by max expected speed
represent angle as sin(angle), cos(angle)
```

Angle should not be represented as raw radians for probing because of wrap-around discontinuity.

### 19.2 Object masks

Optional but useful:

- render object masks alongside RGB frames,
- use masks only for evaluation,
- compute object-only pixel metrics.

### 19.3 Collision labels

Collision labels can be computed from the physics engine.

For each object:

```text
in_collision = true if object has contact points at timestep t
```

For scene-level labels:

```text
any_collision = OR over all object collision states
```

### 19.4 Jenga stability labels

For Jenga version:

```text
collapsed = true if tower height falls below threshold
unstable = true if block velocities exceed threshold after action
```

---

## 20. Recommended hyperparameters

Starting configuration:

```text
image size: 64 x 64
latent dimension: 64 or 128
action dimension: 5 or 9
batch size: 64
optimizer: AdamW
learning rate: 1e-4 to 3e-4
weight decay: 1e-4
training epochs: 50 to 150
rollout length during training: start 1, increase to 5
```

VAE:

```text
beta_KL: 0.001 to 0.01
KL warmup: 10 to 30 epochs
```

Dynamics:

```text
MLP hidden size: 256
GRU hidden size: 256
Transformer layers: 2 to 4 if used later
```

---

## 21. Reporting format

The final report should include:

1. dataset description,
2. environment screenshots,
3. architecture diagram,
4. training objective equations,
5. one-step prediction table,
6. rollout degradation plot,
7. latent probing table,
8. ablation table,
9. qualitative rollout examples,
10. limitations and future work.

---

## 22. Minimum viable experiment

If time is limited, implement only this:

```text
Environment: top-down block pushing
Frames: 64 x 64 RGB
Dataset: 1,000 to 5,000 trajectories
Model: VAE + MLP dynamics + decoder
Metrics: MSE, SSIM, rollout visualisation, position probe
Baselines: copy-frame and no-action model
```

This is enough to demonstrate the core idea.

---

## 23. Strong final experiment

The strongest version is:

```text
Environment: top-down block pushing + side-view Jenga subset
Dataset: 10,000+ trajectories
Model: VAE + GRU dynamics + rollout training
Evaluation: one-step, multi-step, probing, controllability, OOD tests
Optional: multi-view rendering from same latent state
```

This would make the project look like a serious small-scale world-model investigation rather than a simple autoencoder demo.
