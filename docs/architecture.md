# Architecture: Learned Latent World Model for 2D Block Pushing / Toy Jenga Physics

## 1. Architecture summary

The architecture is a toy world model with three core modules:

1. **State Encoder**  
   Encodes the current image observation into a learned latent state.

2. **Action-Conditioned Dynamics Model**  
   Predicts how the latent state changes after an action.

3. **Renderer / Decoder**  
   Converts the predicted latent state back into an image.

The basic flow is:

```text
x_t ──> Encoder ──> z_t ──> Dynamics(z_t, a_t) ──> z_{t+1}^{pred} ──> Decoder ──> x_{t+1}^{pred}
```

Where:

```text
x_t              current frame
z_t              learned latent world state
a_t              action
z_{t+1}^{pred}   predicted next latent state
x_{t+1}^{pred}   predicted next frame
```

---

## 2. High-level diagram

```text
                         ┌─────────────────────┐
                         │     Current Frame    │
                         │        x_t           │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │    State Encoder     │
                         │   CNN / VAE Encoder  │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Learned World State  │
                         │        z_t           │
                         └──────────┬──────────┘
                                    │
                      action a_t ───┤
                                    ▼
                         ┌─────────────────────┐
                         │ Action-Conditioned   │
                         │   Dynamics Model     │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Predicted Next State │
                         │   z_{t+1}^{pred}     │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Renderer / Decoder   │
                         │   VAE Decoder        │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Predicted Next Frame │
                         │   x_{t+1}^{pred}     │
                         └─────────────────────┘
```

---

## 3. Mathematical formulation

Given an observation frame `x_t` and an action `a_t`, the model learns:

```text
q_phi(z_t | x_t)
```

This is the encoder distribution.

For a VAE:

```text
mu_t, logvar_t = Encoder(x_t)
z_t = mu_t + epsilon * exp(0.5 * logvar_t)
epsilon ~ N(0, I)
```

The dynamics model predicts:

```text
z_{t+1}^{pred} = f_theta(z_t, a_t)
```

The decoder renders:

```text
x_{t+1}^{pred} = Decoder(z_{t+1}^{pred})
```

The next frame can also be encoded to produce a target latent:

```text
z_{t+1}^{enc} = Encoder(x_{t+1})
```

This allows latent consistency training:

```text
z_{t+1}^{pred} ≈ z_{t+1}^{enc}
```

---

## 4. Input and output shapes

Recommended starting setup:

```text
image size: 64 x 64
greyscale or RGB: RGB recommended
image tensor: [B, 3, 64, 64]
action type: discrete
action tensor: [B, A]
latent dimension: 64 or 128
```

Example with 9 discrete actions:

```text
x_t:      [B, 3, 64, 64]
a_t:      [B, 9]
z_t:      [B, 128]
z_pred:   [B, 128]
x_pred:   [B, 3, 64, 64]
```

For sequence training:

```text
frames:   [B, T, 3, 64, 64]
actions:  [B, T-1, A]
latents:  [B, T, D]
```

Where:

```text
B = batch size
T = trajectory length
A = number of actions
D = latent dimension
```

---

## 5. Module 1: State Encoder

### 5.1 Role

The state encoder maps a rendered frame into a compact latent representation.

```text
Encoder: x_t → z_t
```

The encoder is responsible for compressing visual information into a form that is useful for prediction.

It should ideally encode:

- object locations,
- object orientations,
- rough velocities if inferable from context,
- agent position,
- spatial relationships,
- collision-relevant information.

However, with a single frame, true velocity is partially hidden. For better velocity inference, a frame stack or recurrent state can be used.

---

### 5.2 CNN VAE encoder design

Recommended encoder:

```text
Input: [B, 3, 64, 64]

Conv2D(3, 32, kernel=4, stride=2, padding=1)   → [B, 32, 32, 32]
ReLU
Conv2D(32, 64, kernel=4, stride=2, padding=1)  → [B, 64, 16, 16]
ReLU
Conv2D(64, 128, kernel=4, stride=2, padding=1) → [B, 128, 8, 8]
ReLU
Conv2D(128, 256, kernel=4, stride=2, padding=1)→ [B, 256, 4, 4]
ReLU
Flatten                                             → [B, 4096]
Linear(4096, 512)
ReLU
Linear(512, latent_dim) → mu
Linear(512, latent_dim) → logvar
```

Then:

```text
z = mu + std * epsilon
std = exp(0.5 * logvar)
epsilon ~ N(0, I)
```

Recommended latent dimensions:

```text
small: 32
standard: 64
strong: 128
large: 256
```

Start with 64 or 128.

---

### 5.3 Deterministic encoder alternative

A deterministic encoder removes the VAE distribution:

```text
z_t = Encoder(x_t)
```

This is easier to train and can be used as a baseline.

Trade-off:

```text
VAE: smoother latent space, regularised, more generative
AE: sharper reconstruction, easier dynamics, less probabilistic
```

Recommended approach:

1. implement deterministic autoencoder first,
2. then add VAE sampling and KL regularisation.

---

## 6. Module 2: Latent World State

### 6.1 What the latent state represents

The latent state `z_t` is the learned replacement for an explicit simulator state.

An explicit simulator state might contain:

```text
object positions
object velocities
object angles
angular velocities
collision flags
agent position
```

The learned world model instead uses:

```text
z_t ∈ R^D
```

The model is never directly told what each dimension means. It is trained so that the latent contains whatever information is useful for reconstruction and prediction.

---

### 6.2 Single-frame latent limitation

A single image may not contain velocity information. For example, one frame of a moving block may show its position but not its speed.

There are three ways to handle this:

### Option A: frame stacking

Input multiple recent frames:

```text
[x_{t-2}, x_{t-1}, x_t] → z_t
```

This gives the encoder motion information.

Shape:

```text
[B, 9, 64, 64]
```

for 3 RGB frames.

### Option B: recurrent deterministic state

Maintain a recurrent hidden state:

```text
h_t = GRU(h_{t-1}, concat(z_t, a_{t-1}))
```

Then use:

```text
state_t = concat(h_t, z_t)
```

### Option C: RSSM-style state

Use a Dreamer-like recurrent state-space model:

```text
h_t = deterministic memory
z_t = stochastic latent
state_t = [h_t, z_t]
```

For this project, Option B is a good balance.

---

## 7. Module 3: Action-Conditioned Dynamics Model

### 7.1 Role

The dynamics model predicts the next latent state from the current latent state and action.

```text
Dynamics: z_t, a_t → z_{t+1}^{pred}
```

This is the core simulation model.

Without this module, the system is only an autoencoder. The dynamics model is what makes it a world model.

---

### 7.2 MLP dynamics model

Simple starting version:

```text
Input: concat(z_t, a_t) → [B, D + A]

Linear(D + A, 256)
ReLU
Linear(256, 256)
ReLU
Linear(256, D)
```

Use residual prediction:

```text
delta_z = MLP(concat(z_t, a_t))
z_{t+1}^{pred} = z_t + delta_z
```

Residual dynamics is recommended because many physical transitions are small between adjacent frames.

---

### 7.3 GRU dynamics model

A stronger version uses a recurrent model:

```text
h_{t+1} = GRUCell(concat(z_t, a_t), h_t)
z_{t+1}^{pred} = Linear(h_{t+1})
```

This helps because the model can store velocity and temporal context.

Recommended GRU configuration:

```text
input size: D + A
hidden size: 256
number of layers: 1 or 2
```

The GRU version is better for rollout stability.

---

### 7.4 Transformer dynamics model

For longer context, use a Transformer over latent-action tokens.

Input sequence:

```text
[z_0, a_0, z_1, a_1, ..., z_t, a_t]
```

Output:

```text
z_{t+1}^{pred}
```

This is more complex and should be treated as an extension.

Recommended only after MLP/GRU versions work.

---

## 8. Module 4: Renderer / Decoder

### 8.1 Role

The decoder converts a latent state into an image.

```text
Decoder: z_t → x_t
```

In this project, the decoder plays the role of the rendering model.

For prediction:

```text
Decoder(z_{t+1}^{pred}) → x_{t+1}^{pred}
```

---

### 8.2 Decoder design

Recommended decoder:

```text
Input: z [B, D]

Linear(D, 512)
ReLU
Linear(512, 4096)
ReLU
Reshape → [B, 256, 4, 4]

ConvTranspose2D(256, 128, kernel=4, stride=2, padding=1) → [B, 128, 8, 8]
ReLU
ConvTranspose2D(128, 64, kernel=4, stride=2, padding=1)  → [B, 64, 16, 16]
ReLU
ConvTranspose2D(64, 32, kernel=4, stride=2, padding=1)   → [B, 32, 32, 32]
ReLU
ConvTranspose2D(32, 3, kernel=4, stride=2, padding=1)     → [B, 3, 64, 64]
Sigmoid
```

Use `Sigmoid` if images are scaled to `[0, 1]`.

---

### 8.3 Renderer limitations

A decoder from a single vector may produce blurry outputs. If this happens, consider:

- larger latent dimension,
- spatial latent maps instead of vector latent,
- skip connections,
- ConvLSTM dynamics,
- VQ-VAE tokens,
- diffusion decoder as a later extension.

For this project, a simple decoder is enough for the first version.

---

## 9. Optional multi-view renderer

A stronger Agora-style architecture uses one latent state to render multiple views.

The decoder becomes camera-conditioned:

```text
Decoder(z_t, c) → x_t^c
```

Where `c` is a camera/view identifier.

Example:

```text
c = top_view
c = side_view
c = angled_view
```

Architecture:

```text
camera_embedding = Embedding(camera_id)
render_input = concat(z_t, camera_embedding)
x_view = Decoder(render_input)
```

This tests whether the learned latent state behaves like a shared world representation.

Multi-view dataset format:

```text
timestep t:
  top_view.png
  side_view.png
  action_t
  hidden_state.json
```

Training loss:

```text
L_multiview = sum_c ||x_t^c - Decoder(z_t, c)||_1
```

This is optional but highly valuable.

---

## 10. Loss functions

### 10.1 Reconstruction loss

Reconstruct current frame from encoded latent:

```text
x_t_recon = Decoder(z_t)
```

Loss:

```text
L_recon = ||x_t - x_t_recon||_1
```

Use L1 as the default because it often gives sharper results than MSE.

---

### 10.2 KL regularisation

For VAE:

```text
L_KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
```

Use beta weighting:

```text
L_KL_weighted = beta * L_KL
```

Start with small beta:

```text
beta = 0.001
```

Too much KL can cause posterior collapse.

---

### 10.3 Latent consistency loss

Encode the true next frame:

```text
z_{t+1}^{enc} = Encoder(x_{t+1})
```

Predict next latent:

```text
z_{t+1}^{pred} = Dynamics(z_t, a_t)
```

Loss:

```text
L_latent = ||z_{t+1}^{pred} - stopgrad(z_{t+1}^{enc})||_2^2
```

This makes dynamics prediction align with the encoder's representation space.

---

### 10.4 Future prediction loss

Decode predicted next latent:

```text
x_{t+1}^{pred} = Decoder(z_{t+1}^{pred})
```

Loss:

```text
L_pred = ||x_{t+1} - x_{t+1}^{pred}||_1
```

This directly trains the model to predict future observations.

---

### 10.5 Multi-step rollout loss

For horizon `K`:

```text
z_{t+1}^{pred} = Dynamics(z_t, a_t)
z_{t+2}^{pred} = Dynamics(z_{t+1}^{pred}, a_{t+1})
z_{t+3}^{pred} = Dynamics(z_{t+2}^{pred}, a_{t+2})
...
```

Decode every predicted latent:

```text
x_{t+k}^{pred} = Decoder(z_{t+k}^{pred})
```

Loss:

```text
L_rollout = Σ_{k=1}^{K} γ^{k-1} ||x_{t+k} - x_{t+k}^{pred}||_1
```

Recommended:

```text
K = 3 initially
γ = 0.9
```

---

### 10.6 Optional auxiliary losses

Auxiliary losses can help but should not be used in the main claim unless clearly marked as supervised.

Possible auxiliary heads:

```text
collision prediction head
reward prediction head
object mask prediction head
stability prediction head
```

Example:

```text
collision_logits = CollisionHead(z_t)
L_collision = BCE(collision_logits, collision_label)
```

Important:

If hidden simulator state is used as a training target, the model is no longer purely learning state from frames and actions. This can be a useful ablation but should not be the main result.

---

### 10.7 Total objective

Main loss:

```text
L_total =
  λ_recon   L_recon
+ λ_KL      L_KL
+ λ_latent  L_latent
+ λ_pred    L_pred
+ λ_rollout L_rollout
```

Recommended starting values:

```text
λ_recon   = 1.0
λ_KL      = 0.001
λ_latent  = 1.0
λ_pred    = 1.0
λ_rollout = 0.5
```

If training is unstable, reduce rollout length and train one-step prediction first.

---

## 11. Training pipeline

### 11.1 Stage 1: VAE pretraining

Train:

```text
Encoder + Decoder
```

Input:

```text
x_t
```

Output:

```text
x_t_recon
```

Loss:

```text
L_recon + λ_KL L_KL
```

Purpose:

```text
Learn a useful latent image representation before dynamics training.
```

---

### 11.2 Stage 2: one-step dynamics training

Train:

```text
Dynamics model
```

Optionally freeze encoder and decoder for the first few epochs.

Input:

```text
x_t, a_t, x_{t+1}
```

Output:

```text
z_{t+1}^{pred}
x_{t+1}^{pred}
```

Loss:

```text
L_latent + L_pred
```

---

### 11.3 Stage 3: joint fine-tuning

Train all modules together:

```text
Encoder + Dynamics + Decoder
```

Loss:

```text
L_total
```

Use a lower learning rate than Stage 1.

---

### 11.4 Stage 4: rollout training

Train with multiple future steps.

Start:

```text
K = 2
```

Then increase:

```text
K = 3, 5, 10
```

This teaches the model to remain stable when using its own predicted latents as inputs.

---

## 12. Inference and rollout

At inference time, the model receives an initial frame and a planned action sequence.

Input:

```text
x_0
a_0, a_1, ..., a_{K-1}
```

Algorithm:

```text
z_0 = Encoder(x_0)

for t in 0 to K-1:
    z_{t+1} = Dynamics(z_t, a_t)
    x_{t+1} = Decoder(z_{t+1})
    save x_{t+1}
```

This produces an imagined rollout.

---

## 13. Pseudocode

### 13.1 One-step training

```python
x_t, a_t, x_next = batch

mu, logvar = encoder(x_t)
z_t = reparameterize(mu, logvar)

x_recon = decoder(z_t)

with torch.no_grad():
    mu_next, logvar_next = encoder(x_next)
    z_next_target = mu_next

z_next_pred = dynamics(z_t, a_t)
x_next_pred = decoder(z_next_pred)

loss_recon = l1(x_recon, x_t)
loss_kl = kl_divergence(mu, logvar)
loss_latent = mse(z_next_pred, z_next_target)
loss_pred = l1(x_next_pred, x_next)

loss = (
    lambda_recon * loss_recon +
    lambda_kl * loss_kl +
    lambda_latent * loss_latent +
    lambda_pred * loss_pred
)

loss.backward()
optimizer.step()
```

### 13.2 Multi-step rollout training

```python
frames, actions = batch

z = encoder.sample(frames[:, 0])
loss_rollout = 0

for k in range(K):
    z = dynamics(z, actions[:, k])
    x_pred = decoder(z)
    x_true = frames[:, k + 1]
    loss_rollout += gamma**k * l1(x_pred, x_true)

loss_rollout.backward()
optimizer.step()
```

---

## 14. Model class structure

Recommended code organisation:

```text
models/
  encoder.py
  decoder.py
  dynamics.py
  world_model.py
  probes.py

data/
  dataset.py
  generate_block_push.py
  generate_jenga.py

training/
  train_vae.py
  train_dynamics.py
  train_world_model.py
  train_probe.py

evaluation/
  eval_prediction.py
  eval_rollout.py
  eval_probe.py
  eval_counterfactual.py
  visualise_rollout.py
```

World model wrapper:

```python
class WorldModel(nn.Module):
    def __init__(self, encoder, dynamics, decoder):
        super().__init__()
        self.encoder = encoder
        self.dynamics = dynamics
        self.decoder = decoder

    def encode(self, x):
        return self.encoder(x)

    def predict_next_latent(self, z, a):
        return self.dynamics(z, a)

    def render(self, z):
        return self.decoder(z)

    def forward(self, x, a):
        z, mu, logvar = self.encoder.sample(x)
        z_next = self.dynamics(z, a)
        x_next = self.decoder(z_next)
        return x_next, z_next, mu, logvar
```

---

## 15. Latent probing architecture

After training the world model, freeze it.

Then train probes:

```text
z_t → hidden simulator variable
```

### 15.1 Linear position probe

```text
Input: z_t [B, D]
Linear(D, num_position_targets)
```

Targets:

```text
agent x, y
block_0 x, y
block_1 x, y
...
```

Loss:

```text
MSE
```

### 15.2 Velocity probe

```text
z_t → vx, vy for each object
```

Velocity may be harder to recover from one frame. If using frame stacking or GRU state, velocity probing should improve.

### 15.3 Collision probe

```text
z_t → collision flag
```

Loss:

```text
binary cross-entropy
```

Metrics:

```text
accuracy
precision
recall
F1 score
```

Use F1 because collisions may be rare.

---

## 16. Design choices and justification

### 16.1 Why latent dynamics instead of pixel dynamics?

Pixel-space prediction is expensive and often learns blurry local changes. Latent dynamics forces the model to predict in a compressed state space. This is closer to the idea of a world state.

### 16.2 Why VAE?

A VAE provides:

- compact latent representation,
- stochastic sampling,
- regularised latent space,
- generative decoding.

However, a VAE alone is insufficient. It must be paired with action-conditioned dynamics.

### 16.3 Why use hidden state only for evaluation?

Using hidden state for training would make the problem easier but would weaken the claim. The main claim is that the model can learn useful state from frames and actions. Therefore, hidden simulator variables should be reserved for probing and evaluation.

### 16.4 Why use residual latent dynamics?

Most physical transitions between adjacent frames are small. Predicting a change in latent state is easier than predicting the entire next latent from scratch.

```text
z_{t+1} = z_t + Δz
```

### 16.5 Why use rollout loss?

One-step prediction can look good while long rollouts collapse. Rollout loss trains the model under the same conditions it faces at inference time, where its own predictions become future inputs.

---

## 17. Failure modes and fixes

### 17.1 Blurry predictions

Possible causes:

- latent dimension too small,
- decoder too weak,
- MSE loss over-smoothing,
- stochastic latent too noisy.

Fixes:

- use L1 loss,
- increase latent dimension,
- reduce KL weight,
- use deterministic AE baseline,
- add skip connections.

### 17.2 Model ignores actions

Possible causes:

- actions do not strongly affect the scene,
- too many no-op actions,
- dataset has weak interactions,
- dynamics model learns average motion.

Fixes:

- balance action distribution,
- increase action force,
- oversample collision/push events,
- add action counterfactual loss,
- compare against no-action ablation.

### 17.3 Rollout drift

Possible causes:

- trained only on one-step prediction,
- predicted latents leave encoder latent manifold,
- compounding errors.

Fixes:

- add rollout loss,
- train with scheduled sampling,
- add latent consistency loss,
- reduce rollout horizon initially.

### 17.4 Latent does not encode velocity

Possible causes:

- single frame is insufficient,
- dynamics model stores velocity implicitly but probe uses only z,
- environment motion is too ambiguous.

Fixes:

- use frame stacking,
- use recurrent hidden state,
- probe `[h_t, z_t]` instead of only `z_t`,
- include consecutive frames in encoder input.

### 17.5 Posterior collapse

Possible causes:

- KL weight too high,
- decoder too strong,
- latent ignored.

Fixes:

- KL warmup,
- lower beta,
- free bits,
- use deterministic AE first.

---

## 18. Recommended architecture versions

### Version 1: Minimum viable model

```text
CNN deterministic encoder
MLP residual dynamics
CNN transpose decoder
```

Use this to debug the pipeline.

### Version 2: Main model

```text
CNN VAE encoder
MLP or GRU residual dynamics
CNN transpose decoder
latent consistency loss
one-step + rollout loss
```

This is the main project architecture.

### Version 3: Strong model

```text
frame-stack or recurrent encoder
GRU dynamics
camera-conditioned decoder
multi-step rollout training
latent probing
```

This is the best version for a polished result.

### Version 4: Research extension

```text
VQ-VAE encoder
Transformer latent dynamics
camera-conditioned renderer
multi-view consistency loss
```

This is more ambitious and closer to modern generative world-model designs.

---

## 19. Final recommended architecture

For the project, use:

```text
Input: 3-frame stack or current RGB frame
Encoder: CNN VAE encoder
Latent dimension: 128
Dynamics: residual GRU dynamics conditioned on action
Decoder: CNN transpose decoder
Training: VAE pretraining, one-step dynamics, joint rollout fine-tuning
Evaluation: next-frame prediction, rollout, controllability, linear probing
```

Final data flow:

```text
[x_{t-2}, x_{t-1}, x_t]
        ↓
CNN VAE Encoder
        ↓
z_t
        ↓
concat(z_t, a_t)
        ↓
GRU / residual dynamics
        ↓
z_{t+1}^{pred}
        ↓
CNN Decoder / Renderer
        ↓
x_{t+1}^{pred}
```

This gives the model enough temporal context to infer velocity while still keeping the architecture manageable.
