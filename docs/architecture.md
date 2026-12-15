# Architecture

## 1. System overview

```
instruction ──► text-to-command module ──► c ∈ R³ ──► flow policy ──► a ∈ R¹² ──► PD ──► MuJoCo
                                                                    ▲
                                          proprioceptive history ────┘
```

Two stages are trained independently:

1. **Text-to-command module** `f_θ: text → c`, where `c = [vx, vy, wz]`.
2. **Policy** `π_φ: (o_{t-H+1:t}, c) → a_t`, where `o` is a 45-d proprioceptive vector and `H = 10`.

The policy is unchanged when the text-to-command module is replaced, and a failure can be attributed to either stage.

## 2. Text-to-command module

The encoder is frozen; only the projection is trained.

```
e   = BGE(text)                     # 768-d, L2-normalised [CLS]
r   = tanh(MLP(e))                  # 768 → 256 → 3
vx  = (r₀ · 0.5 + 0.5) · 1.2        # [0, 1.2]   m/s
vy  = r₁ · 0.5                      # [-0.5, 0.5] m/s
wz  = r₂ · 1.0                      # [-1.0, 1.0] rad/s
```

Training minimises `‖ f_θ(text) − c* ‖²`, where the MLP output *is* the command vector (no separate regression head). The `tanh` is required: without it the model extrapolates out-of-range values such as `vy = −2.9` on unseen phrasing.

## 3. Policy

Flow matching over a straight-line probability path:

```
x_t = (1 − t)·a + t·ε,     ε ~ N(0, I),   t ~ U(0, 1)
L   = ‖ v_φ(x_t, t, c) − (ε − a) ‖²
```

Sampling uses Euler integration from `t = 1` to `t = 0`:

```
x ← x − (1/N) · v_φ(x, t, c),   N = 4
```

Because the interpolation path is near-linear, the velocity field is nearly constant and few steps suffice.

**Network.** Condition encoder `450 → 256 → 256`, time embedding `1 → 64 → 64`, and a 4-layer 512-wide MLP over `[x, cond, t]`. Total 0.88 M parameters, horizon 1.

**Why horizon 1.** The command is present in every observation, so no action chunking is needed; horizon 1 also gives the lowest latency, which matters for streaming command switching.

## 4. Observation and action

Observation, 45 dimensions per frame, 10 frames stacked (450 total):

| Slice | Content | Scale |
|---|---|---|
| `[0:3]` | body-frame angular velocity | 0.25 |
| `[3:6]` | projected gravity | — |
| `[6:9]` | command `[vx, vy, wz]` | `[2, 2, 0.25]` |
| `[9:21]` | joint position − default | — |
| `[21:33]` | joint velocity | 0.05 |
| `[33:45]` | previous action | — |

Action: 12 joint targets in model joint order. Target angles are `a · 0.25 + q_default`; a PD controller (Kp = 20, Kd = 0.5) runs at 500 Hz, ten steps per policy step (50 Hz).

The observation contains **no exteroception** — no terrain height map, no vision. Terrain adaptation must therefore be inferred from proprioception alone.

## 5. Training pipeline

```
stage 1  BC        expert trajectories → student
stage 2  DAgger    student-visited states labelled by the expert
stage 3  capability targeted data for uncovered command regions
```

Data collection applies additive Gaussian noise (σ = 0.05) to expert actions. A deterministic expert produces a unimodal action distribution, which makes a generative policy degenerate into regression; the noise restores multi-modality.

## 6. Streaming control

A controller maintains a *target* command from the latest instruction and a *current* command that moves toward it by at most `ramp = 0.15` per step (≈ 80 ms for a full transition). The current command replaces the `[6:9]` slice of the observation stack, so the policy sees a continuous command history.

Abrupt command changes are avoided because the observation history then contains a discontinuity the policy was never trained on.

## 7. Process isolation

`mujoco` and CUDA cannot share a process reliably: importing `mujoco` (OSMesa GL) before initialising CUDA causes a segfault with no traceback. Every script therefore performs either simulation or CUDA work, never both. End-to-end demonstration is split into an inference stage and a simulation stage that communicate through a JSON file.
