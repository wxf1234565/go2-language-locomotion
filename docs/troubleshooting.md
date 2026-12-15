# Troubleshooting

Problems encountered during development, with the fix actually applied. These are environment- and model-specific; they are recorded because each cost significant debugging time.

## Environment

**`Segmentation fault (core dumped)` with no traceback.**
`mujoco` and CUDA cannot be used in the same process. Importing `mujoco` (which initialises an OSMesa GL context) before the first CUDA call causes a silent segfault. Fix: never mix simulation and CUDA work in one process. Data collection, evaluation and rendering run in one process; training and encoder inference run in another. End-to-end demos are split into an inference stage and a simulation stage that exchange a JSON file.

**Script fails with quoting errors when run through PowerShell.**
Inline `python -c "..."` and heredocs are mangled by PowerShell quoting. Fix: write every command to a `.py` or `.sh` file and execute the file.

## Expert teacher

**59% of collection episodes fell; actions were truncated.**
Assumed the expert output was bounded by `tanh` to `[-1, 1]` and clipped it. The actual output range is `[-1.79, 3.83]`; clipping removed 37% of valid actions. Fix: do not clip. Joint targets are `a · 0.25 + q_default`.

**Evaluation showed 0.07 m of travel in 8 s.**
The expert was reloaded at every control step, clearing the observation history it maintains internally. Fix: load the expert once per episode, reuse inside the loop.

**Episodes started with anomalous actions.**
The TorchScript expert retains internal history across episodes; `load()` does not reset it. Fix: reload per episode, and call `obs_history.zero_()` if available.

## Generative policy

**Diffusion/flow policy degenerated into a regressor.**
A deterministic expert produces exactly one action per observation, so the conditional distribution is unimodal and the generative head has nothing to model. Fix: add Gaussian noise (σ = 0.05) to expert actions during collection.

## Text-to-command module

**Predicted commands exceed the physical range (`vy = −2.9`).**
An unconstrained MLP extrapolates on out-of-distribution phrasing. Fix: `tanh` followed by range scaling to `[0, 1.2] × [−0.5, 0.5] × [−1, 1]`.

**Hand-crafted labels did not improve accuracy.**
Rule-based correction of erroneous LLM labels improved in-distribution accuracy but degraded out-of-distribution accuracy. Fix: none — the approach was abandoned in favour of exact hand-constructed labels and a larger encoder.

## Text-to-command/control interface

**The text-to-command module produces the correct command but the robot falls.**
`"向左横移0.3米每秒"` mapped to `[0, 0.3, 0]` correctly, but the policy had never seen `vx = 0` (collection sampled `vx ∈ [0.3, 1.2]`). Fix: collect 14,400 frames of pure lateral motion and fine-tune. Result: 3/3 falls → 0/3.

The general rule: the set of commands the text-to-command module can emit must be a subset of the set the policy was trained on. This is invisible when each module is tested alone and only appears end-to-end.

## Evaluation

**Conclusions reversed between benchmark sizes.**
A 24-instruction benchmark ranked models in the opposite order to a 105-instruction benchmark. At n = 24, one item is 4.2% and the 95% confidence interval is ±18%. Fix: at least 100 instructions, three seeds, and report per-category results.

**Adding targeted data did not improve the aggregate score.**
834 additional combined-command samples raised that category from 67% to 80% while total accuracy stayed at 85%. The projection head has fixed capacity, so improving one category competes with the others. Report per-category accuracy alongside the aggregate.

## Deployment

**First inference takes 25× longer than steady state.**
The first call pays for CUDA context creation, kernel compilation and memory allocation (1246 ms vs. 20–48 ms). Fix: warm up with several dummy inferences at startup.
