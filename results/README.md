# Demo videos

All clips are recorded in MuJoCo at 50 fps. They are imitation-learning
demonstration results: every video shows the flow-matching student policy distilled
from the expert teacher. The terrain policies are stochastic, so the slope and
stairs clips are runs without a fall.

## Flat ground

| File | Instruction |
|---|---|
| `01_forward_slow.mp4` | 慢慢往前走 |
| `02_forward_fast.mp4` | 以1.0米每秒向前走 |
| `03_turn_left.mp4` | 向左转0.6弧度每秒 |
| `04_lateral_left.mp4` | 向左横移0.4米每秒 |
| `05_forward_turn.mp4` | 以0.5米每秒前进，同时向左转0.5弧度每秒 |
| `06_combo.mp4` | 前进 + 左转 + 左移 |
| `07_stop.mp4` | 停下 |
| `08_run.mp4` | 以最快的速度跑 |
| `09_streaming.mp4` | Streaming: 5 instructions over 15 s |
| `10_flat_three_commands.mp4` | Forward 0.6 m/s (4 s) → turn left 0.8 rad/s (3 s) → sidestep left 0.4 m/s (4 s) → stop |

## Cross slope

| File | Terrain | Instruction |
|---|---|---|
| `11_cross_slope.mp4` | `cross_slope.xml` | 以1.0米每秒向前走 |

## Steep stairs

| File | Terrain | Instruction |
|---|---|---|
| `12_cross_stairs.mp4` | `cross_stairs.xml` | 以1.0米每秒向前走 |
