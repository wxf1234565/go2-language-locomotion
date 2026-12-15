# Data

## Files

| File | Size | Description |
|---|---|---|
| `train.json` | 4,843 | Training instructions |
| `test.json` | 202 | Evaluation benchmark, zero overlap with training |

## Format

```json
[
  {"text": "以0.8米每秒向前走", "cmd": [0.8, 0.0, 0.0]},
  {"text": "向左横移0.3米每秒", "cmd": [0.0, 0.3, 0.0]},
  {"text": "慢慢往前走", "cmd": [0.3, 0.0, 0.0]}
]
```

## Label convention

| Axis | Range | Positive direction |
|---|---|---|
| `vx` | 0.0 – 1.2 | forward |
| `vy` | −0.5 – 0.5 | left |
| `wz` | −1.0 – 1.0 | counter-clockwise (left turn) |

## Construction

Every instruction was written by hand and its label assigned by hand; no
programmatic templating was used to generate the corpus.

Two rules constrain the phrasing:

1. Fine-grained speeds (0.05 m/s increments) use numeric phrasing only, so that no
   surface form maps to more than one value.
2. Coarse speeds use qualitative phrasing ("慢慢" = 0.3, "中速" = 0.5, "快速" = 1.0).

## Benchmark composition

| Group | Count | ID/OOD | Content |
|---|---|---|---|
| A | 25 | 13/12 | forward, numeric |
| B | 26 | 13/13 | forward, qualitative |
| C | 25 | 13/12 | turning |
| D | 20 | 10/10 | lateral |
| E | 30 | 14/16 | forward + turn |
| F | 25 | 12/13 | forward + lateral |
| G | 15 | 6/9 | three-axis |
| H | 11 | 5/6 | stop |
| I | 15 | 5/10 | colloquial |
| J | 10 | 5/5 | negation |
| **Total** | **202** | **87/115** | |
