#!/bin/bash
# record_video.sh -- record demonstration videos
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}

mkdir -p results/videos

rec () {
  local name="$1"; local text="$2"; local dur="${3:-6}"
  echo "=== $name: $text ==="
  $PY src/demo.py --text "$text" --duration "$dur" \
      --video "results/videos/$name.mp4" 2>&1 | grep -aE "cmd|video"
}

echo "=== flat ground ==="
rec 01_forward_slow  "慢慢往前走" 6
rec 02_forward_fast  "以1.0米每秒向前走" 6
rec 03_turn_left     "向左转0.6弧度每秒" 6
rec 04_lateral_left  "向左横移0.4米每秒" 6
rec 05_forward_turn  "以0.5米每秒前进，同时向左转0.5弧度每秒" 6
rec 06_combo         "以0.5米每秒前进，同时向左转0.5弧度每秒，并向左横移0.3米每秒" 6
rec 07_stop          "停下" 4
rec 08_run           "以最快的速度跑" 6

echo
echo "=== streaming: 5 instructions over 15 s ==="
$PY src/streaming.py --duration 15 --video results/videos/09_streaming.mp4 \
    2>&1 | grep -aE "t=|video|ran "

echo
echo "=== flat ground: forward -> turn -> sidestep ==="
$PY src/streaming.py --script scripts/flat_three_commands.json --duration 13 \
    --video results/videos/10_flat_three_commands.mp4 2>&1 | grep -aE "t=|video|ran "

echo
echo "=== cross slope ==="
$PY src/demo.py --text "以1.0米每秒向前走" --terrain cross_slope.xml --duration 12 \
    --cam-dist 3.0 --cam-elev -20 --cam-azim 135 \
    --video results/videos/11_cross_slope.mp4 2>&1 | grep -aE "cmd|video"

echo
echo "=== steep crossed stairs ==="
$PY src/demo.py --text "以1.0米每秒向前走" --terrain cross_stairs.xml --duration 12 \
    --cam-dist 5.5 --cam-elev -22 --cam-azim 90 \
    --video results/videos/12_cross_stairs.mp4 2>&1 | grep -aE "cmd|video"

echo
echo "done: results/videos/"
