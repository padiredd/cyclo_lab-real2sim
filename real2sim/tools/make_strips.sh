#!/bin/bash
# make_strips.sh <set dir> [episode numbers...]   (host side, needs ffmpeg; run inspect_episodes.py first)
# Writes data_local/outputs/real2sim/tasks/block_pick/strips/<set name>/epXXXX.png: head-camera frames at the start of every phase and at
# the end (the episode folders are written by the container as root, so the strips live here instead).
set=$1; shift; name=$(basename $set); out=$(cd "$(dirname "$0")/../.." && pwd)/data_local/outputs/real2sim/tasks/block_pick/strips/$name; mkdir -p $out
for e in "$@"; do
  d=$set/episode_$(printf %04d $e); [ -f $d/phase_ticks.json ] || { echo "no phase_ticks.json in $d"; continue; }
  ticks=$(python3 -c "import json; t=json.load(open('$d/phase_ticks.json')); print(' '.join(str(v) for v in t.values()))")
  n=0; inputs=""
  for t in $ticks; do
    ffmpeg -loglevel error -y -i $d/cam_left_head.mp4 -vf "select=eq(n\,$t),crop=400:260:0:100,scale=270:195" -vframes 1 $out/.f$n.png
    inputs="$inputs -i $out/.f$n.png"; n=$((n+1))
  done
  ffmpeg -loglevel error -y $inputs -filter_complex "hstack=$n" $out/ep$(printf %04d $e).png && rm -f $out/.f*.png && echo "wrote $out/ep$(printf %04d $e).png (ticks $ticks)"
done
