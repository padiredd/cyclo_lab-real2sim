#!/bin/bash
# make_preview.sh <set dir> <output name> [episode numbers...]   (host side, needs ffmpeg)
# Writes data_local/outputs/real2sim/tasks/block_pick/videos/<output name>.mp4: the listed episodes back to back, each labelled, with the
# head camera on the left and the left and right wrist cameras beside it (the views the policy sees).
set=$1; name=$2; shift 2; out=$(cd "$(dirname "$0")/../.." && pwd)/data_local/outputs/real2sim/tasks/block_pick/videos; mkdir -p $out; list=$out/.concat_$name.txt; : > $list
for e in "$@"; do
  d=$set/episode_$(printf %04d $e); [ -f $d/cam_left_head.mp4 ] || { echo "no head video in $d (collect without --no_head)"; continue; }
  ffmpeg -loglevel error -y -i $d/cam_left_head.mp4 -i $d/cam_left_wrist.mp4 -i $d/cam_right_wrist.mp4 \
    -filter_complex "[1]scale=-2:376[l];[2]scale=-2:376[r];[0][l][r]hstack=3,drawbox=x=0:y=0:w=140:h=28:color=black@0.6:t=fill,drawtext=text='episode $e':x=8:y=6:fontsize=20:fontcolor=white" \
    -r 15 -c:v libx264 -pix_fmt yuv420p -crf 20 $out/.p_${name}_$e.mp4 && echo "file '.p_${name}_$e.mp4'" >> $list
done
ffmpeg -loglevel error -y -f concat -safe 0 -i $list -c copy $out/$name.mp4 && rm -f $out/.p_${name}_*.mp4 $list && echo "wrote $out/$name.mp4"
