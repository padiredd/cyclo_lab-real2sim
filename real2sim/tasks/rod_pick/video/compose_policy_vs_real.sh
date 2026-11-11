#!/bin/bash
# compose_policy_vs_real.sh <rollout dir> <real episode dir> <real rod outline png> <title>  -> <rollout dir>/policy_vs_real.mp4
# Top row: the real demo (head, left wrist, right wrist); bottom row: the sim rollout's same cameras, with the real
# rod's outline at t = 0 (align_rod_to_real.py's ep<i>_real_outline.png, yellow) drawn on the sim wrist views, so the
# sim rod's start can be compared with the real one. Right: third-person sim view. Host ffmpeg, then docker cp
# (rollout dirs are written by root in the container). Titles must not contain commas or colons.
set -e
D=$1; R=$2; OUTLINE=$3; TITLE=$4
V=$(ls -d $R/videos/*_0 2>/dev/null | head -1); [ -n "$V" ] || V=$R/videos
S=$(mktemp -d)
F=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf
T="fontfile=$F:fontcolor=white:fontsize=20:box=1:boxcolor=black@0.6:boxborderw=5"
HOLD="tpad=stop_mode=clone:stop_duration=30"
ffmpeg -v error -y -i $V/cam_left_head.mp4 -i $V/cam_left_wrist.mp4 -i $V/cam_right_wrist.mp4 \
    -i $D/head_camera.mp4 -i $D/wrist_cameras.mp4 -i $OUTLINE -i $D/scene.mp4 -filter_complex "\
[0:v]fps=30,$HOLD,scale=758:424,setsar=1,drawtext=$T:text='REAL head':x=8:y=8[rh];\
[1:v]fps=30,$HOLD,scale=240:424,setsar=1,drawtext=$T:text='REAL L':x=8:y=8[rl];\
[2:v]fps=30,$HOLD,scale=240:424,setsar=1,drawtext=$T:text='REAL R':x=8:y=8[rr];\
[3:v]fps=30,crop=672:376:0:0,scale=758:424,setsar=1,drawtext=$T:text='SIM head':x=8:y=8[sh];\
[4:v]fps=30,crop=480:424:0:0,setsar=1[sw0];[sw0][5:v]overlay=0:0,drawtext=$T:text='SIM L':x=8:y=8,drawtext=$T:text='SIM R':x=248:y=8,\
drawtext=$T:fontsize=14:text='yellow = real rod at t=0':x=8:y=40[sw];\
[rh][rl][rr]hstack=inputs=3[top];[sh][sw]hstack=inputs=2[bot];[top][bot]vstack[cams];\
[6:v]fps=30,scale=1508:848,setsar=1,drawtext=$T:text='$TITLE':x=8:y=8,\
drawtext=$T:text='%{eif\:n/30\:d}.%{eif\:mod(n\,30)/3\:d} s':x=w-tw-10:y=h-th-12[sc];\
[cams][sc]hstack=inputs=2,scale=-2:720" -t $(ffprobe -v error -show_entries format=duration -of csv=p=0 $D/scene.mp4) \
    -c:v libx264 -pix_fmt yuv420p -crf 23 $S/policy_vs_real.mp4
docker cp $S/policy_vs_real.mp4 cyclo_lab:/workspace/cyclo_lab/$D/policy_vs_real.mp4
rm -r $S
