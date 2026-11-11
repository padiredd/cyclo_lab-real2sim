#!/bin/bash
# compose_replay.sh <sim_dir> <real_episode_dir> <title> [output name]  -> writes <sim_dir>/<output name>
# (default replay_vs_real.mp4, via docker cp). Works for replays (30 fps) and policy rollouts (15 fps): everything is
# converted to 30 fps, and the real clips hold their last frame if the sim video is longer.
set -e
D=$1; R=$2; TITLE=$3; OUT=${4:-replay_vs_real.mp4}
# real videos: <real_episode_dir>/videos/0_0/ (extract_episode.py layout) or <real_episode_dir>/videos/
V=$R/videos/0_0; [ -d $V ] || V=$R/videos
S=$(mktemp -d)
F=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf
T="fontfile=$F:fontcolor=white:fontsize=22:box=1:boxcolor=black@0.6:boxborderw=6"
ffmpeg -v error -y -i $D/head_camera.mp4 -i $V/cam_left_head.mp4 -i $D/wrist_cameras.mp4 -i $V/cam_left_wrist.mp4 -i $D/scene.mp4 -filter_complex "\
[1:v]fps=30,tpad=stop_mode=clone:stop_duration=10,scale=672:376,drawtext=$T:text='REAL head':x=8:y=8[rh];\
[0:v]fps=30,drawtext=$T:text='SIM head':x=8:y=8[sh];\
[3:v]fps=30,tpad=stop_mode=clone:stop_duration=10,scale=424:752,drawtext=$T:text='REAL L wrist':x=8:y=8,setsar=1[rw];\
[2:v]fps=30,crop=240:424:0:0,scale=424:752,drawtext=$T:text='SIM L wrist':x=8:y=8,setsar=1[sw];\
[rh][sh]vstack,scale=672:752,setsar=1[heads];\
[4:v]fps=30,scale=1336:752,drawtext=$T:text='$TITLE':x=8:y=8,drawtext=$T:text='%{eif\:n/30\:d}.%{eif\:mod(n\,30)/3\:d} s':x=w-tw-10:y=h-th-12,setsar=1[sc];\
[heads][rw][sw][sc]hstack=inputs=4,scale=-2:600" -t $(ffprobe -v error -show_entries format=duration -of csv=p=0 $D/scene.mp4) -c:v libx264 -pix_fmt yuv420p -crf 21 $S/$OUT
docker cp $S/$OUT cyclo_lab:/workspace/cyclo_lab/$D/$OUT
rm -r $S
