# look_video: explainer video of the look's painted room

A free camera starts exactly at the sim head camera, so the picture matches the real one. It then flies out to show
how the look draws the lab: `../look/bake_room.py` paints the real head-camera photo onto a box around the table
(floor and three walls). Wrist frames fill the parts the head camera cannot see, and the rest gets the lab's average
colour. The table, board, robot and objects are real 3D. The board's and the tape strip's faces carry the head photo
too.

- `render_flythrough.py` (container): the look server's scene (`scene_base_t2.json`, look `jobs_t2/t3_final.json`,
  view `cup05b`), plus a `VizCam` prim with the head camera's lens copied from the look (aperture and optical-centre
  offset). The camera is moved along key poses (head, behind, side, overview, head) by writing its USD xform ops.
  Writes raw frames and `path.json`.
- `compose_video.py` (host, replay-tools venv): applies the head camera's colour response, with one exposure gain taken
  from frame 0. Draws the head camera's frustum and its picture border traced on the table/room surfaces (orange; drawn
  on top, no occlusion). Adds captions and the real head frame as an opener. Encodes H.264 with ffmpeg.

```bash
real2sim/run.sh --gpu 1 --name look_flythrough_cup05b real2sim/replay_test/look_video/render_flythrough.py \
    --out data_local/replay_test/look_video/cup05b
/mount/scratch4/prabhath/venvs/replay_tools/bin/python real2sim/replay_test/look_video/compose_video.py \
    data_local/replay_test/look_video/cup05b --real data_local/replay_test/look/jobs_t2/_real/cup05b_cam_left_head.png \
    --out room_explainer.mp4
```

## Change log
- 2026-11-17: first version. Full render on GPU 1 (user OK'd): 810 frames, 3 renders per frame, about 8 min. Its first
  frame matches the head camera's own render. Video page:
  https://claude.ai/artifact/JJowTrNmRgD5PVzYUHad8U. The render predates the board-height change to 13.5 in (t3_final used 0.375 m).
