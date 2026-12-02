# Cup + sideways drawer: whole-arm motion with code-as-policy

Question (user, 2026-11-12): is code-as-policy good enough to generate **whole-body (whole-arm) motion**? The left
hand picks a cup filled with beads from the table and keeps it upright; while holding it, **another part of the same
left arm** (the agent chooses: forearm, elbow, back of the wrist) closes an open drawer of the mesh drawer unit, which
stands on the robot's **left**, turned so its drawers slide sideways (along y).

Decisions (user, 2026-11-12): beads as the liquid proxy; the agent chooses the pushing part; unit on the robot's left;
robot height (lift) and base are LOCKED (only the left arm's 7 joints move); purpose = CaP feasibility check (not
primarily a model race). Tooling = the drawer_close pattern (hidden reference first, isolated-agent kit, held-out eval).
GPU 1 is used for this task (user: "use another GPU" while 4/5 ran the drawer evaluation).

## Plan

1. Scene + assets: unit yaw -90 deg on the left, hollow cup (cup_basket's `cup_hollow.usda`) + beads
   (RigidObjectCollection of spheres), one drawer open. `probe_scene.py` measures geometry and the spill curve.
2. API additions: arm link poses (elbow/forearm), a link-target IK mode that holds the hand's pose (or orientation)
   while moving the elbow (null space), joint-space moves; arm joint 3 must be unlocked (ArmIK locks it by default).
3. Hidden reference program: pick cup, keep upright, close the drawer with the arm, no spill; proves solvability.
4. Kit v2 (rules stated up front: no spill, cup held and lifted, drawer shut, no dragging drawers open), trial episodes
   covering the hard range, extra Claude Code tools blocked.
5. Agent sessions + held-out evaluation. Success = drawer shut, cup held, beads kept; then steps.

## Change log

- 2026-11-12 02:45 UTC: `probe_scene.py` (GPU 1), unit at (0.45, 0.55) yaw -90 (drawers slide out along -y), cup at
  (0.40, 0.05) with 30 beads r 5 mm, 2 g:
  - start pose (real setup, table 0.7429): shoulder z 1.347; elbow (arm_l_link4) (0.268, 0.320, 1.327); forearm link5
    (0.399, 0.283, 1.253), link6 (0.471, 0.238, 1.193); wrist link7 (0.486, 0.225, 1.107); TCP (0.523, 0.216, 0.945).
  - drawer front strips (shut): top z table+0.486, middle +0.336, bottom +0.185, all at y 0.379 when shut.
  - beads: 30/30 settle inside the upright cup. Spill curve (cup turned about its bottom edge): 15 deg keeps 29,
    30 deg 27, 45 deg 22, 60/90 deg 20 (the rest lie inside the cup on its wall).
  - **the left arm's start pose hangs in front of the unit's drawers**: the top drawer could only open 2.5 cm and the
    middle 10.4 cm of the 12 cm set (blocked by the forearm/hand). The forearm sits at top/middle-drawer height, the
    wrist/hand at bottom-drawer height. Placement must move so the drawers can open clear of the arm.
- 2026-11-12 02:55 UTC: **user: open the MIDDLE drawer** (forearm height, z table+0.336). Unit moved to (0.45, 0.65)
  (shut front at y 0.479): the middle drawer now opens to the set value (12 cm -> front y 0.359, 18 cm -> 0.299) clear
  of the start pose; at 18 cm the front is right beside the left forearm. Images: probe_mid_y065_0.12 / _0.18.
  Next: reach search (which hand poses holding the cup upright put a forearm/elbow segment on the shut drawer front at
  middle height while the gripper and cup stay clear of the unit), then the hidden reference program.
- 2026-11-12 03:50 UTC: **reference works: 20/20** on new seeds 101-120 (`programs/ref_side_sweep.py`, defaults): middle
  drawer 8.7-17.8 cm -> 0.0 every time, 30/30 beads kept, cup 12 cm up at the end, max tilt 9.5-23 deg, 233-260 ticks
  (15.5-17.3 s). Fixes on the way: grasp the handover cup (`cup_handover.usda`, solid grip band 2.5-5 cm; the
  cup_hollow wall slabs let the pads sink in) at 3.8 cm, approach tilted 35 deg down (the lower finger hit the table
  when horizontal), hover above the pregrasp (a straight reach clipped the rim), grasp yaw -20, then turn the hand to
  -45 for the sweep; wrist (link7) contact at x 0.46 (0.38 stalled 1.5 cm short). Success rule: cup still >= 2 cm up at
  the end (the finger-gap "held" check cannot see a squeeze on the solid band). `--record` saves the collectors' raw
  layout (obs.npz state/action/cube_pose(=cup)/tcp/phase/drawer_open/beads_in + wrist/head mp4s + meta.json).
- 2026-11-12 04:05 UTC: **replay collection + upload.** Sets (data_local/sim_demos/): cup_drawer_replay_v1_fixed (seed 300,
  cup 0.40/0.10, drawer 15 cm: 1/1), _a (seeds 201-210: 10/10), _b (211-220: 9/10; seed 215 = cup at the jitter edge
  0.382/0.120, the grasp knocked it over). `export_robotis_mcap.py` got a cup_drawer layout branch. **UPLOADED PUBLIC
  padiredd/cup_drawer_forearm_replay5** (5 demos: fixed + seeds 207/204/203/201 = drawer 15.0/10.8/13.4/15.8/17.9 cm;
  robotis_v2 MCAP like open_bottle_topdown_replay_v3; card with setup table + first/last frames). Local copy
  data_local/hf_upload/cup_drawer_forearm_replay5. Open points for the real replay: wrist (link7) pushes near the D405
  mount (camera collision in sim unverified), 6.25 in handover cup + close 0.45, unit must be clamped (casters).
- 2026-11-12 05:30 UTC: **v2 layout (user photo data_local/cup_drawer_photos/real_table_2026-11-12.jpg): unit sideways at
  the left table edge, closer (estimate (0.45, 0.60), yaw -90; x 0.55 tried first: the forearm then hits the unit's
  front-left post or the sweep start is out of reach), CUP ON TOP of the unit** at (0.36, 0.48) +- 1 cm, z table+0.559;
  middle drawer 6-10 cm open (more hits the start pose this close). Program `programs/ref_top_pick_sweep.py`: reach up,
  side-grasp from the robot side (yaw 0, 25 deg down) with **cup_basket's right-hand recipe** (BODY_H 0.036 on the solid
  band, pause 0.15 / ramp 0.6, execute 0.50, **record 0.70** = real max, `--grip_rec 0.70`), lift 5 cm, carry sideways
  to y 0.15, **turn the hand in place (2.5 s) then lower (3 s)** (a combined turn + drop swung the cup 30-90 deg in the
  grip), sweep with link7 as before; needs `--free_joint3`; episodes ~26 s, cap 40 s. Result: **23/24** (seeds 1-24;
  seed 16 left the drawer 2.9 cm open), 30/30 beads in every success, cup tilt 8-17 deg (two at 33/46). Runner: --cup_z,
  --grip_rec, --view_eye/--view_target; success = cup within 10 cm of the TCP and >= 2 cm off the table at the end.
  Video: v2recipe3/a/video_seed5.mp4.
- 2026-11-12 06:00 UTC: user: cup at the top's FRONT CORNER (nearest the robot; "too back is risky"): cup (0.335, 0.465)
  +- 0.5 cm: 22/24 (two sweeps stalled at 2.7-3 cm); cup tilt varies run to run (marginal balance in the grip: the same
  layouts gave 66 vs 13 deg in different batches). Recorded sets data_local/sim_demos/cup_drawer_toppick_v1_{fixed,a,b}
  (10/11 OK). **UPLOADED PUBLIC padiredd/cup_drawer_toppick_replay5**: fixed layout (seed 300, drawer 8.0 cm) + seeds
  103/105/108/101 (7.2/8.6/9.4/9.8 cm), picked for low tilt (11.5-21.7 deg); recorded left close 0.70, executed 0.50.
  Card: data_local/hf_upload/cup_drawer_toppick_replay5/README.md (made by a script: an unquoted heredoc ate the backticks).
- 2026-11-12 06:10 UTC: both HF sets got sim_videos/<i>_seed<S>.mp4 (head + overview, the runner's --video) embedded in the cards (user could not see the server-side videos).
- 2026-11-12 07:05 UTC: user: the near corner is the BACK edge; put the cup at the FRONT corner of the same (drawer-side)
  edge: cup (0.565, 0.465). Grasp yaw 0 (from the robot side, reaching over the top) 4/4, tilt 11-17; yaw 90 4/4 tilt
  6-38; yaw 60 0/4. Recorded data_local/sim_demos/cup_drawer_toppick_far_{fixed,a,b}: 12/13 OK, tilt 10-19 deg, 26-35 s.
  **UPLOADED PUBLIC padiredd/cup_drawer_toppick_front_replay5** (fixed seed 300 + seeds 102/103/105/106, drawer
  8.0/6.6/7.3/8.6/9.9 cm; layout.png "where the cup is" + sim_videos embedded). The head camera does not see the cup on
  top of the unit at the start (it is above the head view).
