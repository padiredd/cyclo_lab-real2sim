"""Run a code-as-policy program that picks the cup up with the left arm, on a fixed list of seeds, and measure HOW it
held the cup (README.md).

Host-side runner of the cup-grasp prompt test: the agents' sim trials and the final evaluation both go through this
file. HIDDEN from the agents.

Scene (--real_setup): the handover cup (cup_handover.usda, hollow) upright on the table; per seed (numpy
default_rng(seed)) its centre is drawn from --cup_x / --cup_y. Only the left arm moves. The pick-cube block is parked on
the right side of the table.
Program view: the NeutralCupAPI (neutral_api.py; kit/API.md documents exactly that).
Success (judged --hold_ticks after the program returned): the program finished (no timeout / error), the cup's bottom is
>= --lift_min above the table and the cup is at the hand (TCP within IN_HAND of the cup's axis).
Grasp description (measured, not taken from the program): at the tick the cup leaves the table, the hand's pose in the
cup's frame -> from above / from the side, pinch on the wall / around the cup, how high on the cup, finger value;
plus how far the cup was pushed before it was lifted and its largest tilt.

Outputs in --out: results.json (per-seed results + summary); --sheet: an overview-camera contact sheet of one episode;
--video: video_seed<S>.mp4 (head camera | overview camera) per episode.

Usage (repo root):
  real2sim/run.sh --gpu 5 --name cupgrasp_x real2sim/tasks/cup_grasp_prompt/run_cupgrasp.py --real_setup --free_joint3 \
      --program <program.py> --seeds 2001-2016 --num_envs 8 --out data_local/cup_prompt/<name>/host/eval --video
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
from real2sim.common.cli import add_preset_args, apply_real_sim_args, expand_presets
import argparse
import json
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--program", default=None)
parser.add_argument("--seeds", default="1-8", help="Episode seeds: '1-16' or '3,5,9' (one episode per seed).")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--out", required=True)
parser.add_argument("--cup_x", type=float, nargs=2, default=(0.46, 0.54), help="Cup centre x range (m). The real demos: 0.44-0.58.")
parser.add_argument("--cup_y", type=float, nargs=2, default=(0.14, 0.26), help="Cup centre y range (m). The real demos: 0.10-0.30.")
parser.add_argument("--lift_min", type=float, default=0.05, help="Cup bottom above the table at the end (m).")
parser.add_argument("--hold_ticks", type=int, default=15, help="Success is judged this many ticks after the program returned.")
parser.add_argument("--max_ticks", type=int, default=300, help="Episode cap (15 Hz ticks).")
parser.add_argument("--grip_open", type=float, default=0.157, help="Finger value at the start (0.157 = the real demos' open command).")
parser.add_argument("--free_joint3", action="store_true", help="IK may move arm joint 3 (ArmIK locks it by default).")
parser.add_argument("--sheet", action="store_true", help="Contact sheet (overview camera) of the first failed episode, or the last one.")
parser.add_argument("--sheet_all", action="store_true", help="One contact sheet per episode.")
parser.add_argument("--agent_result", default=None, help="Also write the agent-facing result (numbered episodes, no seeds) here; "
                    "with --sheet the contact sheet is copied next to it as contact_sheet.png.")
parser.add_argument("--snapshot", default=None, help="Save head | overview images of the first episode's start here and print the start TCP pose.")
parser.add_argument("--video", action="store_true", help="Write <out>/video_seed<S>.mp4 per episode (all frames are held in memory).")
parser.add_argument("--grip_effort", type=float, default=None, help="Force limit of the left gripper's drive (N m on finger "
                    "joint 1; the robot cfg has 30, the real current limit is ~6 N m = ~57 N at the pads).")
parser.add_argument("--physics_hz", type=float, default=None, help="Physics rate (the env's default is 60; a multiple of 15).")
parser.add_argument("--cup_solver_iters", type=int, default=None, help="PhysX position iterations on the cup's rigid body.")
parser.add_argument("--penetration", action="store_true", help="Measure every tick how deep the gripper's visual meshes and "
                    "collision shapes are inside the cup's wall (wall_penetration.py); adds *_in_wall_mm to the results.")
parser.add_argument("--probe_gripper", action="store_true", help="Print finger value -> fingertip gap for a list of commands, then exit.")
parser.add_argument("--robot", choices=("bg2", "sg2"), default="bg2")
parser.add_argument("--cad_gripper", action="store_true"); parser.add_argument("--wrist_calib", default=None)
parser.add_argument("--table_in", type=float, default=None); parser.add_argument("--board", action="store_true")
AppLauncher.add_app_launcher_args(parser)
add_preset_args(parser)
args = parser.parse_args(expand_presets())
args.enable_cameras = True
args.headless = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402

from real2sim.assets.objects.objects import cup_cfg  # noqa: E402
from real2sim.common.arm_ik import ArmIK  # noqa: E402
from real2sim.common.cap.program import instantiate, load_program  # noqa: E402
from real2sim.common.cap.scheduler import CapScheduler  # noqa: E402
from real2sim.common.cap.skills import RNG, quat_to_mat  # noqa: E402
from real2sim.common.collect_config import SCANNED_TABLE_TOP, BoardConfig, CollectConfig, table_raise_for_inches  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402
from real2sim.tasks.cup_grasp_prompt.neutral_api import GRIP_FULL, NeutralCupAPI  # noqa: E402

CUP_H = 0.15875            # m, cup_handover.usda (assets/objects/geometry.CUP_HANDOVER)
PAD_CENTRE = 0.02          # m, the pads' mid-span past the TCP along the approach axis (skills.side_grasp_pose)
IN_HAND = 0.08             # m, TCP to the cup's axis (bottom..rim segment) for "the cup is at the hand"
LIFT_OFF = 0.02            # m, cup rise that counts as "left the table" (the grasp is described at that tick; 5 mm was
                           # tripped by a cup that only tilted when the hand nudged it, before the fingers closed)
KNOCKED_DEG = 60.0         # deg, a failed episode whose cup tilted this far = knocked over
WALL_R = 0.025             # m, pad centre further than this from the cup's axis = the pads are on ONE side (a wall pinch)
VID_W, VID_H = 640, 480
SHEET_EVERY = 10           # ticks between contact-sheet tiles
BLOCK_PARK = (0.30, -0.45, 0.0)


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def angle_deg(u, v):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))))))


def describe_grasp(tcp_p, tcp_q, cup_p, cup_q, finger_q):
    """How the hand holds the cup, from the two poses (env frame) at one tick. Pure; unit-checked in README.
    from_above_deg      angle between the hand's approach axis and the cup's axis pointing down: 0 = the hand comes straight
                        down onto the cup, 90 = square to the cup's axis (from the side)
    height_cm           the pad centre's height above the cup's bottom, along the cup's axis
    off_axis_cm         the pad centre's distance from the cup's axis: ~0 = the pads are on opposite sides of the cup,
                        ~4 = both pads are at one place on the wall
    closing_to_axis_deg 90 = the fingers close square to the cup's axis
    closing_to_wall_deg (wall pinches) 0 = the fingers close straight through the wall (one pad inside, one outside)
    side_deg            where around the cup the pad centre is (0 = far side +x, 90 = the robot's left, 180 = near side)
    """
    m = quat_to_mat(np.asarray(tcp_q, float)); a, c = m[:, 2], m[:, 0]
    u = quat_to_mat(np.asarray(cup_q, float))[:, 2]
    rel = np.asarray(tcp_p, float) + PAD_CENTRE * a - np.asarray(cup_p, float)
    h = float(rel @ u); rad = rel - h * u; r = float(np.linalg.norm(rad))
    from_above = angle_deg(a, -u)
    c_axis = angle_deg(c, u); c_axis = min(c_axis, 180.0 - c_axis)
    c_perp = c - (c @ u) * u
    c_wall = None
    if r > 0.005 and np.linalg.norm(c_perp) > 1e-3:
        c_wall = angle_deg(c_perp, rad); c_wall = min(c_wall, 180.0 - c_wall)
    where = "from above" if from_above < 45.0 else "from the side"
    if r >= WALL_R and c_wall is not None and c_wall < 45.0:
        kind = "pinch on the wall"
    elif r < WALL_R:
        kind = "around the cup"
    else:
        kind = "other"
    frac = h / CUP_H
    level = "near the rim" if frac > 0.75 else "near the bottom" if frac < 0.35 else "at mid height"
    return {"label": f"{kind}, {where}, {level}", "kind": kind, "where": where, "level": level,
            "from_above_deg": round(from_above, 1), "height_cm": round(h * 100, 1), "off_axis_cm": round(r * 100, 1),
            "closing_to_axis_deg": round(c_axis, 1), "closing_to_wall_deg": None if c_wall is None else round(c_wall, 1),
            "side_deg": round(math.degrees(math.atan2(rad[1], rad[0])), 0) if r > 0.005 else None,
            "finger_q": round(float(finger_q), 3)}


def tcp_to_axis(tcp_p, cup_p, cup_q):
    """Distance from the TCP to the cup's axis segment (bottom centre .. rim centre)."""
    u = quat_to_mat(np.asarray(cup_q, float))[:, 2]
    rel = np.asarray(tcp_p, float) - np.asarray(cup_p, float)
    s = min(max(float(rel @ u), 0.0), CUP_H)
    return float(np.linalg.norm(rel - s * u))


def main():
    seeds = parse_seeds(args.seeds)
    os.makedirs(args.out, exist_ok=True)
    cfg = CollectConfig(arm="l"); cfg.scene.head_camera = True
    cfg.scene.robot = args.robot; cfg.scene.cad_gripper = args.cad_gripper
    if args.wrist_calib: cfg.scene.wrist_calib = os.path.abspath(args.wrist_calib)
    apply_real_sim_args(args, cfg.scene)
    if args.physics_hz is not None:        # only the physics step: no command delays, the cfg's gripper speed
        from real2sim.common.env import RealDynamics
        cfg.scene.real_dynamics = RealDynamics(arm_delay_ms=0.0, gripper_delay_ms=0.0, gripper_velocity=2.2, physics_hz=args.physics_hz)
    if args.table_in is not None: cfg.scene.table_raise = table_raise_for_inches(args.table_in)
    if args.board: cfg.scene.board = BoardConfig()
    table = SCANNED_TABLE_TOP + cfg.scene.table_raise
    n = min(args.num_envs, len(seeds))
    dev = "cuda:0"
    mid = (0.5 * sum(args.cup_x), 0.5 * sum(args.cup_y))
    cup_usd = cfg.scene.cup_usd or "cup_handover.usda"     # --thin_cup = cli.REAL_CUP_USD (3 mm wall, soft contact)

    def hook(env_cfg):
        env_cfg.scene.cup = cup_cfg(mid, z=table + 0.001, hollow=True, usd=cup_usd)
        if args.cup_solver_iters is not None:
            sp = env_cfg.scene.cup.spawn
            env_cfg.scene.cup.spawn = sp.replace(rigid_props=sp.rigid_props.replace(
                solver_position_iteration_count=args.cup_solver_iters))
        env_cfg.scene.cam_over = CameraCfg(
            prim_path="{ENV_REGEX_NS}/cam_over", update_period=0.0, height=VID_H, width=VID_W, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.01, 50.0)))

    scene = PickCubeScene(n, dev, cfg.cube, cfg.scene, cfg_hook=hook)
    isc, org = scene.unwrapped.scene, scene.origins
    cup = isc["cup"]
    # overview camera: from the far right of the table, looking back at the cup and the left hand
    isc["cam_over"].set_world_poses_from_view(org + torch.tensor([mid[0] + 0.55, mid[1] - 0.60, table + 0.38], device=dev),
                                              org + torch.tensor([mid[0], mid[1], table + 0.12], device=dev))
    ik = ArmIK(scene.robot, "l", dev, locked_joints=() if args.free_joint3 else cfg.ik.locked_joints,
               max_joint_step=cfg.ik.max_joint_step, damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)

    if args.grip_effort is not None:
        scene.robot.write_joint_effort_limit_to_sim(args.grip_effort, joint_ids=scene.grip_ids["l"][:1])
    pen = None
    if args.penetration:
        from real2sim.tasks.cup_grasp_prompt.wall_penetration import WallPenetration
        pen = WallPenetration(scene, cup, wall=0.003 if "w3mm" in cup_usd else 0.012)
        print(f"[CUPGRASP] penetration points per gripper body: {pen.summary}", flush=True)

    def over_image():
        return isc["cam_over"].data.output["rgb"][..., :3]

    def place_cups(cxy):
        scene.reset(torch.tensor([BLOCK_PARK] * n, device=dev))
        pos = torch.cat([torch.tensor(cxy, dtype=torch.float32, device=dev),
                         torch.full((n, 1), table + 0.001, device=dev)], -1) + org
        cup.write_root_pose_to_sim(torch.cat([pos, torch.tensor([1.0, 0, 0, 0], device=dev).expand(n, 4)], -1))
        cup.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev))
        scene.set_gripper_targets("l", torch.full((n,), args.grip_open, device=dev))
        for _ in range(20):
            scene.step()

    if args.probe_gripper:
        place_cups(np.tile(np.array([[0.30, -0.25]], dtype=np.float32), (n, 1)))     # cup out of the hand's way
        print("[CUPGRASP] gripper probe: command -> measured finger joint, fingertip-link gap (mm)", flush=True)
        for q in (0.0, 0.157, 0.30, 0.45, 0.53, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.14, 1.40):
            scene.set_gripper_targets("l", torch.full((n,), q, device=dev))
            for _ in range(25):
                scene.step()
            tips = scene.robot.data.body_pos_w[0, ik.tip_ids]
            print(f"[CUPGRASP] probe cmd {q:.3f} -> joint {float(scene.gripper_joint1('l')[0]):.3f}, "
                  f"tip gap {float(torch.linalg.norm(tips[0] - tips[1])) * 1000:.1f} mm", flush=True)
        return

    src, sha, consts, params = load_program(args.program)
    import ast
    for node in ast.walk(ast.parse(src)):
        nm = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        if nm is not None and nm.startswith("_"):
            raise SystemExit(f"[CUPGRASP] rejected: name '{nm}' starts with '_'")
    sched = CapScheduler({"l": ik}, scene, cfg.grasp, cfg.success, cfg.scene.fps, dev, src, params, consts,
                         torch.Generator(device=dev).manual_seed(0), 0, obj=cup, grip_close={"l": GRIP_FULL})
    sched.grip_open["l"][:] = args.grip_open
    fps = cfg.scene.fps
    print(f"[CUPGRASP] {len(seeds)} seeds, {n} envs, program {os.path.basename(args.program)} sha {sha}, cup x {tuple(args.cup_x)} "
          f"y {tuple(args.cup_y)}, cup {cup_usd}, grip effort {args.grip_effort or 'cfg'}, table {table:.4f}, joint3 {'free' if args.free_joint3 else 'locked'}", flush=True)
    results, sheets = [], {}
    t0 = time.time()
    for b0 in range(0, len(seeds), n):
        bs = seeds[b0:b0 + n]; k = len(bs)
        rngs = [np.random.default_rng(s) for s in bs] + [np.random.default_rng(0)] * (n - k)
        cxy = np.array([[r.uniform(*args.cup_x), r.uniform(*args.cup_y)] for r in rngs], dtype=np.float32)
        place_cups(cxy)
        cup_z0 = cup.data.root_pos_w[:, 2].clone()
        sched.batch = b0 // n                      # the program's rng depends only on the seed's position in its batch
        sched.start(table, obj_z0=cup_z0)
        wraps = []
        for i in range(n):
            wraps.append(NeutralCupAPI(sched.apis[i]))
            sched.gens[i] = instantiate(sched.src, sched.draws, i)(wraps[i], RNG(sched.seed * 1_000_003 + sched.batch * 4099 + i))
        if args.snapshot and b0 == 0:
            tp, tq = ik.tcp_pose_w()
            print(f"[CUPGRASP] start TCP env0: pos {(tp[0] - org[0]).cpu().numpy().round(4).tolist()} quat "
                  f"{tq[0].cpu().numpy().round(4).tolist()} finger {float(scene.gripper_joint1('l')[0]):.3f} cup "
                  f"{(cup.data.root_pos_w[0] - org[0]).cpu().numpy().round(4).tolist()}", flush=True)
            a, b = scene.head_image()[0].cpu().numpy().astype(np.uint8), over_image()[0].cpu().numpy().astype(np.uint8)
            Image.fromarray(a).save(args.snapshot.replace(".png", "_head.png"))
            Image.fromarray(b).save(args.snapshot.replace(".png", "_overview.png"))
        ret_tick = np.full(n, -1)
        log = []                                   # per tick: (n, 15) = tcp pos 3, quat 4, cup pos 3, quat 4, finger 1
        frames = [[] for _ in range(n)]; vid = [[] for _ in range(n)]
        pen_log = {"visual": [], "collision": []}      # per tick: (depth (n,), body index (n,))

        def state():
            tp, tq = ik.tcp_pose_w()
            return torch.cat([tp - org, tq, cup.data.root_pos_w - org, cup.data.root_quat_w,
                              scene.gripper_joint1("l")[:, None]], -1).cpu().numpy()

        for tick in range(args.max_ticks + args.hold_ticks + 1):
            if tick == args.max_ticks:             # still running at the cap: TIMEOUT, the hand keeps its last command
                sched.done[:] = True
            pos, quat, grip, _tag = sched.targets()["l"]
            ret_tick = np.where((ret_tick < 0) & sched.done, tick, ret_tick)
            qa = ik.step(pos, quat)
            qj, mask = sched.joint_targets("l")
            scene.set_arm_targets("l", torch.where(mask[:, None], qj, qa))
            scene.set_gripper_targets("l", grip)
            st = state(); log.append(st)
            live = [i for i in range(k) if ret_tick[i] < 0 or tick <= ret_tick[i] + args.hold_ticks]
            if args.video and live:
                head, over = scene.head_image().cpu().numpy(), over_image().cpu().numpy()
                for i in live:
                    vid[i].append((tick, float(st[i, 9] - table), head[i], over[i]))
            if (args.sheet or args.sheet_all) and tick % SHEET_EVERY == 0 and live:
                over = over_image().cpu().numpy()
                for i in live:
                    frames[i].append((tick, over[i]))
            scene.step()
            sched.advance()
            if pen is not None:
                for kind, (dep, body) in pen.depth().items():
                    pen_log[kind].append((dep.cpu().numpy(), body.cpu().numpy()))
            if (ret_tick[:k] >= 0).all() and tick >= ret_tick[:k].max() + args.hold_ticks:
                break
        log.append(state())
        L = np.stack(log)                          # (T, n, 15)
        if args.sheet or args.sheet_all:
            over = over_image().cpu().numpy()
            for i in range(k):
                frames[i].append((len(log) - 1, over[i]))
        for i, s in enumerate(bs):
            info = sched.info(i); r = info["program_result"]
            finished = r.get("status") not in ("TIMEOUT", "PROGRAM_ERROR")
            e = min(int(ret_tick[i]) + args.hold_ticks, len(L) - 1)
            rise = L[:, i, 9] - L[0, i, 9]
            ups = np.array([quat_to_mat(q)[2, 2] for q in L[: e + 1, i, 10:14]])
            tilt = np.degrees(np.arccos(np.clip(ups, -1, 1)))
            off = np.flatnonzero(rise[: e + 1] >= LIFT_OFF)
            grasp, pushed = None, float(np.linalg.norm(L[e, i, 7:9] - L[0, i, 7:9]))
            if len(off):
                t_off = int(off[0])
                grasp = {"tick": t_off, **describe_grasp(L[t_off, i, 0:3], L[t_off, i, 3:7], L[t_off, i, 7:10],
                                                         L[t_off, i, 10:14], L[t_off, i, 14])}
                pushed = float(np.linalg.norm(L[t_off, i, 7:9] - L[0, i, 7:9]))
            end_h = float(L[e, i, 9] - table)
            at_hand = tcp_to_axis(L[e, i, 0:3], L[e, i, 7:10], L[e, i, 10:14]) <= IN_HAND
            ok = bool(finished and end_h >= args.lift_min and at_hand)
            knocked = bool(not ok and tilt.max() >= KNOCKED_DEG)   # the "grasp" is then only the hand's pose as the cup tipped
            pen_res = {}
            if pen is not None:
                for kind, rows in pen_log.items():
                    dep = np.array([r_[0][i] for r_ in rows[: e + 1]]); t_max = int(dep.argmax())
                    pen_res[f"{kind}_in_wall_mm"] = round(float(max(dep.max(), 0.0)) * 1000, 1)
                    pen_res[f"{kind}_in_wall_body"] = pen.names[int(rows[t_max][1][i])]
                    pen_res[f"{kind}_in_wall_tick"] = t_max
                    pen_res[f"{kind}_ticks_over_3mm"] = int((dep > 0.003).sum())
            results.append({"seed": s, "success": ok, **pen_res, "cup_xy": [round(float(v), 4) for v in cxy[i]],
                            "end_cup_height_cm": round(end_h * 100, 1), "end_cup_tilt_deg": round(float(tilt[-1]), 1),
                            "cup_at_hand": bool(at_hand), "knocked_over": knocked, "max_cup_height_cm": round(float(rise[: e + 1].max()) * 100, 1),
                            "max_cup_tilt_deg": round(float(tilt.max()), 1), "pushed_before_lift_cm": round(pushed * 100, 1),
                            "grasp": grasp, "ticks": int(ret_tick[i]), "program_result": r, "skills": info["skills"],
                            "log": wraps[i]._log})
            if args.sheet_all or (args.sheet and not sheets and (not ok or s == seeds[-1])):
                sheets[s] = frames[i]
            if args.video:
                g = "cup knocked over" if knocked else grasp["label"] if grasp else "the cup never left the table"
                write_video(vid[i], os.path.join(args.out, f"video_seed{s}.mp4"),
                            f"seed {s}: {'PICKED' if ok else 'FAIL'} ({g})", fps)
        print(f"[CUPGRASP] batch {b0 // n + 1}: {sum(x['success'] for x in results)}/{len(results)} ok, "
              f"{time.time() - t0:.0f} s", flush=True)
    labels = {}
    for x in results:
        lab = "cup knocked over" if x["knocked_over"] else x["grasp"]["label"] if x["grasp"] else "never lifted"
        labels[lab] = labels.get(lab, 0) + 1
    lifted = [x for x in results if x["grasp"] and not x["knocked_over"]]      # the grasp medians: held cups only
    med = lambda key, rows: round(float(np.median([x[key] for x in rows])), 1) if rows else None   # noqa: E731
    medg = lambda key: round(float(np.median([x["grasp"][key] for x in lifted])), 1) if lifted else None   # noqa: E731
    summary = {"program": args.program, "sha": sha, "cup_usd": cup_usd, "grip_effort": args.grip_effort, "physics_hz": args.physics_hz, "cup_solver_iters": args.cup_solver_iters, "n": len(results), "successes": sum(x["success"] for x in results),
               "lifted_off_table": len(lifted), "knocked_over": sum(x["knocked_over"] for x in results), "grasp_labels": labels,
               "median_from_above_deg": medg("from_above_deg"), "median_height_cm": medg("height_cm"),
               "median_off_axis_cm": medg("off_axis_cm"), "median_finger_q": medg("finger_q"),
               "median_pushed_before_lift_cm": med("pushed_before_lift_cm", results),
               "median_max_tilt_deg": med("max_cup_tilt_deg", results),
               "median_seconds_success": round(float(np.median([x["ticks"] for x in results if x["success"]])) / fps, 1)
               if any(x["success"] for x in results) else None,
               **({"median_visual_in_wall_mm": med("visual_in_wall_mm", results), "max_visual_in_wall_mm": max(x["visual_in_wall_mm"] for x in results),
                   "median_collision_in_wall_mm": med("collision_in_wall_mm", results),
                   "max_collision_in_wall_mm": max(x["collision_in_wall_mm"] for x in results)} if args.penetration else {}),
               "cup_x": list(args.cup_x), "cup_y": list(args.cup_y), "table_top": table, "lift_min": args.lift_min,
               "max_ticks": args.max_ticks, "hold_ticks": args.hold_ticks, "free_joint3": args.free_joint3}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"summary": summary, "episodes": results}, f, indent=1, default=str)
    for s, fr in sheets.items():
        lab = f"episode {seeds.index(s) + 1}" if args.agent_result else f"seed {s}"
        write_sheet(fr, os.path.join(args.out, f"sheet_seed{s}.png"), lab, fps)
    if args.agent_result:
        write_agent_result(results, sheets, args.agent_result, fps)
    print(f"[CUPGRASP] {summary['successes']}/{summary['n']} picked; grasps {labels} -> {args.out}/results.json", flush=True)


def write_agent_result(results, sheets, path, fps):
    """What the agent sees after a trial: episodes numbered 1..N (no seeds), what happened to the cup, its program's own
    return value and log, every motion call's outcome; the contact sheet is copied as contact_sheet.png next to it."""
    import shutil
    eps = []
    for j, e in enumerate(results):
        r = {k: v for k, v in e["program_result"].items() if k != "ticks"}
        if "traceback" in r:      # only the agent's own frames, no host paths
            tb = str(r["traceback"]).rstrip().split("\n")
            r["traceback"] = "\n".join([ln for ln in tb if ln.strip().startswith('File "<program>"')] + tb[-1:])
        eps.append({"episode": j + 1, "success": e["success"], "cup_start_xy_m": e["cup_xy"],
                    "cup_end": {"bottom_above_table_cm": e["end_cup_height_cm"], "tilt_deg": e["end_cup_tilt_deg"],
                                "at_the_hand": e["cup_at_hand"]},
                    "cup_highest_cm": e["max_cup_height_cm"], "cup_largest_tilt_deg": e["max_cup_tilt_deg"],
                    "cup_slid_on_table_cm": e["pushed_before_lift_cm"], "seconds": round(e["ticks"] / fps, 1),
                    "program_returned": r, "motion_calls": [{k: v for k, v in c.items() if k != "tag"} for c in e["skills"]],
                    "log": e["log"]})
    sheet_ep = None
    for s in sheets:
        sheet_ep = next(j + 1 for j, e in enumerate(results) if e["seed"] == s)
    out = {"picked": f"{sum(e['success'] for e in results)} of {len(results)}", "contact_sheet_episode": sheet_ep,
           "episodes": eps}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)
    for s in sheets:
        shutil.copy(os.path.join(args.out, f"sheet_seed{s}.png"), os.path.join(os.path.dirname(path), "contact_sheet.png"))


def write_video(frames, path, title, fps, h=360):
    """Head camera | overview camera, one frame per tick, with the cup's live height; 1 s hold on the last frame."""
    import imageio.v3 as iio
    if not frames:
        return
    out = []
    for tick, cz, head, over in frames:
        a = Image.fromarray(head.astype(np.uint8)); a = a.resize((round(a.width * h / a.height), h))
        b = Image.fromarray(over.astype(np.uint8)); b = b.resize((round(b.width * h / b.height), h))
        im = Image.new("RGB", (a.width + b.width + 6, h + 28), (255, 255, 255))
        im.paste(a, (0, 28)); im.paste(b, (a.width + 6, 28))
        ImageDraw.Draw(im).text((6, 7), f"{title}   t = {tick / fps:4.1f} s   cup {cz * 100:5.1f} cm above the table",
                                fill=(0, 0, 0))
        out.append(np.asarray(im))
    out += [out[-1]] * fps
    H2, W2 = out[0].shape[0] // 2 * 2, out[0].shape[1] // 2 * 2
    iio.imwrite(path, np.stack([f[:H2, :W2] for f in out]), fps=fps, codec="libx264")


def write_sheet(frames, path, title, fps, cols=6, w=320):
    if not frames:
        return
    h0, w0 = frames[0][1].shape[:2]
    h = round(h0 * w / w0)
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for j, (tick, img) in enumerate(frames):
        tile = Image.fromarray(img.astype(np.uint8)).resize((w, h))
        ImageDraw.Draw(tile).text((4, 4), f"{title}  t={tick / fps:.1f}s", fill=(255, 0, 0))
        sheet.paste(tile, ((j % cols) * w, (j // cols) * h))
    sheet.save(path)


if __name__ == "__main__":
    main()
    print("[CUPGRASP] done", flush=True)
    os._exit(0)
