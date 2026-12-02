"""Run a code-as-policy program for the cup + middle-drawer whole-arm task (README.md) on a fixed list of seeds.

Host-side runner (reference check, agent trials, evaluation, videos), the cup_drawer counterpart of
drawer_close/run_drawer.py. Scene (--real_setup): the drawer unit on the robot's left at --unit_xy, yaw -90 (drawers
slide out along -y), fixed; per seed (numpy default_rng(seed)): the MIDDLE drawer starts open U(--open_range), the
others shut; the hollow cup stands at --cup_xy + U(+-cup_jitter) with --n_beads beads inside (settled before the
program starts). Only the left arm moves (lift and base are fixed in this robot model).
Program view (CapAPI, common/cap/skills.py; the object is the cup): api.cube() = the cup's pose (bottom centre, z up),
plus extra state
    api.part("drawer_front")  middle drawer's front strip, outer-face centre; orientation = unit frame (x out of the drawer)
    api.value("drawer_open")  (3,) top, middle, bottom openings (m)
    api.part("unit")          unit frame (origin on the table under its centre)
    api.value("beads_in")     (1,) beads inside the cup now
    api.part("link3".."link7") arm link poses (elbow = link4, forearm = link5/6, wrist = link7)
Success (judged at the tick the program returns): middle drawer <= --close_tol from shut, top/bottom <= --other_tol,
the cup's axis point 4 cm up within 10 cm of the TCP and its bottom >= --lift_min above the table (in the hand, off the
table; replaces the "lifted above its start" rule now that the cup can start on top of the unit),
beads inside >= --beads_min, the cup lifted >= --lift_min above where it stood (still in the hand: a dropped cup is
back on the table; the finger-gap "held" check is recorded but not used, it cannot see a squeeze on the solid band).
Writes <out>/results.json; --video: <out>/video_seed<S>.mp4 (head camera | overview camera) per episode.
Usage: real2sim/run.sh --gpu 1 --name cupdrawer_ref real2sim/tasks/cup_drawer/run_cupdrawer.py --real_setup \
           --program real2sim/tasks/cup_drawer/programs/ref_side_sweep.py --seeds 1-8 --num_envs 8 --out <dir> --video
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root
from real2sim.common.cli import add_preset_args, apply_real_sim_args, expand_presets
import argparse
import json
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--program", required=True)
parser.add_argument("--seeds", required=True, help="'1-16' or '3,5,9'")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--out", required=True)
parser.add_argument("--unit_xy", type=float, nargs=2, default=(0.45, 0.65))
parser.add_argument("--open_range", type=float, nargs=2, default=(0.08, 0.18), help="middle drawer start opening (m)")
parser.add_argument("--cup_xy", type=float, nargs=2, default=(0.40, 0.10))
parser.add_argument("--cup_jitter", type=float, default=0.02)
parser.add_argument("--cup_z", type=float, default=0.0, help="cup bottom height above the table at the start (0.559 = on top of the unit)")
parser.add_argument("--n_beads", type=int, default=30)
parser.add_argument("--bead_r", type=float, default=0.005)
parser.add_argument("--beads_min", type=int, default=28)
parser.add_argument("--lift_min", type=float, default=0.02)
parser.add_argument("--close_tol", type=float, default=0.01)
parser.add_argument("--other_tol", type=float, default=0.005)
parser.add_argument("--grip_close", type=float, default=0.45, help="left close command (cup_basket's body squeeze on the grip band)")
parser.add_argument("--grip_rec", type=float, default=0.0, help="RECORD the left close as this value while executing --grip_close "
                    "(cup_basket's right-hand recipe: execute 0.50, record 0.70 = the real robot's maximum; the recorded "
                    "gripper command is mapped linearly from [open, grip_close] to [open, grip_rec]). 0 = off.")
parser.add_argument("--grip_open", type=float, default=0.157, help="left open command (0.157 = 95 mm pad gap, the cup task's)")
parser.add_argument("--free_joint3", action="store_true", help="IK may move arm joint 3 (ArmIK locks it by default)")
parser.add_argument("--max_ticks", type=int, default=600, help="episode cap (15 Hz): 40 s (the top pick + slow turn take ~25 s)")
parser.add_argument("--const", nargs="*", default=[], help="NAME=VALUE overrides of the program's constants")
parser.add_argument("--video", action="store_true")
parser.add_argument("--view_eye", type=float, nargs=3, default=(1.25, -0.35, 0.95), help="video overview camera eye (z above the table)")
parser.add_argument("--view_target", type=float, nargs=3, default=(0.45, 0.35, 0.40))
parser.add_argument("--record", action="store_true", help="Save episodes in the collectors' raw layout under <out>/episodes/ "
                    "(obs.npz state/action/... + wrist and head mp4s + meta.json), for to_lerobot / export_robotis_mcap")
parser.add_argument("--keep_failed", action="store_true", help="With --record: also save failed episodes (flagged)")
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
import isaaclab.utils.math as mu  # noqa: E402
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402

from real2sim.assets.drawer_unit.drawer_assets import JOINTS, drawer_unit_cfg  # noqa: E402
from real2sim.assets.objects.object_specs import ObjectConfig  # noqa: E402
from real2sim.assets.objects.objects import cup_cfg  # noqa: E402
from real2sim.common.arm_ik import ArmIK  # noqa: E402
from real2sim.common.cap.program import load_program  # noqa: E402
from real2sim.common.cap.scheduler import CapScheduler  # noqa: E402
from real2sim.common.collect_config import SCANNED_TABLE_TOP, BoardConfig, CollectConfig, table_raise_for_inches  # noqa: E402
from real2sim.common.recorder import EpisodeRecorder  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402

REC_ARRAYS = ("state", "action", "cube_pose", "tcp_pose", "tcp_target", "phase", "drawer_open", "beads_in")
REC_CAMS = {"cam_left_wrist": "cam_left_wrist.mp4", "cam_right_wrist": "cam_right_wrist.mp4", "cam_left_head": "cam_left_head.mp4"}
WRIST_KEYS = {"observation.images.rgb.cam_left_wrist": "cam_left_wrist", "observation.images.rgb.cam_right_wrist": "cam_right_wrist"}

LIP_LOCAL = (0.158, 0.0, 0.114)
# cup_handover.usda (assets/objects/geometry.CUP_HANDOVER): 6.25 in tall, solid collider up to the grip band top 0.050
# (a squeeze there holds; the thin wall slabs above let pads sink in), hollow above with 12 mm collider walls
CUP_H, CUP_RB, CUP_RT, CUP_SOLID_TOP, CUP_WALL = 0.15875, 0.0301625, 0.0458, 0.050, 0.012
VID_W, VID_H = 640, 480
LINKS = [f"arm_l_link{i}" for i in range(3, 8)]


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def bead_offsets(n, r):
    """Bead start positions relative to the cup's bottom centre: layers on a grid inside the bottom circle."""
    z0 = CUP_SOLID_TOP
    inner = CUP_RB + (CUP_RT - CUP_RB) * z0 / CUP_H - CUP_WALL - r - 0.002
    pts, z, layer = [], z0 + r + 0.004, 0
    while len(pts) < n:
        step = 2 * r + 0.001; off = (step / 2) * (layer % 2)
        for gx in np.arange(-inner, inner + 1e-9, step):
            for gy in np.arange(-inner, inner + 1e-9, step):
                if math.hypot(gx + off, gy + off) <= inner and len(pts) < n:
                    pts.append((gx + off, gy + off, z))
        z += 2 * r + 0.002; layer += 1
    return np.array(pts, dtype=np.float32)


def main():
    seeds = parse_seeds(args.seeds)
    os.makedirs(args.out, exist_ok=True)
    cfg = CollectConfig(arm="l"); cfg.scene.head_camera = True
    cfg.scene.robot = args.robot; cfg.scene.cad_gripper = args.cad_gripper
    if args.wrist_calib: cfg.scene.wrist_calib = os.path.abspath(args.wrist_calib)
    apply_real_sim_args(args, cfg.scene)
    if args.table_in is not None: cfg.scene.table_raise = table_raise_for_inches(args.table_in)
    if args.board: cfg.scene.board = BoardConfig()
    table = SCANNED_TABLE_TOP + cfg.scene.table_raise
    n = min(args.num_envs, len(seeds))
    dev = "cuda:0"
    boff = bead_offsets(args.n_beads, args.bead_r)

    def hook(env_cfg):
        env_cfg.scene.drawer_unit = drawer_unit_cfg(tuple(args.unit_xy), yaw_deg=-90.0, z=table, fixed=True)
        env_cfg.scene.cup = cup_cfg(tuple(args.cup_xy), z=table + args.cup_z + 0.001, hollow=True, usd="cup_handover.usda")
        env_cfg.scene.beads = RigidObjectCollectionCfg(rigid_objects={
            f"bead_{k}": RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Bead_{k}",
                spawn=sim_utils.SphereCfg(
                    radius=args.bead_r, rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.002), collision_props=sim_utils.CollisionPropertiesCfg(),
                    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.3, restitution=0.1),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.25, 0.1))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(args.cup_xy[0] + boff[k, 0], args.cup_xy[1] + boff[k, 1],
                                                               table + args.cup_z + boff[k, 2])))
            for k in range(args.n_beads)})
        if args.video:
            env_cfg.scene.cam_over = CameraCfg(
                prim_path="{ENV_REGEX_NS}/cam_over", update_period=0.0, height=VID_H, width=VID_W, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.01, 50.0)))

    scene = PickCubeScene(n, dev, cfg.cube, cfg.scene, cfg_hook=hook)
    isc, org = scene.unwrapped.scene, scene.origins
    unit, cup, beads = isc["drawer_unit"], isc["cup"], isc["beads"]
    if args.video:
        ve, vt = args.view_eye, args.view_target
        isc["cam_over"].set_world_poses_from_view(org + torch.tensor([ve[0], ve[1], table + ve[2]], device=dev),
                                                  org + torch.tensor([vt[0], vt[1], table + vt[2]], device=dev))
    jid = [unit.joint_names.index(j) for j in JOINTS]
    mid_body = unit.find_bodies("DrawerMiddle")[0][0]
    link_ids = scene.robot.find_bodies(LINKS, preserve_order=True)[0]
    ik = ArmIK(scene.robot, "l", dev, locked_joints=() if args.free_joint3 else ("joint3",),
               max_joint_step=cfg.ik.max_joint_step, damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)
    lip_local = torch.tensor(LIP_LOCAL, device=dev).expand(n, 3)

    def beads_inside():
        cp, cq = cup.data.root_pos_w, cup.data.root_quat_w
        b = beads.data.object_pos_w
        loc = mu.quat_apply(mu.quat_inv(cq)[:, None].expand(-1, b.shape[1], -1), b - cp[:, None])
        rr = torch.linalg.norm(loc[..., :2], dim=-1)
        lim = CUP_RB + (CUP_RT - CUP_RB) * (loc[..., 2] / CUP_H).clamp(0, 1)
        return ((loc[..., 2] > CUP_SOLID_TOP - 0.01) & (loc[..., 2] < CUP_H) & (rr < lim)).sum(-1)

    def extra_state():
        bq = unit.data.body_quat_w[:, mid_body]
        lip = unit.data.body_pos_w[:, mid_body] + mu.quat_apply(bq, lip_local) - org
        uq = unit.data.root_quat_w
        st = {"drawer_front": torch.cat([lip, uq], -1), "unit": torch.cat([unit.data.root_pos_w - org, uq], -1),
              "drawer_open": unit.data.joint_pos[:, jid], "beads_in": beads_inside()[:, None].float()}
        for nm, bid in zip(LINKS, link_ids):
            st[nm.replace("arm_l_", "")] = torch.cat([scene.robot.data.body_pos_w[:, bid] - org,
                                                      scene.robot.data.body_quat_w[:, bid]], -1)
        return st

    prog = args.program
    if args.const:
        import re
        text = open(prog).read()
        for kv in args.const:
            k, v = kv.split("=", 1)
            text, cnt = re.subn(rf"^{k} = [^#\n]*", f"{k} = {v}  ", text, count=1, flags=re.M)
            assert cnt == 1, f"--const {k}: no top-level '{k} = ...' line"
        prog = os.path.join(args.out, "program_used.py")
        open(prog, "w").write(text)
    src, sha, consts, params = load_program(prog)
    sched = CapScheduler({"l": ik}, scene, cfg.grasp, cfg.success, cfg.scene.fps, dev, src, params, consts,
                         torch.Generator(device=dev).manual_seed(0), 0, obj=cup, grip_close={"l": args.grip_close},
                         extra_state=extra_state)
    sched.grip_open["l"][:] = args.grip_open
    print(f"[CUPDRAWER] {len(seeds)} seeds, {n} envs, program {os.path.basename(args.program)} sha {sha}, unit "
          f"{tuple(args.unit_xy)}, table {table:.4f}, joint3 {'free' if args.free_joint3 else 'locked'}", flush=True)
    results = []
    rec = EpisodeRecorder(n, REC_CAMS, cfg.scene.fps, arrays=REC_ARRAYS) if args.record else None
    ep_id = 0
    t0 = time.time()
    for b0 in range(0, len(seeds), n):
        bs = seeds[b0:b0 + n]; k = len(bs)
        rngs = [np.random.default_rng(s) for s in bs] + [np.random.default_rng(0)] * (n - k)
        opens = [float(r.uniform(*args.open_range)) for r in rngs]
        cxy = np.array([[args.cup_xy[0] + r.uniform(-args.cup_jitter, args.cup_jitter),
                         args.cup_xy[1] + r.uniform(-args.cup_jitter, args.cup_jitter)] for r in rngs], dtype=np.float32)
        scene.reset(torch.tensor([[0.30, -0.45, 0.0]] * n, device=dev))
        q = torch.zeros(n, unit.num_joints, device=dev); q[:, jid[1]] = torch.tensor(opens, device=dev)
        unit.write_joint_state_to_sim(q, torch.zeros_like(q)); unit.reset()
        cpos = torch.cat([torch.tensor(cxy, device=dev), torch.full((n, 1), table + args.cup_z + 0.001, device=dev)], -1) + org
        cup.write_root_pose_to_sim(torch.cat([cpos, torch.tensor([1.0, 0, 0, 0], device=dev).expand(n, 4)], -1))
        cup.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev))
        bp = cpos[:, None] + torch.tensor(boff, device=dev)[None]
        beads.write_object_link_pose_to_sim(torch.cat([bp, torch.tensor([1.0, 0, 0, 0], device=dev).expand(n, args.n_beads, 4)], -1))
        beads.write_object_velocity_to_sim(torch.zeros(n, args.n_beads, 6, device=dev))
        for _ in range(45):
            scene.step()
        open0 = unit.data.joint_pos[:, jid].cpu().numpy()
        cup_z0 = cup.data.root_pos_w[:, 2].clone()
        beads0 = beads_inside().cpu().numpy()
        sched.batch = b0 // n
        sched.start(table, obj_z0=cup_z0)
        vid = [[] for _ in range(n)]
        if rec is not None:
            rec.clear()
        end = [None] * n
        max_tilt = np.zeros(n)
        for tick in range(args.max_ticks):
            pos, quat, grip, tag = sched.targets()["l"]
            for i in range(k):
                if sched.done[i] and end[i] is None:
                    end[i] = snapshot(i, unit, jid, cup, cup_z0, beads_inside, scene, ik, table)
            qa = ik.step(pos, quat)
            qj, mask = sched.joint_targets("l")
            scene.set_arm_targets("l", torch.where(mask[:, None], qj, qa))
            scene.set_gripper_targets("l", grip)
            if rec is not None:
                ids = [i for i in range(k) if end[i] is None]
                if ids:
                    tp, tq = ik.tcp_pose_w()
                    arr = {"state": scene.state22(), "action": scene.action16(),
                           "cube_pose": torch.cat([cup.data.root_pos_w - org, cup.data.root_quat_w], -1),
                           "tcp_pose": torch.cat([tp - org, tq], -1), "tcp_target": torch.cat([pos - org, quat], -1),
                           "phase": tag, "drawer_open": unit.data.joint_pos[:, jid], "beads_in": beads_inside()[:, None].float()}
                    if args.grip_rec > 0:          # executed as commanded; recorded rescaled to grip_rec (left = action col 7)
                        go = args.grip_open
                        arr["action"] = arr["action"].clone()
                        arr["action"][:, 7] = go + (grip - go) * (args.grip_rec - go) / (args.grip_close - go)
                    arr = {k2: v[ids].cpu().numpy() for k2, v in arr.items()}
                    wr = scene.wrist_images()
                    imgs = {WRIST_KEYS[k2]: v[ids].cpu().numpy() for k2, v in wr.items()}
                    imgs["cam_left_head"] = scene.head_image()[ids].cpu().numpy()
                    rec.add(ids, arr, imgs)
            if args.video:
                head = scene.head_image().cpu().numpy(); over = isc["cam_over"].data.output["rgb"][..., :3].cpu().numpy()
                op = unit.data.joint_pos[:, jid[1]].cpu().numpy(); bi = beads_inside().cpu().numpy()
                for i in range(k):
                    if end[i] is None:
                        vid[i].append((tick, op[i], int(bi[i]), head[i], over[i]))
            scene.step()
            sched.advance()
            up = mu.quat_apply(cup.data.root_quat_w, torch.tensor([[0.0, 0, 1.0]], device=dev).expand(n, 3))[:, 2]
            max_tilt = np.maximum(max_tilt, np.degrees(np.arccos(np.clip(up.cpu().numpy(), -1, 1))))
            if sched.done[:k].all() and all(end[i] is not None for i in range(k)):
                break
        for i, s in enumerate(bs):
            e = end[i] or snapshot(i, unit, jid, cup, cup_z0, beads_inside, scene, ik, table)
            info = sched.info(i); r = info["program_result"]
            finished = r.get("status") not in ("TIMEOUT", "PROGRAM_ERROR")
            ok = bool(finished and e["open"][1] <= args.close_tol and e["open"][0] <= args.other_tol
                      and e["open"][2] <= args.other_tol and e["beads_in"] >= args.beads_min
                      and e["cup_off_table"] >= args.lift_min and e["cup_tcp_dist"] <= 0.10)   # still at the hand,
            #                                                        off the table (the finger-gap check cannot see a squeeze)
            results.append({"seed": s, "success": ok, "start_open_m": round(float(open0[i, 1]), 4),
                            "cup_xy": cxy[i].round(4).tolist(), "beads_settled": int(beads0[i]), **e,
                            "max_cup_tilt_deg": round(float(max_tilt[i]), 1), "ticks": int(r.get("ticks", sched.tick)),
                            "program_result": r, "skills": info["skills"]})
            if rec is not None and (ok or args.keep_failed):
                rec.save(i, os.path.join(args.out, "episodes", f"episode_{ep_id:04d}"),
                         {"episode": ep_id, "seed": s, "success": ok, "arm": "l", "task": "cup_drawer",
                          "program": args.program, "program_sha": sha, "unit_xy": list(args.unit_xy), "unit_yaw_deg": -90.0,
                          "middle_drawer_start_open_m": round(float(open0[i, 1]), 4), "cup_xy": cxy[i].round(4).tolist(),
                          "table_top_z": table, "grip_open": args.grip_open, "grip_close_exec": args.grip_close,
                          "grip_close_recorded": args.grip_rec or args.grip_close, "cup_z": args.cup_z, **{k2: v for k2, v in results[-1].items() if k2 not in ("skills",)}})
                ep_id += 1
            if args.video:
                write_video(vid[i], os.path.join(args.out, f"video_seed{s}.mp4"),
                            f"seed {s}: {'SUCCESS' if ok else 'FAIL'}", cfg.scene.fps)
        print(f"[CUPDRAWER] batch {b0 // n + 1}: {sum(x['success'] for x in results)}/{len(results)} ok, "
              f"{time.time() - t0:.0f} s", flush=True)
    summary = {"program": args.program, "const": args.const, "sha": sha, "n": len(results),
               "successes": sum(x["success"] for x in results), "args": {k2: v for k2, v in vars(args).items()
                                                                         if not k2.startswith("_")}}
    json.dump({"summary": summary, "episodes": results}, open(os.path.join(args.out, "results.json"), "w"),
              indent=1, default=str)
    print(f"[CUPDRAWER] {summary['successes']}/{summary['n']} succeeded -> {args.out}/results.json", flush=True)


def snapshot(i, unit, jid, cup, cup_z0, beads_inside, scene, ik=None, table=None):
    """Task state of env i at the tick its program returned."""
    held = float(scene.gripper_joint1("l")[i]) < args.grip_close - 0.05
    tcp = ik.tcp_pose_w()[0][i] if ik is not None else cup.data.root_pos_w[i]
    axis_pt = cup.data.root_pos_w[i] + mu.quat_apply(cup.data.root_quat_w[i:i + 1], torch.tensor([[0.0, 0.0, 0.04]], device=tcp.device))[0]
    return {"open": [round(float(v), 4) for v in unit.data.joint_pos[i, jid]],
            "beads_in": int(beads_inside()[i]), "cup_lift": round(float(cup.data.root_pos_w[i, 2] - cup_z0[i]), 4),
            "held": bool(held), "cup_tcp_dist": round(float(torch.linalg.norm(axis_pt - tcp)), 4),
            "cup_off_table": round(float(cup.data.root_pos_w[i, 2] - scene.origins[i, 2] - table), 4) if table is not None else None}


def write_video(frames, path, title, fps, h=360):
    import imageio.v3 as iio
    if not frames:
        return
    out = []
    for tick, op, bi, head, over in frames:
        a = Image.fromarray(head.astype(np.uint8)); a = a.resize((round(a.width * h / a.height), h))
        b = Image.fromarray(over.astype(np.uint8)); b = b.resize((round(b.width * h / b.height), h))
        im = Image.new("RGB", (a.width + b.width + 6, h + 28), (255, 255, 255))
        im.paste(a, (0, 28)); im.paste(b, (a.width + 6, 28))
        ImageDraw.Draw(im).text((6, 7), f"{title}   t = {tick / fps:4.1f} s   middle drawer open {op * 100:5.1f} cm   "
                                f"beads in cup {bi}", fill=(0, 0, 0))
        out.append(np.asarray(im))
    out += [out[-1]] * fps
    H2, W2 = out[0].shape[0] // 2 * 2, out[0].shape[1] // 2 * 2
    iio.imwrite(path, np.stack([f[:H2, :W2] for f in out]), fps=fps, codec="libx264")


if __name__ == "__main__":
    main()
    print("[CUPDRAWER] done", flush=True)
    os._exit(0)
