"""Run a code-as-policy program that closes the BOTTOM drawer of the mesh drawer unit (left arm), on a fixed list of seeds.

Host-side runner for the drawer-close task (README.md): the scripted reference check, the agents' sim trials, and the
final scoring all go through this file, so every program is judged by the same code.

Scene: --real_setup robot/table, the drawer unit ON the table at --unit_xy (default 0.80, 0.0), yaw 180 (front faces the
robot), frame fixed. Each episode = one seed: the bottom drawer starts open by U(--open_range) drawn from that seed alone
(numpy default_rng(seed)), the top and middle drawers start shut. The pick-cube block is parked out of the way on the
right side of the table.
Program view (api, see common/cap/skills.py): the usual perception + motion skills, plus
    api.part("drawer_front")   pose of the bottom drawer's front strip: position = centre of its outer face, orientation =
                               the unit frame (its +x axis points OUT of the drawer, toward the robot; z up)
    api.value("drawer_open")   (3,) openings of the top, middle, bottom drawers (m, 0 = shut, TRAVEL = fully out)
    api.part("unit")           the unit's frame: origin on the table top under the unit's centre, +x = out of the front
Success (per episode): the program finished (no timeout / error), bottom drawer <= --close_tol from shut, top and middle
<= --other_tol.

Outputs in --out: results.json (per-seed results + summary), and with --sheet a head-camera contact sheet (one frame per
second) of the first failed episode (or the first episode if none failed).

Usage (repo root):
  real2sim/run.sh --gpu 5 --name drawer_ref real2sim/tasks/drawer_close/run_drawer.py --real_setup \
      --program real2sim/tasks/drawer_close/programs/close_ref_fwd.py --seeds 1-16 --num_envs 16 \
      --out data_local/outputs/real2sim/tasks/drawer_close/ref_fwd --sheet
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
from real2sim.common.cli import add_preset_args, apply_real_sim_args, expand_presets
import argparse
import json
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--program", required=True)
parser.add_argument("--seeds", required=True, help="Episode seeds: '1-16' or '3,5,9' (one episode per seed).")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--out", required=True)
parser.add_argument("--unit_xy", type=float, nargs=2, default=(0.80, 0.0))
parser.add_argument("--open_range", type=float, nargs=2, default=(0.05, 0.22), help="Bottom drawer start opening (m).")
parser.add_argument("--close_tol", type=float, default=0.01)
parser.add_argument("--other_tol", type=float, default=0.005)
parser.add_argument("--max_ticks", type=int, default=300, help="Episode cap (15 Hz ticks).")
parser.add_argument("--const", nargs="*", default=[], help="NAME=VALUE overrides of the program's UPPERCASE constants "
                    "(the edited copy is saved as <out>/program_used.py and that is what runs).")
parser.add_argument("--sheet", action="store_true", help="Write a head-camera contact sheet of one episode.")
parser.add_argument("--sheet_all", action="store_true", help="One contact sheet per episode.")
parser.add_argument("--neutral", action="store_true", help="Give the program the agents' NeutralAPI (neutral_api.py) instead of "
                    "CapAPI, and reject names/attributes starting with '_'.")
parser.add_argument("--agent_result", default=None, help="Also write the agent-facing result (trimmed, numbered episodes) here; "
                    "with --sheet the contact sheet is copied next to it as contact_sheet.png.")
parser.add_argument("--snapshot", default=None, help="Save the head-camera image at the start of the first episode here.")
parser.add_argument("--video", action="store_true", help="Write <out>/video_seed<S>.mp4 per episode: head camera | a side "
                    "camera on the drawer, every tick (keep --num_envs small: all frames are held in memory).")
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

from real2sim.assets.drawer_unit.drawer_assets import JOINTS, TRAVEL, drawer_unit_cfg  # noqa: E402
from real2sim.common.arm_ik import ArmIK  # noqa: E402
from real2sim.common.cap.program import load_program  # noqa: E402
from real2sim.common.cap.scheduler import CapScheduler  # noqa: E402
from real2sim.common.collect_config import SCANNED_TABLE_TOP, BoardConfig, CollectConfig, table_raise_for_inches  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402

# bottom drawer's front strip, outer-face centre, in the drawer body's frame (build_drawer_usd.py: basket depth 0.300,
# lip set 6 mm in front of the mesh, 2 mm thick, 22 mm tall, top flush with the basket top 0.125)
LIP_LOCAL = (0.150 + 0.006 + 0.002, 0.0, 0.125 - 0.011)
VID_W, VID_H = 640, 480
BLOCK_PARK = (0.30, -0.45, 0.0)   # pick-cube block parked on the right side of the table


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def quat_apply(q, v):
    """(N, 4) wxyz, (N, 3) -> (N, 3)."""
    w, xyz = q[:, :1], q[:, 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def main():
    seeds = parse_seeds(args.seeds)
    os.makedirs(args.out, exist_ok=True)
    cfg = CollectConfig(arm="l")
    cfg.scene.head_camera = True
    cfg.scene.robot = args.robot
    cfg.scene.cad_gripper = args.cad_gripper
    if args.wrist_calib: cfg.scene.wrist_calib = os.path.abspath(args.wrist_calib)
    apply_real_sim_args(args, cfg.scene)
    if args.table_in is not None: cfg.scene.table_raise = table_raise_for_inches(args.table_in)
    if args.board: cfg.scene.board = BoardConfig()
    table = SCANNED_TABLE_TOP + cfg.scene.table_raise
    n = min(args.num_envs, len(seeds))
    dev = "cuda:0"

    def hook(env_cfg):
        env_cfg.scene.drawer_unit = drawer_unit_cfg(tuple(args.unit_xy), yaw_deg=180.0, z=table, fixed=True)
        if args.video:
            import isaaclab.sim as sim_utils
            from isaaclab.sensors import CameraCfg
            env_cfg.scene.cam_side = CameraCfg(
                prim_path="{ENV_REGEX_NS}/cam_side", update_period=0.0, height=VID_H, width=VID_W, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.01, 50.0)))

    scene = PickCubeScene(n, dev, cfg.cube, cfg.scene, cfg_hook=hook)
    unit = scene.unwrapped.scene["drawer_unit"]
    if args.video:   # from the robot's right, level with the drawers, looking across the unit's front
        ux, uy = args.unit_xy
        eye = torch.tensor([ux - 0.30, uy - 0.95, table + 0.55], device=dev)
        tgt = torch.tensor([ux - 0.22, uy, table + 0.20], device=dev)
        scene.unwrapped.scene["cam_side"].set_world_poses_from_view(scene.origins + eye, scene.origins + tgt)
    jid = [unit.joint_names.index(j) for j in JOINTS]
    bid = unit.find_bodies("DrawerBottom")[0][0]
    side = "l"
    ik = ArmIK(scene.robot, side, dev, locked_joints=cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
               damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)
    lip_local = torch.tensor(LIP_LOCAL, device=dev).expand(n, 3)

    def extra_state():
        bq = unit.data.body_quat_w[:, bid]
        lip = unit.data.body_pos_w[:, bid] + quat_apply(bq, lip_local) - scene.origins
        uq = unit.data.root_quat_w
        upos = unit.data.root_pos_w - scene.origins
        return {"drawer_front": torch.cat([lip, uq], -1), "unit": torch.cat([upos, uq], -1),
                "drawer_open": unit.data.joint_pos[:, jid]}

    prog = args.program
    if args.const:
        import re
        text = open(prog).read()
        for kv in args.const:
            k, v = kv.split("=", 1)
            text, cnt = re.subn(rf"^{k} = [^#\n]*", f"{k} = {v}  ", text, count=1, flags=re.M)
            assert cnt == 1, f"--const {k}: no top-level '{k} = ...' line in {prog}"
        prog = os.path.join(args.out, "program_used.py")
        with open(prog, "w") as f:
            f.write(text)
    if args.neutral:
        import ast
        for node in ast.walk(ast.parse(open(prog).read())):
            nm = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
            if nm is not None and nm.startswith("_"):
                raise SystemExit(f"[DRAWER] rejected: name '{nm}' starts with '_'")
    src, sha, consts, params = load_program(prog)
    gen = torch.Generator(device=dev).manual_seed(0)
    sched = CapScheduler({side: ik}, scene, cfg.grasp, cfg.success, cfg.scene.fps, dev, src, params, consts, gen, 0,
                         extra_state=extra_state)
    print(f"[DRAWER] {len(seeds)} seeds, {n} envs, program {os.path.basename(args.program)} sha {sha}, unit at "
          f"{tuple(args.unit_xy)} on table {table:.4f}", flush=True)
    results, sheets = [], {}
    t0 = time.time()
    for b0 in range(0, len(seeds), n):
        bs = seeds[b0:b0 + n]
        k = len(bs)
        opens = [float(np.random.default_rng(s).uniform(*args.open_range)) for s in bs] + [0.0] * (n - k)
        park = torch.tensor([BLOCK_PARK] * n, device=dev)
        scene.reset(park)
        q = torch.zeros(n, unit.num_joints, device=dev)
        q[:, jid[2]] = torch.tensor(opens, device=dev)
        unit.write_joint_state_to_sim(q, torch.zeros_like(q)); unit.reset()
        for _ in range(4):
            scene.step()
        open0 = unit.data.joint_pos[:, jid].cpu().numpy()
        sched.batch = b0 // n                      # program rng depends only on the seed's position in its batch
        sched.start(table)
        wraps = [None] * n
        if args.neutral:
            from real2sim.common.cap.program import instantiate
            from real2sim.common.cap.skills import RNG
            from real2sim.tasks.drawer_close.neutral_api import NeutralAPI
            for i in range(n):
                wraps[i] = NeutralAPI(sched.apis[i])
                fn = instantiate(sched.src, sched.draws, i)
                sched.gens[i] = fn(wraps[i], RNG(sched.seed * 1_000_003 + sched.batch * 4099 + i))
        if args.snapshot and b0 == 0:
            Image.fromarray(scene.head_image()[0].cpu().numpy().astype(np.uint8)).save(args.snapshot)
        frames = [[] for _ in range(n)]
        vid = [[] for _ in range(n)]
        min_open = open0[:, 2].copy()
        max_open = open0[:, 2].copy()          # furthest the bottom drawer was pulled out (knocked open on the way in)
        shut_tick = np.full(n, -1)             # first tick the bottom drawer is within close_tol of shut
        end_open = np.full((n, 3), np.nan)     # drawer openings at the tick each program returned (success is judged there)
        for tick in range(args.max_ticks):
            pos, quat, grip, _tag = sched.targets()[side]
            newly = sched.done & np.isnan(end_open[:, 0])
            if newly.any():
                end_open[newly] = unit.data.joint_pos[:, jid].cpu().numpy()[newly]
            qa = ik.step(pos, quat)
            qj, mask = sched.joint_targets(side)
            qa = torch.where(mask[:, None], qj, qa)
            scene.set_arm_targets(side, qa)
            scene.set_gripper_targets(side, grip)
            if args.video:
                head = scene.head_image().cpu().numpy()
                side_img = scene.unwrapped.scene["cam_side"].data.output["rgb"][..., :3].cpu().numpy()
                op = unit.data.joint_pos[:, jid[2]].cpu().numpy()
                for i in range(k):
                    vid[i].append((tick, op[i], head[i], side_img[i]))
            if (args.sheet or args.sheet_all) and tick % cfg.scene.fps == 0:
                img = scene.head_image().cpu().numpy()
                for i in range(k):
                    frames[i].append((tick, img[i]))
            scene.step()
            sched.advance()
            ob = unit.data.joint_pos[:, jid[2]].cpu().numpy()
            min_open = np.minimum(min_open, ob)
            max_open = np.maximum(max_open, ob)
            shut_tick = np.where((shut_tick < 0) & (ob <= args.close_tol), tick + 1, shut_tick)
            if sched.done[:k].all():
                break
        if args.sheet or args.sheet_all:
            img = scene.head_image().cpu().numpy()
            for i in range(k):
                frames[i].append((sched.tick, img[i]))
        open1 = unit.data.joint_pos[:, jid].cpu().numpy()
        open1 = np.where(np.isnan(end_open), open1, end_open)    # timed-out episodes: the state at the cap
        for i, s in enumerate(bs):
            info = sched.info(i)
            r = info["program_result"]
            finished = r.get("status") not in ("TIMEOUT", "PROGRAM_ERROR")
            ok = bool(finished and open1[i, 2] <= args.close_tol and open1[i, 0] <= args.other_tol
                      and open1[i, 1] <= args.other_tol)
            results.append({"seed": s, "success": ok, "start_open_m": round(float(open0[i, 2]), 4),
                            "final_open_m": [round(float(v), 4) for v in open1[i]],
                            "min_bottom_open_m": round(float(min_open[i]), 4),
                            "max_bottom_open_m": round(float(max_open[i]), 4),
                            "ticks": int(r.get("ticks", sched.tick)), "ticks_to_shut": int(shut_tick[i]), "program_result": r, "skills": info["skills"],
                            "log": wraps[i]._log if wraps[i] is not None else []})
            if args.sheet_all or (args.sheet and not sheets and (not ok or s == seeds[-1])):
                sheets[s] = frames[i]
            if args.video:
                write_video(vid[i], os.path.join(args.out, f"video_seed{s}.mp4"),
                            f"seed {s}: start {open0[i, 2] * 100:.1f} cm open -> {open1[i, 2] * 100:.1f} cm "
                            f"({'CLOSED' if ok else 'FAIL'})", cfg.scene.fps)
        done = sum(x["success"] for x in results)
        print(f"[DRAWER] batch {b0 // n + 1}: {done}/{len(results)} ok, {time.time() - t0:.0f} s", flush=True)
    summary = {"program": args.program, "const": args.const, "sha": sha, "n": len(results), "successes": sum(x["success"] for x in results),
               "unit_xy": list(args.unit_xy), "table_top": table, "open_range": list(args.open_range), "travel": TRAVEL,
               "close_tol": args.close_tol, "other_tol": args.other_tol, "max_ticks": args.max_ticks}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"summary": summary, "episodes": results}, f, indent=1, default=str)
    for s, fr in sheets.items():
        lab = f"episode {seeds.index(s) + 1}" if args.agent_result else f"seed {s}"
        write_sheet(fr, os.path.join(args.out, f"sheet_seed{s}.png"), lab)
    if args.agent_result:
        write_agent_result(results, sheets, args.agent_result)
    print(f"[DRAWER] {summary['successes']}/{summary['n']} closed -> {args.out}/results.json", flush=True)


def write_agent_result(results, sheets, path):
    """What the agent sees after a trial: episodes numbered 1..N (no seeds), openings in cm, its program's own return
    value and log, and every motion call's outcome; the contact sheet is copied as contact_sheet.png next to it."""
    import shutil
    eps = []
    for j, e in enumerate(results):
        r = {k: v for k, v in e["program_result"].items() if k != "ticks"}
        if "traceback" in r:      # only the agent's own frames, no host paths
            tb = str(r["traceback"]).rstrip().split("\n")
            r["traceback"] = "\n".join([ln for ln in tb if ln.strip().startswith('File "<program>"')] + tb[-1:])
        eps.append({"episode": j + 1, "success": e["success"], "start_bottom_open_cm": round(e["start_open_m"] * 100, 1),
                    "end_open_cm": {"top": round(e["final_open_m"][0] * 100, 1), "middle": round(e["final_open_m"][1] * 100, 1),
                                    "bottom": round(e["final_open_m"][2] * 100, 1)},
                    "seconds": round(e["ticks"] / 15, 1), "program_returned": r,
                    "motion_calls": [{k: v for k, v in c.items() if k != "tag"} for c in e["skills"]], "log": e["log"]})
    sheet_ep = None
    for s in sheets:
        sheet_ep = next(j + 1 for j, e in enumerate(results) if e["seed"] == s)
    out = {"closed": f"{sum(e['success'] for e in results)} of {len(results)}", "contact_sheet_episode": sheet_ep,
           "episodes": eps}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)
    for s in sheets:
        shutil.copy(os.path.join(args.out, f"sheet_seed{s}.png"), os.path.join(os.path.dirname(path), "contact_sheet.png"))


def write_video(frames, path, title, fps, h=360):
    """Head camera | side camera, one frame per tick, with the live bottom-drawer opening; 1 s hold on the last frame."""
    import imageio.v3 as iio
    out = []
    for tick, op, head, side in frames:
        a = Image.fromarray(head.astype(np.uint8)); a = a.resize((round(a.width * h / a.height), h))
        b = Image.fromarray(side.astype(np.uint8)); b = b.resize((round(b.width * h / b.height), h))
        im = Image.new("RGB", (a.width + b.width + 6, h + 28), (255, 255, 255))
        im.paste(a, (0, 28)); im.paste(b, (a.width + 6, 28))
        ImageDraw.Draw(im).text((6, 7), f"{title}    t = {tick / fps:4.1f} s    bottom drawer open {op * 100:5.1f} cm",
                                fill=(0, 0, 0))
        out.append(np.asarray(im))
    out += [out[-1]] * fps
    w = out[0].shape[1] // 2 * 2
    iio.imwrite(path, np.stack([f[: out[0].shape[0] // 2 * 2, :w] for f in out]), fps=fps, codec="libx264")


def write_sheet(frames, path, title, cols=5, w=320):
    if not frames:
        return
    h0, w0 = frames[0][1].shape[:2]
    h = round(h0 * w / w0)
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for j, (tick, img) in enumerate(frames):
        tile = Image.fromarray(img.astype(np.uint8)).resize((w, h))
        ImageDraw.Draw(tile).text((4, 4), f"{title}  t={tick / 15:.1f}s", fill=(255, 0, 0))
        sheet.paste(tile, ((j % cols) * w, (j // cols) * h))
    sheet.save(path)


if __name__ == "__main__":
    main()
    print("[DRAWER] done", flush=True)
    os._exit(0)
