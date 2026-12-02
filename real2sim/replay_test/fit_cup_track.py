"""Measure how the REAL cup sits in the left hand while it is carried, from the real camera frames, and compare it with
where the sim cup sits in a replay at the same moments (the cup's counterpart of fit_rod_track.py).

For --frames moments between the left pinch (+1 s, the cup is up) and the right hand's close, the sim robot is set to the
real measured joints of that moment and the cup's full pose (position + orientation; the cup is round, so the turn about
its own axis does not matter) is found so its silhouette matches the real blue pixels in all three cameras (pooled IoU,
cross-entropy search started from the replay's cup pose at that moment, or from the previous moment's fit when the
replay's cup is no longer near the hand). Both poses are then written in the left hand's frame (arm_l_link7) at the real
joints: the cup's rim centre relative to the fingertip midpoint, and the cup axis, so real and sim can be compared
directly: how deep the pinch sits below the rim, which way and how far the cup hangs.

Usage (container, repo root):
    real2sim/run.sh --gpu 4 --name cup_track real2sim/replay_test/fit_cup_track.py --episodes data_local/replay_test/cup_basket \
        --params data_local/replay_test/params/cup_v3_measured.json --sim_run data_local/replay_test/cup_basket_runs/cup_v3_measured \
        --ep 0 1 5 10 --out data_local/replay_test/cup_track
Writes <out>/track.json {episode: [{t, real: {...}, sim: {...}}]} and <out>/ep<i>_track.jpg (rows = moments; real frame
with the real cup outline yellow, the fitted cup magenta, the replay's cup green).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", required=True)
parser.add_argument("--ep", type=int, nargs="+", required=True)
parser.add_argument("--sim_run", required=True, help="Replay run dir (sim_drive.npz) whose cup pose starts each search.")
parser.add_argument("--out", required=True)
parser.add_argument("--params", default=None)
parser.add_argument("--num_envs", type=int, default=12)
parser.add_argument("--frames", type=int, default=5)
parser.add_argument("--iters", type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import math
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_inv, quat_mul

from fit_common import CAMS, REAL_MASKS, ObjectRig, frame_at, outline
from sim_scene import load_params

CUP_HEIGHT = 0.15875   # m, the handover cup (rim centre = root + height along the cup axis)
Z = torch.tensor([0.0, 0.0, 1.0])


def events(d):
    """(left close, left open, right close) command times: the gripper commands crossing half their range."""
    def edges(k):
        g = d["cmd_q"][:, k]
        lo, hi = g.min(), g.max()
        on = g > lo + 0.5 * (hi - lo)
        return [float(d["cmd_t"][i + 1]) for i in np.flatnonzero(np.diff(on.astype(int)))]
    L, R = edges(7), edges(15)
    return L[0], (L[1] if len(L) > 1 else float(d["js_t"][-1])), (R[0] if R else float(d["js_t"][-1]))


def in_hand(cup7, hand7, tips):
    """Cup pose (7,) in the hand frame: rim centre relative to the fingertip midpoint and the cup axis, both in the
    arm_l_link7 frame; plus the angle between the cup axis and world up."""
    cup7, hand7 = torch.as_tensor(cup7, dtype=torch.float32), torch.as_tensor(hand7, dtype=torch.float32)
    axis = quat_apply(cup7[None, 3:], Z[None])[0]
    rim = cup7[:3] + CUP_HEIGHT * axis
    qi = quat_inv(hand7[None, 3:])
    rim_h = quat_apply(qi, (rim - tips)[None])[0]
    axis_h = quat_apply(qi, axis[None])[0]
    return {"rim_from_tips_mm": (rim_h * 1000).round().tolist(), "axis_in_hand": axis_h.numpy().round(3).tolist(),
            "tilt_from_up_deg": round(math.degrees(math.acos(float(axis[2].clamp(-1, 1)))), 1)}


def main():
    p = load_params(args_cli.params)
    os.makedirs(args_cli.out, exist_ok=True)
    rig = ObjectRig(p, "cup_basket", args_cli.device, args_cli.num_envs, {})
    n, dev = rig.n, rig.device
    gen = torch.Generator().manual_seed(0)
    _, _, cup_key, _ = next(k for k in rig.keys if k[0] == "cup")

    def render_cup(pose7):
        rig.place_pose7("cup", pose7)
        return rig.render()

    def score(cands, q19, real):
        rig.set_robot(q19)
        sim = render_cup(cands)
        i = u = 0
        for c in CAMS:
            m = sim[c]["cup"]
            i = i + (m & real[c]).flatten(1).sum(-1).float()
            u = u + (m | real[c]).flatten(1).sum(-1).float()
        return i / u.clamp(min=1)

    def perturb(base, k, std):
        """k candidates around base (7,): position noise (std[:3] m) and a rotation (rotation vector, std[3:] deg)."""
        dp = torch.randn(k, 3, generator=gen) * std[:3]
        rv = torch.randn(k, 3, generator=gen) * torch.deg2rad(std[3:])
        ang = rv.norm(dim=-1).clamp(min=1e-9)
        dq = quat_from_angle_axis(ang, rv / ang[:, None])
        q = quat_mul(dq, base[3:].expand(k, -1))
        return torch.cat([base[:3] + dp, q], -1)

    out = {}
    with torch.inference_mode():
        for ep in args_cli.ep:
            d = np.load(os.path.join(args_cli.episodes, f"ep{ep}", "episode.npz"))
            meta = json.loads(str(d["meta"]))
            drive = np.load(os.path.join(args_cli.sim_run, f"ep{ep}", "sim_drive.npz"))
            t_lc, t_lo, t_rc = events(d)
            times = np.linspace(t_lc + 1.0, min(t_rc, t_lo) - 0.1, args_cli.frames)
            track, rows, prev = [], [], None
            for t in times:
                q19 = np.array([np.interp(t, d["js_t"], d["js_q"][:, k]) for k in range(19)])
                real, imgs = {}, {}
                for c in CAMS:
                    f = frame_at(meta["videos"][c], int(np.argmin(np.abs(d[f"{c}_t"] - t))))
                    imgs[c] = f
                    m = REAL_MASKS["cup"](f)
                    if c == "cam_left_head":
                        m[:60] = False
                    real[c] = torch.from_numpy(m)[None].to(dev)
                rig.set_robot(q19)
                rig.place_pose7("cup", torch.zeros(n, 7, device=dev) + torch.tensor([50.0, 50, 0, 1, 0, 0, 0], device=dev))
                rig.render()                                   # update body poses at the real joints
                hand7 = rig.body_pose("arm_l_link7")[0].cpu()
                tips = rig.body_pose("gripper_l_rh_p12_rn_[lr]2")[:, :3].mean(0).cpu()
                sim7 = torch.tensor(drive["obj"][int(np.argmin(np.abs(drive["t"] - t))), 0], dtype=torch.float32)
                sim_rim = sim7[:3] + CUP_HEIGHT * quat_apply(sim7[None, 3:], Z[None])[0]
                sim_near = float((sim_rim - tips).norm()) < 0.08     # the replay's cup rim is still at the fingertips
                start = sim7 if (sim_near or prev is None) else prev
                best = start.clone()
                best_s = score(best[None].expand(n, -1).to(dev), q19, real)[0].item()
                std = torch.tensor([0.02, 0.02, 0.02, 15.0, 15.0, 15.0])
                mean = best.clone()
                for _ in range(args_cli.iters):
                    cands = torch.cat([best[None], perturb(mean, n - 1, std)])
                    s = score(cands.to(dev), q19, real).cpu()
                    if s.max().item() >= best_s:
                        best_s, best = s.max().item(), cands[s.argmax()].clone()
                    elite = cands[s.topk(4).indices]
                    mean = torch.cat([elite[:, :3].mean(0), best[3:]])
                    std = torch.cat([(elite[:, :3].std(0) + 0.001).minimum(std[:3]), (std[3:] * 0.8).clamp(min=1.0)])
                prev = best
                sim_iou = score(sim7[None].expand(n, -1).to(dev), q19, real)[0].item()
                rec = {"t": round(float(t), 2), "iou": round(best_s, 3),
                       "real": {"pose": best.numpy().round(4).tolist(), **in_hand(best, hand7, tips)},
                       "sim": {"pose": sim7.numpy().round(4).tolist(), "iou_at_sim_pose": round(sim_iou, 3),
                               "near_hand": sim_near, **in_hand(sim7, hand7, tips)}}
                track.append(rec)
                print(f"[TRACK] ep {ep} t={t:.2f}: real rim from tips {rec['real']['rim_from_tips_mm']} mm, tilt "
                      f"{rec['real']['tilt_from_up_deg']} (IoU {best_s:.2f}) | sim rim {rec['sim']['rim_from_tips_mm']} mm, "
                      f"tilt {rec['sim']['tilt_from_up_deg']} (IoU {sim_iou:.2f}{'' if sim_near else ', not in hand'})",
                      flush=True)
                fit_m = render_cup(best[None].expand(n, -1).to(dev))
                sim_m = render_cup(sim7[None].expand(n, -1).to(dev))
                cells = []
                for c in CAMS:
                    im = imgs[c].copy()
                    im[outline(real[c][0].cpu().numpy())] = (0, 255, 255)
                    im[outline(sim_m[c]["cup"][0].cpu().numpy())] = (0, 255, 0)
                    im[outline(fit_m[c]["cup"][0].cpu().numpy())] = (255, 0, 255)
                    cells.append(cv2.resize(im, (758, 424)) if c == "cam_left_head" else im)
                rows.append(np.concatenate(cells, axis=1))
            out[str(ep)] = track
            cv2.imwrite(os.path.join(args_cli.out, f"ep{ep}_track.jpg"), np.concatenate(rows, axis=0),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            json.dump(out, open(os.path.join(args_cli.out, "track.json"), "w"), indent=1)
    print("[TRACK] done", flush=True)
    rig.env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
