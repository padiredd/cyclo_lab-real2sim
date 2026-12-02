"""Compare a sim replay (replay.py) with the real recording it replayed: joints, gripper, hand path, object, cameras.

For every episode in <run_dir> (ep<i>/sim_drive.npz, sim_pose.npz, drive_*.mp4, pose_*.mp4) against
<episodes_dir>/ep<i>/episode.npz (extract.py) and the real videos:

  joints   per joint: RMS and max |sim - real| of the measured positions, and the timing shift that best lines the sim
           up with the real joint (negative = the sim moves EARLIER than the real robot), with the RMS left after it
  gripper  where the fingers stop on the object: median joint1 position while the close command is held (command
           within 20 % of its peak above the open command), sim vs real, per hand
  hand     distance between the sim and real fingertip midpoints over the episode (real = the pose pass, i.e. the real
           measured joints through the sim's kinematics)
  object   sim object lift (max, end) and tilt, and the real hand's lift after the close as the real reference;
           success per task: rod_pick lifted >= 5 cm at the end; block_pick lifted >= max(2 cm, half the real hand's
           lift); cup_basket placed = the cup ends upright (< 25 deg) standing on the upturned basket's base
  cameras  pose pass (no dynamics, before the first close): mean |real - sim| per pixel and mean colour per camera

Writes ep<i>/report.json, ep<i>/joints.png, ep<i>/hand_object.png, ep<i>/compare_drive.mp4, ep<i>/compare_pose.mp4 and
summary.json + summary.md. Run dirs written by the container are root-owned, so outputs go to --out
(default: <parent of run_dir>_compare/<run name>, e.g. rod_pick_runs/baseline -> rod_pick_runs_compare/baseline).

Usage (host, replay-tools venv):
    python real2sim/replay_test/compare.py <episodes_dir> <run_dir> [--out DIR] [--no_video]
"""
import argparse
import json
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

JOINTS = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"]
          + [f"arm_r_joint{i + 1}" for i in range(7)] + ["gripper_r_joint1"])
CAMS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist")
SHIFTS = np.arange(-0.30, 0.301, 0.01)  # s
BASKET_HEIGHT, BASKET_BASE_HALF = 0.0826, 0.1225  # m (tasks/cup_basket/cup_basket_config.py)


def read_video(path):
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            return frames
        frames.append(f)  # BGR


# ------------------------------------------------------------------------------------------------ numbers
def joint_stats(t, sim, real):
    err = sim - real
    best = min((np.sqrt(np.mean((np.interp(t + s, t, sim) - real) ** 2)), s) for s in SHIFTS)
    return {"rms_mrad": 1e3 * float(np.sqrt(np.mean(err ** 2))), "max_mrad": 1e3 * float(np.abs(err).max()),
            "best_shift_ms": 1e3 * float(best[1]), "rms_after_shift_mrad": 1e3 * float(best[0])}


def squeeze_window(cmd_t, cmd_g):
    """Times when the gripper is commanded closed: command >= open + 0.8 (peak - open). None if it never closes."""
    lo, hi = float(cmd_g.min()), float(cmd_g.max())
    if hi - lo < 0.25:
        return None
    return cmd_t[cmd_g >= lo + 0.8 * (hi - lo)]


def closed_position(t, g, window):
    """Median gripper joint1 position at the squeeze-window times (fingers on the object); nan if there is none."""
    if window is None or len(window) == 0:
        return float("nan")
    return float(np.median(np.interp(window, t, g)))


def hold_p2p(t, g, window, settle=0.3):
    """Finger motion while holding: peak-to-peak (mrad) of gripper joint1 over the squeeze window after its first
    settle s (lift and carry included). The real gripper holds to about one encoder tick (1.5 mrad) on the block and
    the cup. nan without a window."""
    if window is None or len(window) == 0:
        return float("nan")
    w = window[window >= window[0] + settle]
    if len(w) < 2:
        return float("nan")
    x = np.interp(w, t, g)
    return 1e3 * float(x.max() - x.min())


def tilt_deg(quats, q0):
    """Angle (deg) between the object's long axis now and at the start (object axis = its local z)."""
    def axis(q):
        w, x, y, z = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    a0 = axis(q0)
    return np.degrees([np.arccos(np.clip(abs(axis(q) @ a0), -1, 1)) for q in quats])


def objects_of(drive):
    """(names, (T, n, 7) poses) from a drive log; runs made before the task objects were added logged only "rod"."""
    if "obj" in drive:
        return [str(n) for n in drive["obj_names"]], drive["obj"]
    return ["rod"], drive["rod"][:, None]


def cup_placed(cup, basket):
    """Cup pose (7,) and basket pose (7,) at the end -> (placed, details): upright, bottom on the basket's base, inside."""
    tilt = float(tilt_deg(cup[None, 3:], np.array([1.0, 0, 0, 0]))[0])
    bottom = cup[2] - basket[2] + BASKET_HEIGHT          # basket root = its base (top when upside down)
    dxy = np.abs(cup[:2] - basket[:2])
    ok = bool(tilt < 25 and abs(bottom - BASKET_HEIGHT) < 0.025 and (dxy < BASKET_BASE_HALF).all())
    return ok, {"cup_tilt_end_deg": tilt, "cup_bottom_above_basket_base_cm": 100 * float(bottom - BASKET_HEIGHT),
                "cup_from_basket_centre_cm": (100 * dxy).round(1).tolist()}


def episode_report(ep_npz, drive, pose, task):
    js_t, js_q = ep_npz["js_t"], ep_npz["js_q"]
    t = drive["t"]
    rep = {"duration_s": float(t[-1]), "t_close_s": float(pose["t_close"]), "joints": {}}
    for k, name in enumerate(JOINTS):
        rep["joints"][name] = joint_stats(t, drive["q"][:, k], np.interp(t, js_t, js_q[:, k]))
    arms = [rep["joints"][j] for j in JOINTS if j.startswith("arm_") and not j.endswith("joint3")]
    rep["arm_summary"] = {k: float(np.median([a[k] for a in arms])) for k in arms[0]}
    rep["gripper"] = {}
    for k, side in ((7, "l"), (15, "r")):
        win = squeeze_window(ep_npz["cmd_t"], ep_npz["cmd_q"][:, k])
        win = None if win is None else win[(win >= t[0]) & (win <= t[-1])]
        real = closed_position(js_t, js_q[:, k], win)
        sim = closed_position(t, drive["q"][:, k], win)
        rep["gripper"][side] = {"real_stop": real, "sim_stop": sim, "sim_minus_real": sim - real,
                                "real_hold_p2p_mrad": hold_p2p(js_t, js_q[:, k], win),
                                "sim_hold_p2p_mrad": hold_p2p(t, drive["q"][:, k], win)}
    # hand path: real fingertips = pose pass (real measured joints, sim kinematics)
    real_tips = np.stack([np.stack([np.interp(t, pose["t"], pose["tips"][:, s, c]) for c in range(3)], 1)
                          for s in range(2)], 1)
    dist = np.linalg.norm(drive["tips"] - real_tips, axis=2)  # (T, 2)
    rep["hand_mm"] = {side: {"median": 1e3 * float(np.median(dist[:, s])), "max": 1e3 * float(dist[:, s].max())}
                      for s, side in enumerate(("l", "r"))}
    # object (the first one is the one picked: rod, block, cup)
    names, obj = objects_of(drive)
    lift = obj[:, 0, 2] - obj[0, 0, 2]
    after = t >= rep["t_close_s"]
    if not after.any():                       # never closed (an aborted episode): measure over the whole episode
        after = np.ones_like(after)
    real_hand_lift = real_tips[:, 0, 2] - real_tips[after, 0, 2].min()
    sim_hand_lift = drive["tips"][:, 0, 2] - drive["tips"][after, 0, 2].min()
    rep["object"] = {
        "name": names[0],
        "sim_lift_max_cm": 100 * float(lift.max()), "sim_lift_end_cm": 100 * float(lift[-1]),
        "sim_tilt_end_deg": float(tilt_deg(obj[-1:, 0, 3:], obj[0, 0, 3:])[0]),
        "real_hand_lift_end_cm": 100 * float(real_hand_lift[-1]),
        "real_hand_lift_max_cm": 100 * float(real_hand_lift[after].max()),
        "sim_hand_lift_end_cm": 100 * float(sim_hand_lift[-1]),
    }
    if task == "cup_basket":
        ok, details = cup_placed(obj[-1, 0], obj[-1, names.index("basket")])
        rep["object"].update(details, sim_lifted=bool(lift.max() >= 0.05), sim_success=ok)
    elif task == "block_pick":
        rep["object"]["sim_success"] = bool(lift[-1] >= max(0.02, 0.5 * real_hand_lift[-1]))
    else:
        rep["object"]["sim_success"] = bool(lift[-1] >= 0.05)
    rep["object"]["sim_picked"] = rep["object"]["sim_success"]  # old name
    # real reference: the real gripper was commanded closed and held (a squeeze window exists); an aborted episode that
    # never closes (block ep 8) did not pick either. (The cup rim pinch stops near fully closed, 1.10-1.14.)
    g = rep["gripper"]["l"]["real_stop"]
    rep["object"]["real_grasped"] = bool(np.isfinite(g))
    return rep, real_tips, lift


def camera_stats(real_frames, real_t, sim_frames, sim_t):
    """Mean |real - sim| (0-255) and mean RGB of each, over the pose-pass frames (nearest real frame per sim frame)."""
    diffs, real_rgb, sim_rgb = [], [], []
    for im, ts in zip(sim_frames, sim_t):
        r = real_frames[int(np.argmin(np.abs(real_t - ts)))]
        if r.shape != im.shape:
            return {"error": f"shape real {r.shape} vs sim {im.shape}"}
        diffs.append(np.abs(r.astype(np.int16) - im.astype(np.int16)).mean())
        real_rgb.append(r.reshape(-1, 3).mean(0)[::-1])
        sim_rgb.append(im.reshape(-1, 3).mean(0)[::-1])
    return {"mean_abs_diff": float(np.mean(diffs)), "real_mean_rgb": np.mean(real_rgb, 0).round(1).tolist(),
            "sim_mean_rgb": np.mean(sim_rgb, 0).round(1).tolist(), "frames": len(diffs)}


# ------------------------------------------------------------------------------------------------ figures
def plot_joints(path, ep_npz, drive, title):
    fig, axes = plt.subplots(4, 4, figsize=(18, 11), sharex=True)
    t = drive["t"]
    for k, (ax, name) in enumerate(zip(axes.T.flat, JOINTS)):
        ax.plot(ep_npz["cmd_t"], ep_npz["cmd_q"][:, k], color="0.7", lw=1, label="command")
        ax.plot(ep_npz["js_t"], ep_npz["js_q"][:, k], color="k", lw=1.4, label="real")
        ax.plot(t, drive["q"][:, k], color="tab:red", lw=1.2, label="sim")
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("t (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def plot_hand_object(path, drive, real_tips, lift, t_close, title):
    t = drive["t"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for c, lab in enumerate("xyz"):
        axes[0].plot(t, 100 * real_tips[:, 0, c], color="k", lw=1.3, label=f"real {lab}" if c == 0 else None)
        axes[0].plot(t, 100 * drive["tips"][:, 0, c], color="tab:red", lw=1.1, label="sim" if c == 0 else None)
        axes[0].text(t[-1], 100 * real_tips[-1, 0, c], f" {lab}", va="center")
    axes[0].set_title("left fingertip midpoint (cm, env frame)")
    axes[0].legend(fontsize=8)
    dist = 1000 * np.linalg.norm(drive["tips"] - real_tips, axis=2)
    axes[1].plot(t, dist[:, 0], label="left")
    axes[1].plot(t, dist[:, 1], label="right")
    axes[1].set_title("sim vs real fingertip distance (mm)")
    axes[1].legend(fontsize=8)
    axes[2].plot(t, 100 * lift, color="tab:red", label="sim object lift (cup: its bottom)")
    after = t >= t_close
    if not after.any():
        after = np.ones_like(after)
    axes[2].plot(t[after], 100 * (real_tips[after, 0, 2] - real_tips[after, 0, 2].min()), color="k", ls="--",
                 label="real hand lift (after close)")
    axes[2].set_title("lift (cm)")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.axvline(t_close, color="0.6", ls=":")
        ax.grid(alpha=0.3)
        ax.set_xlabel("t (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def label(im, text):
    cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def row(frames_by_cam, tag, ts):
    """One row: head (scaled to 424 high) | left wrist | right wrist."""
    head = cv2.resize(frames_by_cam["cam_left_head"], (758, 424))
    out = np.concatenate([head, frames_by_cam["cam_left_wrist"], frames_by_cam["cam_right_wrist"]], axis=1)
    return label(out.copy(), f"{tag}  t={ts:5.2f}s")


def write_compare_video(path, real, real_t, sim, sim_t, blend=False):
    """Rows real / sim (/ 50-50 blend) at the sim frame times, the nearest real frame per camera."""
    h, w = 424 * (3 if blend else 2), 758 + 240 + 240
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    n = min(len(sim_t), *(len(sim[c]) for c in CAMS))
    for i, ts in enumerate(sim_t[:n]):
        r = {c: real[c][int(np.argmin(np.abs(real_t[c] - ts)))] for c in CAMS}
        s = {c: sim[c][i] for c in CAMS}
        rows = [row(r, "REAL", ts), row(s, "SIM", ts)]
        if blend:
            rows.append(row({c: cv2.addWeighted(r[c], 0.5, s[c], 0.5, 0) for c in CAMS}, "50/50", ts))
        vw.write(np.concatenate(rows, axis=0))
    vw.release()


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes")
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--pose_from", default=None,
                    help="Run dir whose pose pass to use (a run made with --passes drive only; the pose pass depends only on"
                         " the scene's looks and kinematics, not on the dynamics settings).")
    a = ap.parse_args()
    run = os.path.normpath(a.run)
    out_root = a.out or os.path.join(os.path.dirname(run) + "_compare", os.path.basename(run))
    pose_run = a.pose_from or a.run
    task = json.load(open(os.path.join(a.run, "config.json"))).get("task", "rod_pick")
    eps = sorted(int(d[2:]) for d in os.listdir(a.run) if d.startswith("ep") and
                 os.path.exists(os.path.join(a.run, d, "drive_cam_right_wrist.mp4")) and
                 os.path.exists(os.path.join(pose_run, d, "pose_cam_right_wrist.mp4")))
    reports = {}
    for ep in eps:
        ep_npz = np.load(os.path.join(a.episodes, f"ep{ep}", "episode.npz"))
        meta = json.loads(str(ep_npz["meta"]))
        rd = os.path.join(a.run, f"ep{ep}")
        pd = os.path.join(pose_run, f"ep{ep}")
        drive, pose = np.load(os.path.join(rd, "sim_drive.npz")), np.load(os.path.join(pd, "sim_pose.npz"))
        od = os.path.join(out_root, f"ep{ep}")
        os.makedirs(od, exist_ok=True)
        rep, real_tips, lift = episode_report(ep_npz, drive, pose, task)
        real = {c: read_video(meta["videos"][c]) for c in CAMS}
        real_t = {c: ep_npz[f"{c}_t"][:len(real[c])] for c in CAMS}
        pose_frames = {c: read_video(os.path.join(pd, f"pose_{c}.mp4")) for c in CAMS}
        rep["cameras_pose_pass"] = {c: camera_stats(real[c], real_t[c], pose_frames[c], pose["frame_t"]) for c in CAMS}
        title = f"{meta['dataset']} ep {ep}"
        plot_joints(os.path.join(od, "joints.png"), ep_npz, drive, title + ": joints (grey command, black real, red sim)")
        plot_hand_object(os.path.join(od, "hand_object.png"), drive, real_tips, lift, rep["t_close_s"], title)
        if not a.no_video:
            drive_frames = {c: read_video(os.path.join(rd, f"drive_{c}.mp4")) for c in CAMS}
            write_compare_video(os.path.join(od, "compare_drive.mp4"), real, real_t, drive_frames, drive["frame_t"])
            write_compare_video(os.path.join(od, "compare_pose.mp4"), real, real_t, pose_frames, pose["frame_t"],
                                blend=True)
        json.dump(rep, open(os.path.join(od, "report.json"), "w"), indent=1)
        reports[ep] = rep
        g = rep["gripper"]["l"]
        print(f"ep {ep}: arm rms {rep['arm_summary']['rms_mrad']:.1f} mrad, shift {rep['arm_summary']['best_shift_ms']:+.0f} ms "
              f"-> {rep['arm_summary']['rms_after_shift_mrad']:.1f}; gripper_l stop sim {g['sim_stop']:.3f} real "
              f"{g['real_stop']:.3f}; hand {rep['hand_mm']['l']['median']:.1f}/{rep['hand_mm']['l']['max']:.1f} mm; "
              f"object lift end {rep['object']['sim_lift_end_cm']:.1f} cm (real hand {rep['object']['real_hand_lift_end_cm']:.1f}), "
              f"success {rep['object']['sim_success']}; "
              f"head diff {rep['cameras_pose_pass']['cam_left_head'].get('mean_abs_diff', float('nan')):.1f}", flush=True)
    write_summary(out_root, reports, task)


def write_summary(out_root, reports, task="rod_pick"):
    eps = sorted(reports)
    med = lambda xs: float(np.nanmedian(xs)) if len(xs) else float("nan")  # noqa: E731
    s = {
        "episodes": eps,
        "arm_rms_mrad": med([reports[e]["arm_summary"]["rms_mrad"] for e in eps]),
        "arm_best_shift_ms": med([reports[e]["arm_summary"]["best_shift_ms"] for e in eps]),
        "arm_rms_after_shift_mrad": med([reports[e]["arm_summary"]["rms_after_shift_mrad"] for e in eps]),
        "gripper_l_stop_sim_minus_real": med([reports[e]["gripper"]["l"]["sim_minus_real"] for e in eps]),
        "gripper_l_hold_p2p_mrad_real": med([reports[e]["gripper"]["l"].get("real_hold_p2p_mrad", np.nan) for e in eps]),
        "gripper_l_hold_p2p_mrad_sim": med([reports[e]["gripper"]["l"].get("sim_hold_p2p_mrad", np.nan) for e in eps]),
        "hand_l_median_mm": med([reports[e]["hand_mm"]["l"]["median"] for e in eps]),
        "hand_l_max_mm": med([reports[e]["hand_mm"]["l"]["max"] for e in eps]),
        "gripper_r_stop_sim_minus_real": med([reports[e]["gripper"]["r"]["sim_minus_real"] for e in eps]),
        "hand_r_median_mm": med([reports[e]["hand_mm"]["r"]["median"] for e in eps]),
        "sim_success": sum(reports[e]["object"]["sim_success"] for e in eps),
        "real_grasped": sum(reports[e]["object"].get("real_grasped", True) for e in eps),
        "sim_success_where_real_grasped": sum(reports[e]["object"]["sim_success"] and reports[e]["object"].get("real_grasped", True)
                                              for e in eps),
        "sim_lifted": sum(reports[e]["object"]["sim_lift_max_cm"] >= 5 for e in eps),
        "camera_mean_abs_diff": {c: med([reports[e]["cameras_pose_pass"][c].get("mean_abs_diff", np.nan) for e in eps])
                                 for c in CAMS},
    }
    json.dump({"summary": s, "per_episode": reports}, open(os.path.join(out_root, "summary.json"), "w"), indent=1)
    success = {"rod_pick": "picked", "block_pick": "picked", "cup_basket": "placed"}[task]
    two = task == "cup_basket"   # both hands work: show the right gripper and hand too
    lines = ["| ep | arm RMS (mrad) | sim timing (ms) | RMS after shift | L gripper stop sim / real | "
             + ("R gripper stop sim / real | " if two else "") + "L hand median / max (mm) | "
             + ("R hand median / max (mm) | " if two else "") + "object lift max / end (cm) | " + success
             + " | head / L wrist / R wrist pixel diff |", "|" + "---|" * (11 if two else 9)]
    for e in eps:
        r = reports[e]
        cam = r["cameras_pose_pass"]
        g, h = r["gripper"], r["hand_mm"]
        lines.append(
            f"| {e} | {r['arm_summary']['rms_mrad']:.1f} | {r['arm_summary']['best_shift_ms']:+.0f} | "
            f"{r['arm_summary']['rms_after_shift_mrad']:.1f} | {g['l']['sim_stop']:.3f} / {g['l']['real_stop']:.3f} | "
            + (f"{g['r']['sim_stop']:.3f} / {g['r']['real_stop']:.3f} | " if two else "")
            + f"{h['l']['median']:.1f} / {h['l']['max']:.1f} | "
            + (f"{h['r']['median']:.1f} / {h['r']['max']:.1f} | " if two else "")
            + f"{r['object']['sim_lift_max_cm']:.1f} / {r['object']['sim_lift_end_cm']:.1f} | "
            f"{'yes' if r['object']['sim_success'] else 'NO'} | "
            + " / ".join(f"{cam[c].get('mean_abs_diff', float('nan')):.1f}" for c in CAMS) + " |")
    lines += ["", f"Median over {len(eps)} episodes: arm RMS {s['arm_rms_mrad']:.1f} mrad, sim timing "
              f"{s['arm_best_shift_ms']:+.0f} ms (negative = sim early), RMS after that shift {s['arm_rms_after_shift_mrad']:.1f}; "
              f"left gripper stops {s['gripper_l_stop_sim_minus_real']:+.3f} rad off real (finger motion while "
              f"holding {s['gripper_l_hold_p2p_mrad_sim']:.1f} mrad sim / {s['gripper_l_hold_p2p_mrad_real']:.1f} real); left hand "
              f"{s['hand_l_median_mm']:.1f} mm median / {s['hand_l_max_mm']:.1f} mm max off real; "
              + (f"right gripper stops {s['gripper_r_stop_sim_minus_real']:+.3f} rad off real, right hand "
                 f"{s['hand_r_median_mm']:.1f} mm median off real; lifted {s['sim_lifted']}/{len(eps)}; " if two else "")
              + f"{success} in sim {s['sim_success']}/{len(eps)}; the real gripper closed on the object in "
              f"{s['real_grasped']}/{len(eps)}, of those {s['sim_success_where_real_grasped']} {success} in sim."]
    open(os.path.join(out_root, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
