"""Calibrate each wrist camera's mount from Omkar's real recordings.

For the first frame of each surveyed episode (survey_real_wrist.py -> real_wrist_survey/survey.json; handover-play
skipped: the rod fills the view), the CAD gripper (cad/step_meshes, dark parts only) is posed at that frame's recorded
gripper opening and projected into the real camera (robot.urdf mount, camera_info intrinsics + distortion). A 6-dof
correction of the camera pose in the camera_link frame (rotation vector, translation) is fitted per side by Nelder-Mead
so that the projected silhouette overlaps the real dark-gripper mask (max RGB < 45, rows >= 200 of the 424-row portrait
frame): objective = mean (1 - IoU). The correction is exported for Isaac Lab's CameraCfg.OffsetCfg (pos in the
camera_link frame, rot = correction * the opengl base rotation).
Run (host): data_local/.tools_venv/bin/python real2sim/assets/real_gripper/calibration/calibrate_wrist_cam.py [--frames N]
Output: real2sim/assets/real_gripper/wrist_calib/{left,right}.json, overlay_{left,right}.png (real frames with the projected outline, before
and after), summary on stdout
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import argparse
import io
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.realpath(__file__))
from real2sim.assets.real_gripper.cad.make_cad_layer import LINKS, MESHES, OUTER_BAR_GEARING, classify, load, to_base  # noqa: E402
from real2sim.assets.real_gripper.urdf_fk import URDF, link_pose, load as load_urdf  # noqa: E402

ROOT = "/mount/scratch4/omkar/datasets"
OUT = os.path.join(HERE, "..", "wrist_calib")
SURVEY = os.path.join(HERE, "real_wrist_survey", "survey.json")
DARK, ROW0 = 45, 200
# camera_l/r_link relative to link7 (robot.urdf, identical both sides) and the gripper base
CAM = {"camera_l_joint": ((0.108236, -0.021, -0.062552), (-1.57079632679, 1.66678943569, 0.0)),
       "camera_l_link_joint": ((0.01085, 0.009, 0.021), (0.0, 0.0, 0.0))}


def first_frame(mp4):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True).stdout
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")) if raw else None


def rotvec(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def gripper_parts():
    """{link: [tris in the link frame, m]} of the CAD's dark parts (the silver pins/plates are bright in the real frames)."""
    parts = json.load(open(os.path.join(MESHES, "parts.json")))
    body = max(parts, key=lambda p: p["triangles"])["file"]
    out = {}
    for p in parts:
        link, look = classify(p, body)
        if look != "Black":
            continue
        tris = (to_base(load(os.path.join(MESHES, p["file"]))) - np.array(LINKS[link])) * 0.001
        out.setdefault(link, []).append(tris)
    return {k: np.concatenate(v) for k, v in out.items()}


def link_poses(joints, q):
    """4x4 pose of every gripper link in the link7 frame at gripper opening q (finger parallel, outer bars geared)."""
    qd = {"gripper_l_joint1": q}
    T = {k: link_pose(joints, f"gripper_l_rh_p12_rn_{k}", qd, root="arm_l_link7") for k in ("base", "r1", "r2", "l1", "l2")}
    for bar, fin, sgn in (("rbar", "r2", 1.0), ("lbar", "l2", -1.0)):
        c = np.eye(4)
        c[:3, 3] = (0.0, sgn * 0.010737, -0.010840)
        R = np.eye(4)
        R[:3, :3] = rotvec(np.array([sgn * OUTER_BAR_GEARING * q, 0.0, 0.0]))
        T[bar] = T[fin] @ c @ R
    return T


def cam_pose(joints):
    return link_pose(joints, "camera_l_link", {}, root="arm_l_link7")


R_OPT = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)   # camera_link -> optical (x right, y down, z forward)


def project_mask(parts, poses, Tcam, K, dist, corr):
    """Portrait 424x240 mask of the dark gripper parts seen by the camera with correction corr = (rotvec, t) in the
    camera_link frame."""
    Td = np.eye(4)
    Td[:3, :3], Td[:3, 3] = rotvec(corr[:3]), corr[3:]
    Tc = Tcam @ Td
    Rc, tc = Tc[:3, :3], Tc[:3, 3]
    mask = np.zeros((240, 424), np.uint8)
    for link, tris in parts.items():
        T = poses[link]
        w = tris @ T[:3, :3].T + T[:3, 3]
        o = ((w - tc) @ Rc) @ R_OPT.T
        z = o[..., 2]
        r2 = (o[..., 0] ** 2 + o[..., 1] ** 2) / np.maximum(z, 1e-6) ** 2
        ok = (z > 0.01).all(1) & (r2 < 1.5).all(1)   # in front of and inside the lens' field (the distortion model is only valid there)
        if not ok.any():
            continue
        pts = cv2.projectPoints(o[ok].reshape(-1, 3).astype(np.float64), np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 3, 2)
        pts = np.clip(pts, -1000, 1500).astype(np.int32)
        cv2.fillPoly(mask, list(pts), 255)
    return np.rot90(mask) > 0     # landscape -> the recorded portrait orientation


def nelder_mead(f, x0, steps, iters=400, tol=1e-5, tag=""):
    n = len(x0)
    X = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * steps[i] for i in range(n)]
    F = [f(x) for x in X]
    for it in range(iters):
        o = np.argsort(F)
        X, F = [X[i] for i in o], [F[i] for i in o]
        if it % 20 == 0:
            print(f"   {tag} iter {it} best 1-IoU {F[0]:.4f}", flush=True)
        if abs(F[-1] - F[0]) < tol:
            break
        c = np.mean(X[:-1], 0)
        xr = c + (c - X[-1])
        fr = f(xr)
        if fr < F[0]:
            xe = c + 2 * (c - X[-1])
            fe = f(xe)
            X[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            X[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * (X[-1] - c)
            fc = f(xc)
            if fc < F[-1]:
                X[-1], F[-1] = xc, fc
            else:
                X = [X[0]] + [X[0] + 0.5 * (x - X[0]) for x in X[1:]]
                F = [F[0]] + [f(x) for x in X[1:]]
    i = int(np.argmin(F))
    return X[i], F[i]


def features(mask):
    H, W = mask.shape
    tops = []
    for c in range(70, W - 70, 10):
        r = H - 1
        while r >= 0 and mask[r, c]:
            r -= 1
        tops.append(r + 1)
    tips = []
    for c0, c1 in ((0, 70), (W - 70, W)):
        rows = np.where(mask[H // 2:, c0:c1].sum(1) > 3)[0]
        tips.append(int(H // 2 + rows.min()) if len(rows) else None)
    return int(np.median(tops)), tips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--iters", type=int, default=120)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    joints = load_urdf(URDF)
    parts = gripper_parts()
    Tcam = cam_pose(joints)
    survey = [r for r in json.load(open(SURVEY)) if r["dataset"] != "handover-play"]
    survey = survey[:: max(1, len(survey) // a.frames)][: a.frames]   # spread over the datasets/openings
    result = {}
    for side, cam in (("left", "cam_left_wrist"), ("right", "cam_right_wrist")):
        frames = []
        for r in survey:
            d = os.path.join(ROOT, r["dataset"], "raw", str(r["ep"]))
            im = first_frame(os.path.join(d, "videos", f"{r['ep']}_0", f"{cam}.mp4"))
            info = yaml.safe_load(open(os.path.join(d, "camera_info", f"{cam}.yaml")))
            K = np.array(info["k"], float).reshape(3, 3)
            dist = np.array(info["d"], float)
            q = r["q"][f"gripper_{side[0]}_joint1"]
            real = im.max(2) < DARK
            real[:ROW0] = False
            frames.append((im, real, link_poses(joints, q), K, dist, q))

        def objective(x):
            tot = 0.0
            for im, real, poses, K, dist, q in frames:
                sim = project_mask(parts, poses, Tcam, K, dist, x)
                sim[:ROW0] = False
                inter, union = (sim & real).sum(), (sim | real).sum()
                tot += 1 - inter / max(union, 1)
            return tot / len(frames)

        f0 = objective(np.zeros(6))
        print(f"[{side}] {len(frames)} frames, q {[round(f[5], 2) for f in frames]}, 1-IoU at URDF {f0:.4f}", flush=True)
        x, fx = nelder_mead(objective, np.zeros(6), [0.02, 0.02, 0.02, 0.004, 0.004, 0.004], iters=a.iters, tag=side)
        x, fx = nelder_mead(objective, x, [0.005, 0.005, 0.005, 0.001, 0.001, 0.001], iters=a.iters // 2, tag=side + " refine")
        Rd = rotvec(x[:3])
        # Isaac OffsetCfg: rot = correction (camera_link frame) * opengl base rotation; pos = translation (camera_link frame)
        base = np.array([0.5, 0.5, -0.5, -0.5])
        w = math.sqrt(max(0.0, 1 + np.trace(Rd))) / 2
        qd = np.array([w, (Rd[2, 1] - Rd[1, 2]) / (4 * w), (Rd[0, 2] - Rd[2, 0]) / (4 * w), (Rd[1, 0] - Rd[0, 1]) / (4 * w)])
        w1, x1, y1, z1 = qd
        w2, x2, y2, z2 = base
        rot = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
               w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
        feats = []
        for im, real, poses, K, dist, q in frames:
            sim = project_mask(parts, poses, Tcam, K, dist, x)
            feats.append((q, features(real), features(sim)))
        result[side] = dict(rotvec_deg=(np.degrees(x[:3])).round(3).tolist(), translation_mm=(x[3:] * 1000).round(2).tolist(),
                            iou_before=round(1 - f0, 4), iou_after=round(1 - fx, 4), frames=len(frames),
                            offset_pos=[round(float(v), 6) for v in x[3:]], offset_rot=[round(float(v), 7) for v in rot],
                            features=[dict(q=q, real_band=fr[0], sim_band=fs[0], real_tips=fr[1], sim_tips=fs[1]) for q, fr, fs in feats])
        print(f"[{side}] IoU {1 - f0:.3f} -> {1 - fx:.3f}  rotation (deg, camera_link x,y,z) {np.degrees(x[:3]).round(2)}  "
              f"translation (mm) {(x[3:] * 1000).round(1)}")
        for q, fr, fs in feats[:6]:
            print(f"   q {q:.3f}: band real {fr[0]} sim {fs[0]} | tips real {fr[1]} sim {fs[1]}")
        # overlays: 6 frames, before (red) / after (green) outlines
        sheet = Image.new("RGB", (6 * 250, 2 * 450), "white")
        for i, (im, real, poses, K, dist, q) in enumerate(frames[:6]):
            for row, corr, col in ((0, np.zeros(6), (255, 0, 0)), (1, x, (0, 255, 0))):
                pil = Image.fromarray(im.copy())
                sim = project_mask(parts, poses, Tcam, K, dist, corr).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(sim, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                d = ImageDraw.Draw(pil)
                for c in cnts:
                    if len(c) > 2:
                        d.line([tuple(p[0]) for p in c] + [tuple(c[0][0])], fill=col, width=1)
                d.text((3, 3), f"q {q:.2f} {'URDF' if row == 0 else 'calibrated'}", fill=(255, 255, 0))
                sheet.paste(pil, (i * 250, row * 450))
        sheet.save(os.path.join(OUT, f"overlay_{side}.png"))
        json.dump(result[side], open(os.path.join(OUT, f"{side}.json"), "w"), indent=1)
    print("[CALIB] done", OUT)


if __name__ == "__main__":
    main()
