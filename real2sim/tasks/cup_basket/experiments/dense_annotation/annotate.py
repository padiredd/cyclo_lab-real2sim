"""Dense annotation of cup-to-basket episodes collected with `collect_cup_basket.py --dense`.

No simulator and no vision model: every label is computed from what the collector recorded (the program's own step
text, robot and object poses, gripper commands, camera poses). Per episode it writes, next to obs.npz:

    dense.json          segments (program text per frame range), events, how the cup was grasped, plan, outcome,
                        question-answer pairs, the language rows in the LeRobot fork's format
    dense_frames.npz    per-frame arrays: subtask id, holder id, motion-phrase ids per arm, progress, boxes and
                        hand points in each camera image, the future hand path in the head image
and for the whole set  <src>/dense_index.json  (one line per episode + label counts).

Run inside the container (numpy only):
    /isaac-sim/python.sh real2sim/tasks/cup_basket/experiments/dense_annotation/annotate.py --src data_local/sim_demos/<name>
"""
import argparse
import json
import math
import os

import numpy as np

# ---- geometry (assets/objects/geometry.py CUP_HANDOVER, BASKET; cap/skills.py)
CUP_H, RIM_R, BOTTOM_R = 0.15875, 0.04445, 0.0301625
BASKET_BASE, BASKET_TOP, BASKET_H = 0.245, 0.280, 0.0826     # m: upturned base (cup lands here), open rim (on the table), height
PAD_CENTRE = 0.02          # m, pad mid-span past the TCP along the approach axis (as tasks/cup_grasp_prompt/run_cupgrasp.py)
PAD_REACH = 0.040          # m, pad tips past the TCP along the approach axis (cap/skills.py PAD_REACH)
WALL_R = 0.025             # m, pad centre further than this from the cup's axis = both pads at one place on the wall
# ---- thresholds
LIFT_OFF = 0.02            # m, cup rise that counts as "left the table" (run_cupgrasp.py: 5 mm is tripped by a nudge)
GRIP_MOVE = 0.03           # gripper command change that counts as closing / opening
ON_BASKET_Z = 0.02         # m, cup bottom within this of the basket's top
NEAR_HAND = 0.12           # m, a hand further than this from the cup's axis cannot be holding it
MOTION_HORIZON_S = 0.5     # s, the motion phrase describes the hand's movement over the next 0.5 s
MOTION_LIN = 0.015         # m per axis over the horizon
MOTION_ROT = 8.0           # deg over the horizon
TRACE_S, TRACE_STEP = 1.0, 3   # the future hand path: 1 s ahead, every 3rd frame
VQA_EVERY_S = 2.0

HOLDERS = ("on the table", "in the left hand", "in both hands", "in the right hand", "on the basket", "dropped")
TASK = "pick up the blue cup with the left hand, hand it to the right hand, and place it on the basket"
HEAD_KEY = "observation.images.rgb.cam_left_head"
CAM_KEYS = {"cam_head": HEAD_KEY, "cam_left_wrist": "observation.images.rgb.cam_left_wrist",
            "cam_right_wrist": "observation.images.rgb.cam_right_wrist"}


# ---------------------------------------------------------------------------------------------------- small maths
def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def angle_deg(u, v):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))))))


def side_word(side_deg):
    """Where around the cup, robot frame: front = the side nearest the robot (-x), left = the robot's left (+y)."""
    d = side_deg % 360.0
    return "back" if d < 45.0 or d >= 315.0 else "left" if d < 135.0 else "front" if d < 225.0 else "right"


def describe_grasp(tcp_p, tcp_q, cup_p, cup_q, finger_q):
    """How the hand holds the cup, from the two poses at one frame (the same measures as
    tasks/cup_grasp_prompt/run_cupgrasp.py describe_grasp, plus the side in words)."""
    m = quat_to_mat(np.asarray(tcp_q, float)); a, c = m[:, 2], m[:, 0]
    u = quat_to_mat(np.asarray(cup_q, float))[:, 2]
    rel = np.asarray(tcp_p, float) + PAD_CENTRE * a - np.asarray(cup_p, float)
    h = float(rel @ u); rad = rel - h * u; r = float(np.linalg.norm(rad))
    from_above = angle_deg(a, -u)
    c_perp = c - (c @ u) * u
    c_wall = None
    if r > 0.005 and np.linalg.norm(c_perp) > 1e-3:
        c_wall = angle_deg(c_perp, rad); c_wall = min(c_wall, 180.0 - c_wall)
    where = "from above" if from_above < 45.0 else "from the side"
    kind = "pinch on the wall" if (r >= WALL_R and c_wall is not None and c_wall < 45.0) else "around the cup" if r < WALL_R else "other"
    frac = h / CUP_H
    level = "near the rim" if frac > 0.75 else "near the bottom" if frac < 0.35 else "at mid height"
    side = math.degrees(math.atan2(rad[1], rad[0])) % 360.0 if r > 0.005 else None
    # where the pad centre is on the cup, in the cup's own frame (m): for contact-point style labels
    cup_m = quat_to_mat(np.asarray(cup_q, float))
    return {"label": f"{kind}, {where}, {level}", "kind": kind, "where": where, "level": level,
            "side": None if side is None else side_word(side), "side_deg": None if side is None else round(side, 1),
            "from_above_deg": round(from_above, 1), "height_cm": round(h * 100, 1),
            "pad_tips_below_rim_cm": round((CUP_H - float((rel + (PAD_REACH - PAD_CENTRE) * a) @ u)) * 100, 1),
            "off_axis_cm": round(r * 100, 1), "closing_to_wall_deg": None if c_wall is None else round(c_wall, 1),
            "pad_centre_in_cup_frame_m": [round(float(v), 4) for v in cup_m.T @ rel], "finger_q": round(float(finger_q), 3)}


def first(mask, start=0):
    idx = np.flatnonzero(mask[start:])
    return None if len(idx) == 0 else int(idx[0]) + start


def runs(ids):
    """[(start, end_exclusive, id)] for a per-frame id array."""
    ids = np.asarray(ids); cut = np.flatnonzero(np.diff(ids)) + 1
    return [(int(a), int(b), int(ids[a])) for a, b in zip(np.r_[0, cut], np.r_[cut, len(ids)])]


# ---------------------------------------------------------------------------------------------------- image space
def project(points, cam_pose, cam):
    """points (..., 3) env frame -> (pixels (..., 2) in the SAVED video's coordinates, in_view (...) bool).
    cam_pose (7,): camera position + wxyz, ROS axes (z forward). cam: {K, width, height, rot90}."""
    k = np.asarray(cam["K"], float).reshape(3, 3)
    r = quat_to_mat(cam_pose[3:])
    pc = (np.asarray(points, float) - cam_pose[:3]) @ r                   # world -> camera: R^T (p - t)
    z = pc[..., 2]
    zz = np.where(z > 1e-3, z, 1e-3)
    u = k[0, 0] * pc[..., 0] / zz + k[0, 2]
    v = k[1, 1] * pc[..., 1] / zz + k[1, 2]
    w, h = cam["width"], cam["height"]
    ok = (z > 0.02) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    for _ in range(cam.get("rot90", 0) % 4):                               # torch.rot90(k=1, dims=(H, W)): (u, v) -> (v, W-1-u)
        u, v, w, h = v, (w - 1) - u, h, w
    return np.stack([u, v], -1), ok


def image_size(cam):
    return (cam["height"], cam["width"]) if cam.get("rot90", 0) % 2 else (cam["width"], cam["height"])


def box_of(points, cam_pose, cam):
    """Box around projected points -> ([x1, y1, x2, y2] clipped to the image, share of the points inside the image).
    The box is where the object IS in the image; it does not know whether an arm hides it."""
    px, ok = project(points, cam_pose, cam)
    w, h = image_size(cam)
    front = (np.asarray(points, float) - cam_pose[:3]) @ quat_to_mat(cam_pose[3:])[:, 2] > 0.02
    if ok.mean() < 0.05 or not front.all():
        return [-1.0, -1.0, -1.0, -1.0], float(ok.mean())
    x1, y1 = np.clip(px[:, 0].min(), 0, w - 1), np.clip(px[:, 1].min(), 0, h - 1)
    x2, y2 = np.clip(px[:, 0].max(), 0, w - 1), np.clip(px[:, 1].max(), 0, h - 1)
    return [float(x1), float(y1), float(x2), float(y2)], float(ok.mean())


def cup_points(pose, n=20):
    m = quat_to_mat(pose[3:]); t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = lambda rad, z: np.stack([rad * np.cos(t), rad * np.sin(t), np.full(n, z)], -1)
    return pose[:3] + np.concatenate([ring(RIM_R, CUP_H), ring(BOTTOM_R, 0.0)]) @ m.T


def basket_points(pose):
    """The tray's origin is the centre of its upturned base, its z axis points down once flipped (scene cup_state)."""
    m = quat_to_mat(pose[3:]); pts = []
    for half, z in ((BASKET_BASE / 2, 0.0), (BASKET_TOP / 2, BASKET_H)):
        pts += [[sx * half, sy * half, z] for sx in (-1, 1) for sy in (-1, 1)]
    return pose[:3] + np.asarray(pts) @ m.T


# ---------------------------------------------------------------------------------------------------- motion phrases
def motion_phrases(tcp, grip_cmd, fps):
    """Per frame: what the hand does over the next MOTION_HORIZON_S, in the robot's frame (x forward, y left, z up)."""
    n, hz = len(tcp), max(1, round(MOTION_HORIZON_S * fps))
    out = []
    for t in range(n):
        e = min(n - 1, t + hz)
        d = tcp[e, :3] - tcp[t, :3]
        words = []
        for axis, (pos, neg) in enumerate((("forward", "backward"), ("left", "right"), ("up", "down"))):
            if abs(d[axis]) > MOTION_LIN:
                words.append((abs(d[axis]), pos if d[axis] > 0 else neg))
        words = [w for _, w in sorted(words, reverse=True)][:2]            # the two largest directions
        rot = angle_deg(quat_to_mat(tcp[t, 3:])[:, 2], quat_to_mat(tcp[e, 3:])[:, 2])
        parts = []
        if words:
            parts.append("move " + " and ".join(words))
        if rot > MOTION_ROT:
            parts.append("turn the hand")
        dg = grip_cmd[e] - grip_cmd[t]
        if abs(dg) > GRIP_MOVE:
            parts.append("close the gripper" if dg > 0 else "open the gripper")
        out.append(", ".join(parts) if parts else "hold still")
    return out


# ---------------------------------------------------------------------------------------------------- one episode
def annotate_episode(ep_dir):
    o = np.load(os.path.join(ep_dir, "obs.npz")); meta = json.load(open(os.path.join(ep_dir, "meta.json")))
    fps, n = meta["fps"], len(o["timestamp"])
    ts = o["timestamp"].astype(float)
    cup, tray, tl, tr = (o[k].astype(float) for k in ("obj_pose", "tray_pose", "tcp_pose", "tcp_pose_r"))
    cmd_l, cmd_r = o["action"][:, 7].astype(float), o["action"][:, 15].astype(float)
    fin_l, fin_r = o["state"][:, 7].astype(float), o["state"][:, 15].astype(float)
    vocab = meta["subtask_vocab"]
    sub = o["subtask"].astype(int)
    t_sec = lambda i: None if i is None else round(float(ts[i]), 3)

    # ---- per-frame geometry
    up = np.stack([quat_to_mat(q)[:, 2] for q in cup[:, 3:]])
    tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1, 1)))
    rise = cup[:, 2] - cup[0, 2]
    basket_top = tray[:, 2]                                                 # the upturned base's height
    over = np.stack([quat_to_mat(tray[i, 3:]).T @ (cup[i, :3] - tray[i, :3]) for i in range(n)])
    on_basket = (np.abs(over[:, :2]).max(-1) < BASKET_BASE / 2) & (np.abs(cup[:, 2] - basket_top) < ON_BASKET_Z) & (tilt < 20)

    def axis_dist(tcp):                                                     # hand's pad centre to the cup's axis segment
        d = np.zeros(n)
        for i in range(n):
            p = tcp[i, :3] + PAD_CENTRE * quat_to_mat(tcp[i, 3:])[:, 2] - cup[i, :3]
            h = np.clip(p @ up[i], 0.0, CUP_H)
            d[i] = np.linalg.norm(p - h * up[i])
        return d
    dist_l, dist_r = axis_dist(tl), axis_dist(tr)

    # ---- events (frame indices; None = did not happen)
    open_l, open_r = cmd_l[0], cmd_r[0]
    ev = {}
    ev["left_starts_closing"] = first(cmd_l > open_l + GRIP_MOVE)
    ev["cup_first_moves"] = first(np.linalg.norm(cup[:, :3] - cup[0, :3], axis=-1) > 0.002)
    ev["cup_leaves_table"] = first(rise > LIFT_OFF)
    s = ev["cup_leaves_table"] or 0
    ev["right_starts_closing"] = first(cmd_r > open_r + GRIP_MOVE, s)
    rc = ev["right_starts_closing"]
    ev["right_closed"] = None if rc is None else first(cmd_r >= cmd_r[rc:].max() - 1e-4, rc)
    s2 = ev["right_closed"]
    ev["left_starts_opening"] = None if s2 is None else first(np.r_[0.0, np.diff(cmd_l)] < -1e-4, s2)
    lo = ev["left_starts_opening"]
    ev["left_released"] = None if lo is None else first(fin_l < 0.5 * (open_l + cmd_l[lo - 1]), lo)
    lr = ev["left_released"]
    ev["right_starts_opening"] = None if lr is None else first(np.r_[0.0, np.diff(cmd_r)] < -1e-4, lr)
    ro = ev["right_starts_opening"]
    # the frame from which the cup stays at the basket's top until the right hand opens (it dips past that height once
    # earlier, while the right hand turns it upright: not that)
    ev["cup_on_basket"] = None
    if ro is not None and on_basket[ro]:
        off = np.flatnonzero(~on_basket[:ro])
        ev["cup_on_basket"] = int(off[-1]) + 1 if len(off) else 0
    ev["right_released"] = None if ro is None else first(fin_r < 0.30, ro)       # SuccessConfig.gripper_open_below
    ev["program_done"] = min(n - 1, int(meta["program_result"].get("ticks", n)))

    # ---- who holds the cup, per frame
    holder = np.zeros(n, dtype=np.int8)
    a, b, c, d = ev["cup_leaves_table"], ev["right_closed"], ev["left_released"], ev["right_released"]
    if a is not None:
        holder[a:] = 1
        if b is not None:
            holder[b:] = 2
            if c is not None:
                holder[c:] = 3
                if d is not None:
                    holder[d:] = 4
    # a cup that is far from the hand that should hold it, or back at table height away from the basket, was dropped
    far = ((holder == 1) & (dist_l > NEAR_HAND)) | ((holder == 3) & (dist_r > NEAR_HAND)) | ((holder == 2) & (dist_l > NEAR_HAND) & (dist_r > NEAR_HAND))
    k = first(far)
    if k is not None:
        holder[k:] = 5
    if d is not None and not on_basket[d:].all():
        k = first(~on_basket, d)
        holder[k:] = 5
    ev["cup_dropped"] = first(holder == 5)

    # ---- how the cup was grasped (measured at the frame the grasp starts carrying the cup)
    grasp = {}
    if a is not None:
        grasp["left"] = {"frame": a, **describe_grasp(tl[a, :3], tl[a, 3:], cup[a, :3], cup[a, 3:], fin_l[a])}
    if c is not None and holder[c] == 3:
        grasp["right"] = {"frame": c, **describe_grasp(tr[c, :3], tr[c, 3:], cup[c, :3], cup[c, 3:], fin_r[c])}
    intended = side_word(float(meta["params"].get("PINCH_SIDE_DEG", 180.0)))
    measured = grasp.get("left", {}).get("side")
    grasp["left_side_intended"], grasp["left_side_measured"] = intended, measured
    grasp["left_as_intended"] = None if measured is None else bool(measured == intended)

    # ---- segments: the program's own text; the rim side in the text follows the MEASURED side
    def text_of(i):
        t = vocab[i]
        if measured is not None and measured != intended:
            t = t.replace(f"the {intended} of", f"the {measured} of")
        return t
    segs = [{"start": s0, "end": e0, "t_start": t_sec(s0), "t_end": t_sec(e0 - 1), "text": text_of(i), "text_program": vocab[i],
             "holder": HOLDERS[int(np.bincount(holder[s0:e0]).argmax())]} for s0, e0, i in runs(sub) if vocab[i] not in ("",)]
    for sg in segs:
        sg["tags"] = {"left": sorted({int(x) for x in o["phase"][sg["start"]:sg["end"]]}),
                      "right": sorted({int(x) for x in o["phase_r"][sg["start"]:sg["end"]]})}
    plan = [sg["text"] for sg in segs if sg["text"] != "done"]

    # ---- motion phrases
    mv_l, mv_r = motion_phrases(tl, cmd_l, fps), motion_phrases(tr, cmd_r, fps)
    mv_vocab = sorted(set(mv_l) | set(mv_r))
    mv_l_id = np.array([mv_vocab.index(x) for x in mv_l], dtype=np.int16)
    mv_r_id = np.array([mv_vocab.index(x) for x in mv_r], dtype=np.int16)

    # ---- progress (0..1): frames to the end of the program
    done = ev["program_done"]
    progress = np.clip(np.arange(n) / max(1, done), 0, 1).astype(np.float32)

    # ---- image space
    cams = meta.get("cameras", {})
    frames = {"subtask": sub.astype(np.int16), "holder": holder, "motion_left": mv_l_id, "motion_right": mv_r_id, "progress": progress}
    pad = lambda tcp, i: tcp[i, :3] + PAD_CENTRE * quat_to_mat(tcp[i, 3:])[:, 2]
    pads_l = np.stack([pad(tl, i) for i in range(n)]); pads_r = np.stack([pad(tr, i) for i in range(n)])
    for cname, cam in cams.items():
        cp = o[cname].astype(float)
        boxes_c, boxes_b, vis_c, vis_b = [], [], [], []
        for i in range(n):
            bx, v = box_of(cup_points(cup[i]), cp[i], cam); boxes_c.append(bx); vis_c.append(v)
            bx, v = box_of(basket_points(tray[i]), cp[i], cam); boxes_b.append(bx); vis_b.append(v)
        frames[f"{cname}.cup_box"] = np.asarray(boxes_c, np.float32); frames[f"{cname}.cup_in_view"] = np.asarray(vis_c, np.float32)
        frames[f"{cname}.basket_box"] = np.asarray(boxes_b, np.float32); frames[f"{cname}.basket_in_view"] = np.asarray(vis_b, np.float32)
        for side, pads in (("left", pads_l), ("right", pads_r)):
            px, ok = zip(*[project(pads[i], cp[i], cam) for i in range(n)])
            frames[f"{cname}.{side}_hand_px"] = np.where(np.asarray(ok)[:, None], np.asarray(px), -1.0).astype(np.float32)
    trace_len = len(range(0, round(TRACE_S * fps) + 1, TRACE_STEP))
    if "cam_head" in cams:                                                  # the future hand path, head image (fixed camera)
        cp = o["cam_head"].astype(float)
        for side, pads in (("left", pads_l), ("right", pads_r)):
            tr_px = np.full((n, trace_len, 2), -1.0, np.float32)
            for i in range(n):
                idx = np.minimum(n - 1, i + np.arange(0, round(TRACE_S * fps) + 1, TRACE_STEP))
                px, ok = project(pads[idx], cp[i], cams["cam_head"])
                tr_px[i] = np.where(ok[:, None], px, -1.0)
            frames[f"cam_head.{side}_hand_trace"] = tr_px
    np.savez_compressed(os.path.join(ep_dir, "dense_frames.npz"), **frames)

    # ---- question-answer pairs (templates filled from the state), every VQA_EVERY_S
    qa = []
    pinch_side = measured or intended
    for i in range(0, n, max(1, round(VQA_EVERY_S * fps))):
        h = HOLDERS[holder[i]]
        item = [("Where is the cup?", {"label": "cup", "attribute": "location", "value": h}),
                ("Is the left gripper open or closed?", {"label": "left gripper", "attribute": "state",
                                                         "value": "closed" if cmd_l[i] > open_l + GRIP_MOVE else "open"}),
                ("Is the right gripper open or closed?", {"label": "right gripper", "attribute": "state",
                                                          "value": "closed" if cmd_r[i] > open_r + GRIP_MOVE else "open"})]
        if holder[i] in (1, 2):
            item.append(("Which side of the cup's rim is the left hand pinching?",
                         {"label": "left hand pinch", "attribute": "rim side", "value": pinch_side}))
        if holder[i] == 4:
            item.append(("Where is the cup relative to the basket?", {"subject": "cup", "relation": "on", "object": "basket"}))
        if "cam_head" in cams:
            dets = []
            for lab, key in (("cup", "cam_head.cup_box"), ("basket", "cam_head.basket_box")):
                bx = frames[key][i]
                if bx[0] >= 0:
                    dets.append({"label": lab, "bbox_format": "xyxy", "bbox": [int(round(float(v))) for v in bx]})
            if dets:
                item.append(("Where are the cup and the basket in the image?", {"detections": dets}))
            for side in ("left", "right"):
                p = frames[f"cam_head.{side}_hand_px"][i]
                if p[0] >= 0:
                    item.append((f"Where are the {side} hand's fingertips in the image?",
                                 {"label": f"{side} fingertips", "point_format": "xy", "point": [int(round(float(v))) for v in p]}))
        q, ans = item[(i // max(1, round(VQA_EVERY_S * fps))) % len(item)]
        qa.append({"frame": i, "t": t_sec(i), "camera": HEAD_KEY, "question": q, "answer": ans})

    # ---- outcome
    outcome = {"success": bool(meta["success"]), "status": meta["status"], "program_result": meta["program_result"],
               "cup_end": HOLDERS[holder[-1]], "max_cup_tilt_deg": round(float(tilt.max()), 1),
               "cup_slid_before_lift_cm": None if first(rise > 0.003) is None else
               round(100 * float(np.linalg.norm(cup[first(rise > 0.003), :2] - cup[0, :2])), 2),
               "cup_centre_on_basket_cm": None if holder[-1] != 4 else [round(100 * float(v), 1) for v in over[-1, :2]]}

    # ---- language rows, LeRobot fork format (datasets/language.py; annotations/steerable_pipeline)
    side_txt = f"pinching the {pinch_side} of its rim"
    task_aug = [TASK,
                f"pick up the blue cup with the left hand by {side_txt}, pass it to the right hand, and set it on the basket",
                f"left hand: pinch the {pinch_side} of the blue cup's rim and lift it; right hand: take the cup by its lower body and put it on the basket",
                "move the blue cup from the table onto the upturned basket, handing it from the left hand to the right hand"]
    def row(role, content, style, frame, camera=None):
        return {"role": role, "content": content, "style": style, "timestamp": t_sec(frame), "frame": int(frame), "camera": camera,
                "tool_calls": None}
    rows = [row("user", t, "task_aug", 0) for t in task_aug]
    rows.append(row("assistant", "\n".join(f"{j + 1}. {t}" for j, t in enumerate(plan)), "plan", 0))
    rows += [row("assistant", sg["text"], "subtask", sg["start"]) for sg in segs if sg["text"] != "done"]
    for s0, e0, _ in runs(mv_l_id.astype(int) * 1000 + mv_r_id.astype(int)):
        rows.append(row("assistant", f"left arm: {mv_l[s0]}; right arm: {mv_r[s0]}", "motion", s0))
    for x in qa:
        rows.append(row("user", x["question"], "vqa", x["frame"], x["camera"]))
        rows.append(row("assistant", json.dumps(x["answer"], sort_keys=True), "vqa", x["frame"], x["camera"]))
    if "cam_head" in cams:
        for i in range(0, n, max(1, round(TRACE_S * fps))):
            path = {s_: [[int(round(float(u))), int(round(float(v)))] for u, v in frames[f"cam_head.{s_}_hand_trace"][i] if u >= 0]
                    for s_ in ("left", "right")}
            rows.append(row("assistant", json.dumps(path, sort_keys=True), "trace", i, HEAD_KEY))

    dense = {"episode": meta["episode"], "fps": fps, "length": n, "task": TASK, "task_aug": task_aug, "plan": plan,
             "segments": segs, "events": {k: None if v is None else {"frame": v, "t": t_sec(v)} for k, v in ev.items()},
             "grasp": grasp, "outcome": outcome, "holders": list(HOLDERS), "motion_vocab": mv_vocab,
             "motion_segments": {"left": [{"start": s0, "end": e0, "text": mv_vocab[i]} for s0, e0, i in runs(mv_l_id)],
                                 "right": [{"start": s0, "end": e0, "text": mv_vocab[i]} for s0, e0, i in runs(mv_r_id)]},
             "qa": qa, "cameras": {k: {**v, "feature": CAM_KEYS[k]} for k, v in cams.items()}, "language_rows": rows,
             "frame_arrays": {k: list(v.shape) for k, v in frames.items()},
             "notes": {"frame": "env frame, m: x forward from the robot, y to the robot's left, z up",
                       "sides": "front = the rim side nearest the robot, back = the far side, left / right = the robot's left / right",
                       "boxes": "projected object outline [x1, y1, x2, y2] in the saved video's pixels; -1 = not in the image; "
                                "an arm in front of the object is NOT accounted for",
                       "events": "from gripper commands, finger joints and the cup's pose; not from contact forces"}}
    with open(os.path.join(ep_dir, "dense.json"), "w") as f:
        json.dump(dense, f, indent=1)
    return dense


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    args = ap.parse_args()
    index = json.load(open(os.path.join(args.src, "index.json")))
    out, counts = [], {}
    for e in index["episodes"]:
        d = annotate_episode(os.path.join(args.src, f"episode_{e['episode']:04d}"))
        g = d["grasp"]
        row = {"episode": d["episode"], "success": d["outcome"]["success"], "status": d["outcome"]["status"], "length": d["length"],
               "segments": len(d["segments"]), "left_side_intended": g["left_side_intended"], "left_side_measured": g["left_side_measured"],
               "left_grasp": g.get("left", {}).get("label"), "right_grasp": g.get("right", {}).get("label"),
               "cup_end": d["outcome"]["cup_end"], "language_rows": len(d["language_rows"])}
        out.append(row)
        key = f"{row['left_side_intended']} -> {row['left_side_measured']}"
        c = counts.setdefault(key, {"episodes": 0, "success": 0}); c["episodes"] += 1; c["success"] += int(row["success"])
        print(f"[DENSE] ep {row['episode']:3d} {row['status']:16s} pinch {key:16s} | L {row['left_grasp']} | R {row['right_grasp']} | "
              f"{row['segments']} segments, {row['language_rows']} language rows, cup ends {row['cup_end']}", flush=True)
    with open(os.path.join(args.src, "dense_index.json"), "w") as f:
        json.dump({"episodes": out, "pinch_side_intended_to_measured": counts}, f, indent=1)
    print(f"[DENSE] done: {len(out)} episodes, pinch side intended -> measured {counts}", flush=True)


if __name__ == "__main__":
    main()
