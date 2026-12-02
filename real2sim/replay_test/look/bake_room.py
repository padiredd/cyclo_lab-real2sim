"""Bake the real lab around the table onto a simple room (floor patch + three walls) so the sim cameras see it.

Nothing is reconstructed in 3D. The room's surfaces (assets/surroundings/geometry.py: floor, back wall, side walls) are
painted with what the real cameras saw in those directions:

  head camera   fixed, so its clean background image of a session (assets/surroundings/extract_backgrounds.py: median
                over the session's frames without the arms) is projected from the head camera's pose onto the surfaces.
                Seen from the sim head camera this reproduces the real picture pixel for pixel, whatever the walls'
                true distance is. Used wherever the head camera sees the surface directly (not through the table/board).
  wrist cameras they move, and their poses are known at every real moment (look_server.py camera_poses job, corrected
                to the fitted mounts). Their frames are projected the same way and averaged per texel. This is blurred
                (the real lab is not a box at this distance) but fills the directions only the wrist cameras look in.
  elsewhere     the mean colour of the lab.

The textures are emitted, not lit, and the render's per-camera response is applied on top of them (look_post), so the
head response of the look (--post) is inverted on the texture: after the response, the head camera shows the photo.

Usage (host, replay-tools venv):
    python real2sim/replay_test/look/bake_room.py --poses <jobs>/b00_camposes/camera_poses.json \
        --mounts_old data_local/replay_test/look/mount_base.json --mounts <jobs>/m1_mounts.txt \
        --background data_local/replay_test/look/backgrounds/cup/cam_left_head_median_noarm.png \
        --post data_local/replay_test/look/final.look --out data_local/replay_test/look/room
Writes <out>/<surface>.png, room.json (surfaces, sources) and coverage_<surface>.png (red head, green wrists).
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "assets", "surroundings"))
from geometry import surfaces  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))  # repo root
from real2sim.common.look_post import REAL_CAMERAS, linear_to_srgb, srgb_to_linear  # noqa: E402

ROOM = SimpleNamespace(x_range=(-1.0, 3.0), y_half=2.5, wall_height=2.5, floor_z=0.003, texture_px=768)
# the table top slab and the far board (m); set_table() replaces them with a look's measured "table" entry
TABLE_Z, TABLE_X, TABLE_Y = 0.743, (0.03, 1.25), (-1.0, 1.0)
BOARD_X, BOARD_LEAN = 1.245, np.tan(np.radians(20.0))
BOARD_TOP = 0.7414 + 0.343 * np.cos(np.radians(20.0)) - 0.004     # the leaning board's top edge, less a small margin
BOARD_Y = TABLE_Y
TABLE_SPEC = None
HEAD_ONLY = ("board", "strip")     # painted from the head picture only (in front of every occluder, always in its view)


def set_table(spec):
    """Use the measured real table (common/real_table.py spec) for the occlusion test and the board / strip surfaces."""
    global TABLE_Z, TABLE_X, TABLE_Y, BOARD_X, BOARD_LEAN, BOARD_TOP, BOARD_Y, TABLE_SPEC
    b = spec["board"]
    TABLE_Z, TABLE_X, TABLE_Y = spec["top_z"], tuple(spec["x"]), tuple(spec["y"])
    BOARD_X, BOARD_LEAN = b["foot_x"], np.tan(np.radians(b["lean_deg"]))
    BOARD_TOP = TABLE_Z + b["height"] * np.cos(np.radians(b["lean_deg"])) - 0.004
    BOARD_Y, TABLE_SPEC = tuple(b["y"]), spec


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


GL = np.diag([1.0, -1.0, -1.0])


def remount(pos, R_ros, old, new):
    """Camera pose (env frame, ROS axes) with mount `old` -> the pose with mount `new` on the same robot link.
    Mounts {translate, orient wxyz} are the camera prim's transform under its link (USD camera axes)."""
    R_old_gl = R_ros @ GL
    Mo, Mn = qmat(old["orient"]), qmat(new["orient"])
    R_link = R_old_gl @ Mo.T
    p_link = pos - R_link @ np.asarray(old["translate"])
    return p_link + R_link @ np.asarray(new["translate"]), (R_link @ Mn) @ GL


def texel_points(origin, edge_s, edge_t, size):
    w, h = size
    s = (np.arange(w) + 0.5) / w
    t = 1.0 - (np.arange(h) + 0.5) / h
    o, es, et = (np.asarray(v, np.float64) for v in (origin, edge_s, edge_t))
    return o + s[None, :, None] * es + t[:, None, None] * et


def blocked(cam_pos, pts):
    """True where the straight line from the camera to the point passes through the table top or the board."""
    d = pts - cam_pos
    out = np.zeros(pts.shape[:-1], bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (TABLE_Z - cam_pos[2]) / d[..., 2]                       # crossing of the table plane
        hit = cam_pos + s[..., None] * d
        out |= ((s > 0) & (s < 1) & (hit[..., 0] > TABLE_X[0]) & (hit[..., 0] < TABLE_X[1])
                & (hit[..., 1] > TABLE_Y[0]) & (hit[..., 1] < TABLE_Y[1]))
        # the board: plane x = BOARD_X + (z - TABLE_Z) * lean, between the table top and the board's top edge
        a = d[..., 0] - BOARD_LEAN * d[..., 2]
        s = (BOARD_X - cam_pos[0] + BOARD_LEAN * (cam_pos[2] - TABLE_Z)) / a
        hit = cam_pos + s[..., None] * d
        out |= ((s > 0) & (s < 1) & (hit[..., 2] > TABLE_Z) & (hit[..., 2] < BOARD_TOP)
                & (hit[..., 1] > BOARD_Y[0]) & (hit[..., 1] < BOARD_Y[1]))
    return out


def project(pts, pos, R_ros, K):
    pc = (pts - pos) @ R_ros
    z = pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0] * pc[..., 0] / z + K[2]
        v = K[1] * pc[..., 1] / z + K[3]
    return u, v, z


def sample(image, u, v):
    return cv2.remap(image, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def invert_response(img_bgr, post):
    """Photo values -> texture values such that the look's response of this camera maps them back to the photo."""
    if not post or "color" not in post:
        return img_bgr
    color = post["color"]
    x = img_bgr.astype(np.float32) / 255.0
    if "coef" in color:                                   # per channel: invert the quadratic with a table
        c = np.asarray(color["coef"], np.float64)
        grid = np.linspace(0, 1, 1024)
        for ch in range(3):
            y = np.clip(sum(c[ch, k] * grid ** k for k in range(c.shape[1])), 0, 1)
            y = np.maximum.accumulate(y)
            x[..., ch] = np.interp(x[..., ch], y, grid)
    if "matrix" in color:
        m = np.asarray(color["matrix"], np.float64)
        lin = (srgb_to_linear(x) - m[:, 3]) @ np.linalg.inv(m[:, :3]).T
        x = linear_to_srgb(np.clip(lin, 0, 1))
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", required=True)
    ap.add_argument("--mounts_old", required=True)
    ap.add_argument("--mounts", required=True)
    ap.add_argument("--background", required=True)
    ap.add_argument("--episodes_root", default="data_local/replay_test")
    ap.add_argument("--tasks", nargs="*", default=None, help="tasks whose wrist frames are used (default: all)")
    ap.add_argument("--post", default=None, help="look json whose head 'post' is inverted on the textures")
    ap.add_argument("--tone", default=None, help="json {texture: [...], render: [...]}: the grey level the renderer "
                    "shows for an emitted texture value (measured with flat grey rooms); inverted on the textures")
    ap.add_argument("--table_y", type=float, nargs=2, default=None,
                    help="the real table top's right and left edge (m, env frame y), e.g. -0.743 0.824: what lies "
                         "beside the table is then painted from the head picture too")
    ap.add_argument("--table", default=None, help="look json whose 'table' entry (the measured real table, board and "
                    "tape strip) sets the board / strip surfaces and the occlusion test (default: the old eval scene)")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.table:
        set_table(json.load(open(a.table))["table"])
    elif a.table_y:
        global TABLE_Y, BOARD_Y
        TABLE_Y = BOARD_Y = (min(a.table_y), max(a.table_y))
    os.makedirs(a.out, exist_ok=True)
    spec = json.load(open(a.poses))
    old, new = json.load(open(a.mounts_old)), json.load(open(a.mounts))
    geo = surfaces(ROOM)
    # the far board's robot-facing face, 3 mm in front of the sim board (common/collect_config.BoardConfig: bottom
    # edge at x 1.235, z 0.7414 with the 29.25 in table, 34.3 cm tall, leaning 20 deg away, 2 m wide). It is flat and
    # matte, so the head camera's picture of it is a true texture for every camera: stripes, tape and shading included.
    if TABLE_SPEC is None:
        th = np.radians(20.0)
        up, normal = np.array([np.sin(th), 0.0, np.cos(th)]), np.array([-np.cos(th), 0.0, np.sin(th)])
        o = np.array([1.235, 1.0, 0.7414]) + 0.003 * normal
        geo["board"] = (tuple(o), (0.0, -2.0, 0.0), tuple(0.343 * up), (768, 132))
    else:   # the measured board (its face, tape border included) and the tape strip lying on the table in front of it
        b = TABLE_SPEC["board"]
        th = np.radians(b["lean_deg"])
        up, normal = np.array([np.sin(th), 0.0, np.cos(th)]), np.array([-np.cos(th), 0.0, np.sin(th)])
        (y0, y1), L = b["y"], b["y"][1] - b["y"][0]
        o = np.array([b["foot_x"], y1, TABLE_Z]) + 0.003 * normal
        geo["board"] = (tuple(o), (0.0, -L, 0.0), tuple(b["height"] * up), (640, int(round(640 * b["height"] / L))))
        sx0, sx1 = TABLE_SPEC["strip"]["x"]
        geo["strip"] = ((sx0, y1, TABLE_Z + 0.0015), (0.0, -L, 0.0), (sx1 - sx0, 0.0, 0.0), (640, 32))
    pts = {s: texel_points(o, es, et, size) for s, (o, es, et, size) in geo.items()}

    # ---- head: one fixed pose, the session's clean background
    row = spec["rows"][0]["cams"]["cam_left_head"]
    hp, hR = remount(np.array(row[:3]), qmat(row[3:]), old["cam_left_head"], new["cam_left_head"])
    photo = cv2.imread(a.background)
    Kh = REAL_CAMERAS["cam_left_head"]["K"]
    head, head_ok = {}, {}
    for s, p in pts.items():
        u, v, z = project(p, hp, hR, Kh)
        ok = (z > 0.05) & (u > 1) & (u < photo.shape[1] - 2) & (v > 1) & (v < photo.shape[0] - 2)
        if s not in HEAD_ONLY:
            ok &= ~blocked(hp, p)
        head[s], head_ok[s] = sample(photo, np.nan_to_num(u), np.nan_to_num(v)), ok

    # ---- wrists: every stride-th real moment, mean colour per texel
    acc = {s: np.zeros(p.shape[:2] + (4,), np.float64) for s, p in pts.items()}
    rows = [r for r in spec["rows"] if not a.tasks or r["task"] in a.tasks][::a.stride]
    caps, cur = {}, None
    for k, r in enumerate(rows):
        key = (r["task"], r["ep"])
        if key != cur:
            d = np.load(os.path.join(a.episodes_root, r["task"], f"ep{r['ep']}", "episode.npz"))
            meta = json.loads(str(d["meta"]))
            times = {c: d[f"{c}_t"] for c in ("cam_left_wrist", "cam_right_wrist")}
            caps = {c: cv2.VideoCapture(meta["videos"][c]) for c in times}
            cur = key
        for c in ("cam_left_wrist", "cam_right_wrist"):
            caps[c].set(cv2.CAP_PROP_POS_FRAMES, int(np.argmin(np.abs(times[c] - r["t"]))))
            ok_f, f = caps[c].read()
            if not ok_f:
                continue
            land = np.ascontiguousarray(np.rot90(f, k=-1))            # the sensor's own landscape image
            pose = r["cams"][c]
            wp, wR = remount(np.array(pose[:3]), qmat(pose[3:]), old[c], new[c])
            K = REAL_CAMERAS[c]["K"]
            for s, p in pts.items():
                if s in HEAD_ONLY:
                    continue
                u, v, z = project(p, wp, wR, K)
                # the own gripper fills the sensor image's right part (portrait bottom): keep clear of it
                ok = (z > 0.3) & (u > 2) & (u < 300) & (v > 2) & (v < 237)
                if ok.sum() < 50:
                    continue
                ok &= ~blocked(wp, p)
                if ok.sum() < 50:
                    continue
                col = sample(land, np.nan_to_num(u), np.nan_to_num(v))[ok].astype(np.float64)
                acc[s][ok, :3] += col
                acc[s][ok, 3] += 1
        if k % 100 == 0:
            print(f"wrist frames {k}/{len(rows)}", flush=True)

    post = (json.load(open(a.post)).get("post") or {}).get("cam_left_head") if a.post else None
    tone = json.load(open(a.tone)) if a.tone else None
    lab = np.array([52, 54, 55], np.float64)
    info = {"surfaces": {s: {"origin": list(o), "edge_s": list(es), "edge_t": list(et), "px": list(size)}
                         for s, (o, es, et, size) in geo.items()},
            "background": a.background, "mounts": a.mounts, "post": a.post}
    for s in pts:
        n = acc[s][..., 3]
        fill = head[s][head_ok[s]].mean(0) if s in HEAD_ONLY and head_ok[s].any() else lab
        wrist = np.where(n[..., None] >= 3, acc[s][..., :3] / np.maximum(n[..., None], 1), fill)
        wrist = cv2.GaussianBlur(wrist, (0, 0), 3)
        w = cv2.GaussianBlur(head_ok[s].astype(np.float32), (0, 0), 4)[..., None]     # soft seam
        w = np.where(head_ok[s][..., None], np.maximum(w, 0.999), w * 0.0)
        tex = np.clip(w * head[s] + (1 - w) * wrist, 0, 255).astype(np.uint8)
        tex = invert_response(tex, post)
        if tone:
            tex = np.clip(np.rint(np.interp(tex.astype(np.float32), tone["render"], tone["texture"])), 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(a.out, f"{s}.png"), tex)
        cov = np.zeros(tex.shape, np.uint8)
        cov[..., 2] = 255 * head_ok[s]
        cov[..., 1] = np.clip(n * 20, 0, 255) * ~head_ok[s]
        cv2.imwrite(os.path.join(a.out, f"coverage_{s}.png"), cov)
        print(s, tex.shape, "head", round(float(head_ok[s].mean()), 3), "wrist", round(float((n >= 3).mean()), 3))
    json.dump(info, open(os.path.join(a.out, "room.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
