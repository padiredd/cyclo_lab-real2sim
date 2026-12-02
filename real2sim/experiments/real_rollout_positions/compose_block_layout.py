"""Real-vs-sim block layout image: where the block started in the 25 real visual-DR block-pick rollouts, and where the
aligned sim puts it for the eval at the same positions (points_real_visual-dr.json), seen from the same phone camera.

Real: the first frames of the 25 trial videos; background = per-pixel median (the block moves, the robot does not),
then each trial's block (HSV lime mask, the component at locate_blocks.py's pixel) pasted on it.
Sim: render_block_layout.py's render with all 25 blocks (same camera); each block's mask = the pixels that differ from
the no-block render inside the block's projected box.
Superimposed: real and sim composites blended 50 / 50. Top view: the eval block poses on the measured table.

Usage (host, repo root, any python with cv2 + numpy):
    python real2sim/experiments/real_rollout_positions/compose_block_layout.py \
        data_local/real_rollouts_dropbox/block_layout_host/real data_local/real_rollouts_dropbox/block_layout/sim \
        reports/block_layout
"""
import json
import os
import sys

import cv2
import numpy as np

POSITIONS = "data_local/real_rollouts_dropbox/block_positions.json"
SESSION = "pick_block_DP_Visual"
TOP = 0.743
MAGENTA, GREEN, WHITE, BLACK = (255, 0, 255), (60, 220, 60), (255, 255, 255), (0, 0, 0)


def project(p, cam, scale):
    R = cv2.Rodrigues(np.asarray(cam["rvec"], float))[0]
    pc = (np.atleast_2d(p) - np.asarray(cam["t"])) @ R
    f = cam["f"] * scale
    return np.stack([f * pc[:, 0] / pc[:, 2] + 1920 * scale, f * pc[:, 1] / pc[:, 2] + 1080 * scale], -1)


def median_bg(frames, rows=120):
    out = np.empty_like(frames[0])
    for r in range(0, out.shape[0], rows):
        out[r:r + rows] = np.median(np.stack([f[r:r + rows] for f in frames]), axis=0).astype(np.uint8)
    return out


def component_at(mask, uv, max_dist):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2:
        return None
    d = np.linalg.norm(cent[1:] - np.asarray(uv), axis=1) - 0.0 * stats[1:, cv2.CC_STAT_AREA]
    big = stats[1:, cv2.CC_STAT_AREA] >= 30
    if not big.any():
        return None
    d[~big] = np.inf
    k = int(np.argmin(d))
    return (lab == k + 1) if d[k] < max_dist else None


def paste(base, src, mask, grow, feather):
    m = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((grow, grow), np.uint8))
    a = cv2.GaussianBlur(m, (0, 0), feather).astype(np.float32)[..., None] / 255.0
    return (base * (1 - a) + src * a).astype(np.uint8)


def real_composite(real_dir, trials, cam):
    """Blocks pasted farthest-from-the-phone first, so nearer blocks cover farther ones as in a single photo."""
    frames = [cv2.imread(os.path.join(real_dir, f"frame_{i + 1:02d}.png")) for i in range(len(trials))]
    comp = median_bg(frames)
    masks = [None] * len(trials)
    dist = [np.linalg.norm(np.array([tr["x"], tr["y"], TOP]) - np.asarray(cam["t"])) for tr in trials]
    for i in np.argsort(dist)[::-1]:
        img, tr = frames[i], trials[i]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = (hsv[..., 0] >= 25) & (hsv[..., 0] <= 48) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 70)
        m[:1600] = False
        c = component_at(m, tr["pixel"], 60)
        assert c is not None, f"no block near {tr['pixel']} in {tr['video']}"
        masks[i] = c
        comp = paste(comp, img, c, 15, 3)
    return comp, masks


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def sim_composite(sim_dir, meta, cam, s):
    """all.png = every block at once; each block's mask = pixels that changed vs bg.png inside its projected box."""
    bg = cv2.imread(os.path.join(sim_dir, "bg.png"))
    img = cv2.imread(os.path.join(sim_dir, "all.png"))
    diff = (np.abs(img.astype(np.int16) - bg.astype(np.int16)).sum(-1) > 30).astype(np.uint8)
    half = np.asarray(meta["block_size"]) / 2
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    masks = []
    for x7 in meta["poses7"]:
        pts = np.asarray(x7[:3]) + corners @ quat_mat(x7[3:]).T
        hull = cv2.convexHull(project(pts, cam, s).astype(np.float32)).astype(np.int32)
        box = np.zeros(diff.shape, np.uint8)
        cv2.fillConvexPoly(box, hull, 1)
        box = cv2.dilate(box, np.ones((7, 7), np.uint8))
        masks.append((diff & box) > 0)
    return img, masks


def label(img, text, org, scale, color=WHITE):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, max(3, int(5 * scale)), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, max(1, int(2 * scale)), cv2.LINE_AA)


def title_bar(width, text, h=52):
    bar = np.full((h, width, 3), 30, np.uint8)
    cv2.putText(bar, text, (14, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.85, WHITE, 2, cv2.LINE_AA)
    return bar


def place_labels(anchors, scale):
    """Label origins near each anchor (x, y = text baseline centre), shifted right until they do not overlap."""
    boxes, out = [], []
    for i, (ax, ay) in enumerate(anchors):
        (tw, th), _ = cv2.getTextSize(str(i + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(2 * scale)))
        x, y = int(ax - tw / 2), int(ay)
        while any(x < bx1 + 3 and x + tw > bx0 - 3 and y - th < by1 + 2 and y > by0 - 2 for bx0, by0, bx1, by1 in boxes):
            x += 4
        boxes.append((x, y - th, x + tw, y))
        out.append((x, y))
    return out


def top_view(pts, size, W):
    """Plan view in the phone's orientation (robot at the top, +y to the right): measured table edges + blocks."""
    X0, X1, Y0, Y1 = 0.10, 0.48, -0.20, 0.72                     # m, shown area (env frame)
    k = W / (Y1 - Y0)
    H = int(round((X1 - X0) * k))
    img = np.full((H, W, 3), 245, np.uint8)
    to_px = lambda x, y: (int(round((y - Y0) * k)), int(round((x - X0) * k)))
    cv2.rectangle(img, to_px(0.131, -0.741), to_px(0.93, 0.821), (200, 200, 200), -1)    # real table top (measured)
    cv2.line(img, to_px(0.131, Y0), to_px(0.131, Y1), (90, 90, 90), 2)
    label(img, "table edge (robot side), x = 0.131 m", (to_px(0.131, Y0)[0] + 10, to_px(0.131, Y0)[1] - 8), 0.6)
    for gx in np.arange(0.15, X1, 0.05):
        cv2.line(img, to_px(gx, Y0), to_px(gx, Y1), (220, 220, 220), 1)
        cv2.putText(img, f"x {gx:.2f}", (4, to_px(gx, Y0)[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
    for gy in np.arange(-0.1, Y1, 0.1):
        cv2.line(img, to_px(X0, gy), to_px(X1, gy), (220, 220, 220), 1)
        cv2.putText(img, f"y {gy:+.1f}", (to_px(X1, gy)[0] + 3, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
    half = np.asarray(size[:2]) / 2
    anchors = []
    for x, y, yaw in [(p[0], p[1], p[2] if len(p) > 2 else 0.0) for p in pts]:
        c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        corners = [(x + c * dx - s_ * dy, y + s_ * dx + c * dy) for dx, dy in
                   ((-half[0], -half[1]), (half[0], -half[1]), (half[0], half[1]), (-half[0], half[1]))]
        poly = np.array([to_px(*q) for q in corners], np.int32)
        cv2.fillConvexPoly(img, poly, (60, 170, 120))
        cv2.polylines(img, [poly], True, (30, 90, 60), 2, cv2.LINE_AA)
        px, py = to_px(x, y)
        anchors.append((px, py + 8))
    for i, org in enumerate(place_labels(anchors, 0.7)):
        label(img, str(i + 1), org, 0.7)
    return img


def main():
    real_dir, sim_dir, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    pos = json.load(open(POSITIONS))
    cam, trials = pos["camera"], pos["trials"][SESSION]
    meta = json.load(open(os.path.join(sim_dir, "meta.json")))
    s = meta["scale"]                                            # sim renders: 1920 x 1080 for scale 0.5
    pts = meta["points"]
    assert len(pts) == len(trials) == 25

    real4k, real_masks = real_composite(real_dir, trials, cam)
    real = cv2.resize(real4k, (int(3840 * s), int(2160 * s)), interpolation=cv2.INTER_AREA)
    real_masks = [cv2.resize(m.astype(np.uint8), real.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0 for m in real_masks]
    sim, sim_masks = sim_composite(sim_dir, meta, cam, s)
    blend = cv2.addWeighted(real, 0.5, sim, 0.5, 0)
    cv2.imwrite(os.path.join(out_dir, "real_all25.png"), real)
    cv2.imwrite(os.path.join(out_dir, "sim_all25.png"), sim)
    cv2.imwrite(os.path.join(out_dir, "blend_all25.png"), blend)

    # crop around the blocks; labels = trial video number, above each block's top face (projected)
    ys, xs = np.nonzero(np.any(np.stack(real_masks + sim_masks), 0))
    x0, x1 = max(0, xs.min() - 140), min(real.shape[1], xs.max() + 140)
    y0, y1 = max(0, ys.min() - 90), min(real.shape[0], ys.max() + 60)
    W = 1920
    k = W / (x1 - x0)
    tops = project(np.array([[q[0], q[1], q[2] + meta["block_size"][2] / 2 + 0.012] for q in meta["poses7"]]), cam, s)
    orgs = place_labels([((u - x0) * k, (v - y0) * k) for u, v in tops], 0.75)

    def crop(img):
        c = cv2.resize(img[y0:y1, x0:x1], (W, int(round((y1 - y0) * k))), interpolation=cv2.INTER_CUBIC)
        for i, org in enumerate(orgs):
            label(c, str(i + 1), org, 0.75)
        return c

    full = np.hstack([cv2.resize(real, (W // 2, int(W / 2 * 9 / 16))), cv2.resize(sim, (W // 2, int(W / 2 * 9 / 16)))])
    cv2.rectangle(full, (int(x0 / 2), int(y0 / 2)), (int(x1 / 2), int(y1 / 2)), (0, 200, 255), 2)
    cv2.rectangle(full, (W // 2 + int(x0 / 2), int(y0 / 2)), (W // 2 + int(x1 / 2), int(y1 / 2)), (0, 200, 255), 2)
    sheet = np.vstack([
        title_bar(W, "Phone view: real (left) | sim (right). Orange box = zoomed area. Sim robot at the eval's yaml start pose."),
        full,
        title_bar(W, "REAL - first frames of the 25 visual-DR block-pick rollouts, combined (numbers = trial video)"),
        crop(real),
        title_bar(W, "SIM - aligned scene, same camera, block at each of the 25 eval positions (all rendered at once)"),
        crop(sim),
        title_bar(W, "SUPERIMPOSED - real and sim at 50 % each (a single sharp block = sim matches real)"),
        crop(blend),
        title_bar(W, "TOP VIEW - the 25 eval block poses on the measured real table (env frame, robot at the top)"),
        top_view(pts, meta["block_size"], W),
    ])
    cv2.imwrite(os.path.join(out_dir, "block_layout_real_vs_sim.png"), sheet)
    print("wrote", out_dir, sheet.shape)


if __name__ == "__main__":
    main()
