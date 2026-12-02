"""Cup and basket start poses of the real cup-to-basket rollouts, from the front phone videos (2026-11-18).

The phone stood where it stood for the block-pick rollouts and only panned / zoomed between trials, so each trial's first
frame is registered to the block reference frame (pick_block_DP_Visual/1.mp4, first frame) with a SIFT homography (about 2 px
median at 4K) and the block camera solved by locate_blocks.py (block_positions.json "camera") is reused through it.

Cup: the blue cup below the table's far (robot-side) edge in the image; its lowest pixels are the front of its bottom rim on
the table, so the ray through them is cut with the table plane and moved back by the bottom radius, away from the camera.
Basket: upturned woven basket, a 0.280 m rounded square on the table (geometry.BASKET); its pose (x, y, yaw) is fitted so
the projected footprint's lower outline matches the lowest basket pixel of every image column.

Usage (host, replay-tools venv): python locate_cups.py <Cup_Handover dir> <block ref video> <block_positions.json> <out dir>
Writes <out dir>/cup_positions.json (all trials) and layouts_real_<policy>.json (rollout_cup.py --layouts) per policy, plus
check_<policy>.jpg overlays (projected cup circle + basket footprint on each first frame).
"""
import json, os, subprocess, sys
import cv2
import numpy as np
from scipy.optimize import least_squares

TOP = 0.743                                   # real table top (replay_test/look README "Table geometry")
TABLE = (0.131, 0.93, -0.741, 0.821)          # x0 x1 y0 y1
W, H = 3840, 2160
CUP_R_BOTTOM = 0.060325 / 2                   # geometry.CUP_HANDOVER
BASKET_HALF, BASKET_R = 0.140, 0.045          # geometry.TRAY top (on the table when upturned) / its corner radius
SC = 0.5                                      # SIFT on half-resolution frames
POLICIES = {"none": "Cup_handover_DP_none", "visual": "Cup_handover_DP_visual",
            "physical": "Cup_handover_DP_Physical", "both": "Cup_handover_DP_both"}


def rot(r):
    return cv2.Rodrigues(np.asarray(r, float))[0]


class Cam:
    """The block reference camera (locate_blocks.py model) seen through a homography ref -> this frame."""

    def __init__(self, cam, Hm):
        self.R, self.t, self.f = rot(cam["rvec"]), np.asarray(cam["t"], float), float(cam["f"])
        self.H, self.Hi = Hm, np.linalg.inv(Hm)

    def project(self, p):
        pc = (np.atleast_2d(p) - self.t) @ self.R
        uv = np.stack([self.f * pc[:, 0] / pc[:, 2] + W / 2, self.f * pc[:, 1] / pc[:, 2] + H / 2], -1)
        return cv2.perspectiveTransform(uv[None].astype(np.float64), self.H)[0]

    def to_plane(self, uv, z):
        q = cv2.perspectiveTransform(np.atleast_2d(uv)[None].astype(np.float64), self.Hi)[0]
        d = (self.R @ np.stack([(q[:, 0] - W / 2) / self.f, (q[:, 1] - H / 2) / self.f, np.ones(len(q))])).T
        s = (z - self.t[2]) / d[:, 2]
        return self.t + s[:, None] * d


def first_frame(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0", "-i", path, "-frames:v", "1", "-f", "image2pipe",
                          "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    return cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)


class Registrar:
    def __init__(self, ref_bgr):
        self.sift = cv2.SIFT_create(4000)
        g = cv2.resize(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None, fx=SC, fy=SC)
        self.k, self.d = self.sift.detectAndCompute(g, None)
        self.bf = cv2.BFMatcher()

    def __call__(self, bgr):
        g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None, fx=SC, fy=SC)
        k, d = self.sift.detectAndCompute(g, None)
        m = [a for a, b in self.bf.knnMatch(self.d, d, k=2) if a.distance < 0.75 * b.distance]
        src = np.float32([self.k[a.queryIdx].pt for a in m]) / SC
        dst = np.float32([k[a.trainIdx].pt for a in m]) / SC
        Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
        e = np.linalg.norm(cv2.perspectiveTransform(src[None], Hm)[0] - dst, axis=1)[inl.ravel() == 1]
        return Hm, int(inl.sum()), float(np.median(e))


def table_mask(cam, shape):
    x0, x1, y0, y1 = TABLE
    poly = cam.project(np.array([[x0, y0, TOP], [x0, y1, TOP], [x1, y1, TOP], [x1, y0, TOP]]))
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m, poly


def locate_cup(img, cam, tmask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 125) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 60)).astype(np.uint8)
    blue &= tmask                                    # below the robot-side table edge: the cup, not the poster tube
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(blue)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == k)
    rb = ys.max()
    sel = ys >= rb - 12
    u = float(np.median(xs[sel]))
    P = cam.to_plane([u, rb], TOP)[0]
    away = P[:2] - cam.t[:2]
    c = P[:2] + CUP_R_BOTTOM * away / np.linalg.norm(away)   # front of the bottom rim -> bottom centre (away from the camera)
    row = ys >= rb - 40
    width_px = float(np.percentile(xs[row], 98) - np.percentile(xs[row], 2))
    return {"x": float(c[0]), "y": float(c[1]), "pixel_bottom": [round(u, 1), int(rb)], "area_px": int(st[k, cv2.CC_STAT_AREA]),
            "bottom_width_px": round(width_px, 1)}


def footprint(cx, cy, yaw, hx=BASKET_HALF, hy=BASKET_HALF, z=TOP, r=BASKET_R, n=200):
    """Rounded rectangle outline (half sizes hx along its x, hy along its y, corner radius r) at height z, world frame.
    Default: the sim basket's 0.280 m square footprint on the table top."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = np.where(np.cos(t) >= 0, hx - r, r - hx) + r * np.cos(t)
    y = np.where(np.sin(t) >= 0, hy - r, r - hy) + r * np.sin(t)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y, np.full(n, z)], -1)


FLARE = (0.280 - 0.245) / 2        # geometry.TRAY: the walls step in this much from the table to the upturned base
BASKET_H = 0.0826


def basket_points(p):
    """Bottom footprint + top outline of a basket with pose/size p = (cx, cy, yaw, hx, hy)."""
    cx, cy, yaw, hx, hy = p
    return np.r_[footprint(cx, cy, yaw, hx, hy, TOP, BASKET_R),
                 footprint(cx, cy, yaw, hx - FLARE, hy - FLARE, TOP + BASKET_H, BASKET_R - FLARE / 2)]


def hull_outlines(uv, cols):
    """Lower and upper rows of the convex hull of the points uv at each column (nan outside)."""
    h = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(float)
    lo, up = np.full(len(cols), np.nan), np.full(len(cols), np.nan)
    a, b = h, np.roll(h, -1, 0)
    for i, u in enumerate(cols):
        m = (np.minimum(a[:, 0], b[:, 0]) <= u) & (np.maximum(a[:, 0], b[:, 0]) > u)
        if m.any():
            s = (u - a[m, 0]) / (b[m, 0] - a[m, 0])
            v = a[m, 1] + s * (b[m, 1] - a[m, 1])
            lo[i], up[i] = v.max(), v.min()
    return lo, up


def lower_outline(uv, cols):
    """For each image column in cols, the lowest row of the closed polygon uv (nan outside)."""
    out = np.full(len(cols), np.nan)
    a, b = uv, np.roll(uv, -1, 0)
    for i, u in enumerate(cols):
        m = (np.minimum(a[:, 0], b[:, 0]) <= u) & (np.maximum(a[:, 0], b[:, 0]) > u)
        if m.any():
            s = (u - a[m, 0]) / (b[m, 0] - a[m, 0])
            out[i] = np.max(a[m, 1] + s * (b[m, 1] - a[m, 1]))
    return out


def locate_basket(img, cam, tmask, cup_px=None):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    beige = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 30) & (hsv[..., 1] >= 30) & (hsv[..., 1] <= 150)
             & (hsv[..., 2] >= 90)).astype(np.uint8)
    # the basket stands on the table: keep the table and a band above it (its walls / top in the image)
    band = np.zeros_like(tmask)
    band[max(0, int(np.nonzero(tmask)[0].min()) - 500):] = 1
    beige &= band
    beige = cv2.morphologyEx(beige, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    beige = cv2.morphologyEx(beige, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(beige)
    if n < 2:
        return None
    # the biggest beige blob whose lower part lies on the table
    cand = [k for k in range(1, n) if (tmask[lab == k]).mean() > 0.2]
    if not cand:
        return None
    k = max(cand, key=lambda k: st[k, cv2.CC_STAT_AREA])
    blob = lab == k
    cols_all = np.nonzero(blob.any(0))[0]
    left, right = int(cols_all.min()), int(cols_all.max())
    cols = np.arange(left + 2, right - 1, 4)
    bottom = np.array([np.nonzero(blob[:, u])[0].max() for u in cols], float)
    cut_l, cut_r = left <= 5, right >= img.shape[1] - 6
    # The lowest basket pixel of each column, cut with the table plane: the front-bottom edge (a straight line, x about
    # constant) then the near side's bottom edge receding toward the robot. Front edge = RANSAC line x = a + b y through
    # the points within 3 cm of the front; its inliers' y range = the edge's length (corners trimmed alike at both ends).
    P = cam.to_plane(np.stack([cols, bottom], -1), TOP)[:, :2]
    cand = P[P[:, 0] > np.percentile(P[:, 0], 90) - 0.03]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(300):
        i, j = rng.choice(len(cand), 2, replace=False)
        if abs(cand[i, 1] - cand[j, 1]) < 0.05:
            continue
        b = (cand[j, 0] - cand[i, 0]) / (cand[j, 1] - cand[i, 1])
        a = cand[i, 0] - b * cand[i, 1]
        inl = np.abs(P[:, 0] - (a + b * P[:, 1])) < 0.006
        if best is None or inl.sum() > best[2].sum():
            best = (a, b, inl)
    a, b, inl = best
    A = np.stack([np.ones(inl.sum()), P[inl, 1]], 1)
    a, b = np.linalg.lstsq(A, P[inl, 0], rcond=None)[0]                 # refit on the inliers
    y_lo, y_hi = float(P[inl, 1].min()), float(P[inl, 1].max())
    yaw = -np.arctan(b)                                                   # edge direction (b, 1) = basket y-axis
    ym = (y_lo + y_hi) / 2
    mid = np.array([a + b * ym, ym])
    centre = mid - BASKET_HALF * np.array([np.cos(yaw), np.sin(yaw)])    # sim basket: its front face on the real one
    resid = np.abs(P[inl, 0] - (a + b * P[inl, 1]))
    return {"x": float(centre[0]), "y": float(centre[1]), "yaw_deg": float(np.degrees(yaw)),
            "front_edge_x": round(float(mid[0]), 4), "front_edge_y": [round(y_lo, 4), round(y_hi, 4)],
            "front_edge_len": round(y_hi - y_lo, 4), "edge_inliers": int(inl.sum()), "edge_rms_mm": round(1000 * float(np.sqrt((resid ** 2).mean())), 1),
            "cut_left": bool(cut_l), "cut_right": bool(cut_r), "cols": [left, right]}


def draw(img, cam, cup, bask, tpoly):
    out = img.copy()
    cv2.polylines(out, [np.round(tpoly).astype(np.int32)], True, (0, 255, 255), 3)
    if cup:
        t = np.linspace(0, 2 * np.pi, 60)
        ring = np.stack([cup["x"] + CUP_R_BOTTOM * np.cos(t), cup["y"] + CUP_R_BOTTOM * np.sin(t), np.full(60, TOP)], -1)
        cv2.polylines(out, [np.round(cam.project(ring)).astype(np.int32)], True, (0, 0, 255), 4)
    if bask:   # the sim basket at the fitted pose: footprint (magenta) and top (orange); the measured front edge (green)
        pts = basket_points((bask["x"], bask["y"], np.radians(bask["yaw_deg"]), BASKET_HALF, BASKET_HALF))
        cv2.polylines(out, [np.round(cam.project(pts[:200])).astype(np.int32)], True, (255, 0, 255), 4)
        cv2.polylines(out, [np.round(cam.project(pts[200:])).astype(np.int32)], True, (255, 128, 0), 3)
        b = np.tan(-np.radians(bask["yaw_deg"]))
        ys = np.array(bask["front_edge_y"])
        mx = bask["front_edge_x"] + b * (ys - ys.mean())
        cv2.polylines(out, [np.round(cam.project(np.stack([mx, ys, [TOP, TOP]], -1))).astype(np.int32)], False, (0, 220, 0), 6)
    return out


def main():
    root, ref_video, cam_json, out_dir = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    cam0 = json.load(open(cam_json))["camera"]
    reg = Registrar(first_frame(ref_video))
    result = {"camera": cam0, "reference": ref_video, "trials": {}}
    for pol, sess in POLICIES.items():
        d = os.path.join(root, sess)
        files = sorted([f for f in os.listdir(d) if f.endswith(".mp4")], key=lambda s: int("".join(c for c in s if c.isdigit())))
        tiles, layouts = [], []
        for f in files:
            img = first_frame(os.path.join(d, f))
            Hm, n_in, med = reg(img)
            cam = Cam(cam0, Hm)
            tmask, tpoly = table_mask(cam, img.shape)
            cup = locate_cup(img, cam, tmask)
            bask = locate_basket(img, cam, tmask)
            rec = {"video": f, "reg_inliers": n_in, "reg_median_px": round(med, 2), "cup": cup, "basket": bask}
            result["trials"].setdefault(pol, []).append(rec)
            print(f"{pol:9s} {f:7s} reg {n_in:4d} inl {med:4.1f}px | cup "
                  + (f"x {cup['x']:.3f} y {cup['y']:+.3f} w {cup['bottom_width_px']:.0f}px" if cup else "NOT FOUND")
                  + " | basket " + (f"x {bask['x']:.3f} y {bask['y']:+.3f} yaw {bask['yaw_deg']:+5.1f} front x {bask['front_edge_x']:.3f} len {bask['front_edge_len']:.3f} rms {bask['edge_rms_mm']}mm"
                                    f"{' cutL' if bask['cut_left'] else ''}" if bask else "NOT FOUND"), flush=True)
            if cup and bask:
                layouts.append({"video": f, "cup_xy_yaw": [round(cup["x"], 4), round(cup["y"], 4), 0.0],
                                "tray_xy_yaw": [round(bask["x"], 4), round(bask["y"], 4), round(bask["yaw_deg"], 2)]})
            im = cv2.resize(draw(img, cam, cup, bask, tpoly), (768, 432))
            cv2.putText(im, f, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2)
            tiles.append(im)
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate([np.concatenate(tiles[i:i + 5], 1) for i in range(0, len(tiles), 5)], 0)
        cv2.imwrite(os.path.join(out_dir, f"check_{pol}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        json.dump({"source": "real rollout first frames (locate_cups.py)", "policy": pol, "layouts": layouts},
                  open(os.path.join(out_dir, f"layouts_real_{pol}.json"), "w"), indent=1)
    json.dump(result, open(os.path.join(out_dir, "cup_positions.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
