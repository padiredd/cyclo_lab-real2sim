"""Search for a parked pose of the RIGHT arm that clears the whole throwing space.

The varied-basket throw needs the right half of the table free: baskets anywhere on it and the toy's arc up to ~0.75 m
above it. A pose passes when every right-arm point (links 3-7, the gripper parts and the midpoints between them):
  - stays out of the box above the table (x 0.03..1.0, y -0.85..0.85, table-5 cm .. table+0.90 m);
  - keeps >= 0.20 m from the torso axis and >= 0.15 m from the head, does not go behind x -0.30, stays above z 0.90;
  - is outside the head camera's image (the policy's main view);
  - has every joint >= 0.25 rad inside the URDF limits;
and the straight joint-space move from the home pose (at <= 0.6 rad/s on the robot) keeps the arm >= 8 cm above the
table and >= 0.15 m from the torso and the head at every step. Among the passing poses, the smallest move wins.
Run in the container: /isaac-sim/python.sh real2sim/tasks/toy_throw/varied/park_right_search.py
"""
import os, sys, json, numpy as np
sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import throw_opt as T

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "data_local", "outputs", "real2sim", "tasks", "toy_throw", "park_right" + os.environ.get("PARK_TAG", ""))
HEADCAM = os.path.join(ROOT, "data_local", "sim_demos", "toy_throw_natural", "episode_0000", "meta.json")
TAB = T.TABLE
a = T.Arm()
m, d = a.m, a.d
jr = [m.getJointId(f"arm_r_joint{i + 1}") for i in range(7)]
iq = np.array([m.joints[j].idx_q for j in jr])
LO = np.array([m.lowerPositionLimit[i] for i in iq]); HI = np.array([m.upperPositionLimit[i] for i in iq])
HOME = a.q0[iq].copy()
F = [m.getFrameId(n) for n in [f"arm_r_link{k}" for k in (2, 3, 4, 5, 6, 7)] +
     [f"gripper_r_{p}" for p in ("rh_p12_rn_base", "rh_p12_rn_r1", "rh_p12_rn_r2", "rh_p12_rn_l1", "rh_p12_rn_l2")]]
hc = json.load(open(HEADCAM))["head_cam"]
K, tcam = np.array(hc["K"]), np.array(hc["pos_env"])
w, x, y, z = hc["quat_w_ros"]
RC = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
HEAD = a.head


def points(qr):
    q = a.q0.copy(); q[iq] = qr
    a._fk(q)
    P = np.array([d.oMf[f].translation.copy() for f in F])
    mids = (P[:-1] + P[1:]) / 2
    return np.vstack([P[1:], mids])          # skip link2 itself (at the shoulder), keep its midpoint to link3


def torso_dist(P):
    # torso axis: x -0.05, y 0, z 0.40 .. 1.40
    zc = np.clip(P[:, 2], 0.40, 1.40)
    return np.sqrt((P[:, 0] + 0.05) ** 2 + P[:, 1] ** 2 + (P[:, 2] - zc) ** 2).min()


def box_margin(P):
    """>0: every point is outside the throwing box by this much."""
    inside = np.stack([P[:, 0] - 0.03, 1.0 - P[:, 0], P[:, 1] + 0.85, 0.85 - P[:, 1], P[:, 2] - (TAB - 0.05), TAB + 0.90 - P[:, 2]], 1)
    return float(-inside.min(1).max())        # for each point the depth inside (min over faces); worst point


def in_view(P):
    c = (P - tcam) @ RC
    uv = (K @ c.T).T
    ok = c[:, 2] > 0.02
    u, v = uv[:, 0] / np.where(ok, uv[:, 2], 1), uv[:, 1] / np.where(ok, uv[:, 2], 1)
    return bool((ok & (u > -10) & (u < 682) & (v > -10) & (v < 386)).any())


def check(qr):
    P = points(qr)
    head = np.linalg.norm(P[:, None] - HEAD[None], axis=-1).min()
    margin = min((qr - LO).min(), (HI - qr).min())
    over = P[:, 0] > 0.10
    near = dict(nbox=near_box_margin(P), occl=occludes(P) if NEAR and near_box_margin(P) > 0 else None,
                over_table=float((P[over, 2] - TAB).min()) if over.any() else 9.0)
    return dict(**near, box=box_margin(P), wide=float(-P[:, 1].min()), torso=torso_dist(P), head=float(head), behind=float(P[:, 0].min()),
                low=float(P[:, 2].min()), view=in_view(P), jmargin=float(margin))


WIDE = float(os.environ.get("PARK_MAX_WIDTH", "9"))   # m: no point further right than this (compact poses)


NEAR = os.environ.get("PARK_MODE", "") == "near"
# near mode (user 2026-11-20: "do not move it very away from the table, just enough that the basket can be randomized"):
# basket centre x 0.45-0.76 (its far side stays off the board at 0.92), y -0.45 .. +0.05; basket half-width 0.14.
BX, BY, BH = (0.45, 0.76), (-0.45, 0.05), 0.14
CLEAR = 0.10          # m: the right arm keeps this far outside the basket footprints
TOP = float(os.environ.get("PARK_TOP", "0.50"))   # m above the table kept clear over the basket region (throw space)


def near_box_margin(P):
    lo = np.array([BX[0] - BH - CLEAR, BY[0] - BH - CLEAR, TAB - 0.05])
    hi = np.array([BX[1] + BH + CLEAR, BY[1] + BH + CLEAR, TAB + TOP])
    depth = np.minimum(P - lo, hi - P).min(1)          # >0 inside the box
    return float(-depth.max())


GRID = np.array([(x, y, TAB + 0.06) for x in np.linspace(BX[0] - BH, BX[1] + BH, 7) for y in np.linspace(BY[0] - BH, BY[1] + BH, 7)])


_D = GRID - tcam
_L = np.linalg.norm(_D, axis=1)
_U = _D / _L[:, None]


def occludes(P, r=0.07):
    """Does any right-arm segment (radius r, sampled every 1/5) cut a camera ray to the basket region?"""
    S = (P[:-1, None] + (P[1:] - P[:-1])[:, None] * np.linspace(0, 1, 6)[None, :, None]).reshape(-1, 3)
    V = S - tcam
    t = np.clip(V @ _U.T, 0, _L[None])                     # (M, G)
    C = tcam + t[..., None] * _U[None]                      # closest ray points
    return bool((np.linalg.norm(S[:, None] - C, axis=-1) < r).any())


def passes(c):
    if NEAR:
        return (c["nbox"] > 0.0 and c["torso"] >= 0.20 and c["head"] >= 0.15 and c["over_table"] >= 0.08
                and c["jmargin"] >= 0.25 and not c["occl"])
    return (c["box"] > 0.05 and c["wide"] <= WIDE and c["torso"] >= 0.20 and c["head"] >= 0.15 and c["behind"] >= -0.30 and c["low"] >= 0.90
            and not c["view"] and c["jmargin"] >= 0.25)


def path_ok(qr, n=40):
    worst = dict(table=9.0, torso=9.0, head=9.0)
    for s in np.linspace(0, 1, n):
        q = HOME + (qr - HOME) * s
        P = points(q)
        over = P[:, 0] > 0.10
        if over.any():
            worst["table"] = min(worst["table"], float((P[over, 2] - TAB).min()))
        worst["torso"] = min(worst["torso"], torso_dist(P))
        worst["head"] = min(worst["head"], float(np.linalg.norm(P[:, None] - HEAD[None], axis=-1).min()))
    return worst["table"] >= 0.08 and worst["torso"] >= 0.15 and worst["head"] >= 0.15, worst


lo, hi = LO + 0.25, HI - 0.25
print("home right arm:", HOME.round(3), check(HOME))


def _chunk(seed, n=5000):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        qr = rng.uniform(lo, hi)
        c = check(qr)
        if passes(c):
            ok, wp = path_ok(qr)
            if ok:
                out.append((float(np.abs(qr - HOME).max()), qr, c, wp))
    return out


import multiprocessing as mp
n_tot = int(os.environ.get("PARK_SAMPLES", "120000"))
with mp.get_context("fork").Pool(int(os.environ.get("PARK_WORKERS", "32"))) as pool:
    found = [f for ch in pool.map(_chunk, range(max(1, n_tot // 5000))) for f in ch]
print(f"{len(found)} random poses pass (max width {WIDE} m)")
found.sort(key=lambda f: f[0])
# refine the best few: shrink the move toward home while still passing
best = []
for mv, qr, c, wp in found[:40]:
    lo_s, hi_s = 0.0, 1.0
    for _ in range(20):
        s = (lo_s + hi_s) / 2
        q = HOME + (qr - HOME) * s
        cc = check(q)
        if passes(cc) and path_ok(q)[0]:
            hi_s = s
        else:
            lo_s = s
    q = HOME + (qr - HOME) * hi_s
    best.append((float(np.abs(q - HOME).max()), q, check(q), path_ok(q)[1]))
best.sort(key=lambda f: f[0])
os.makedirs(OUT, exist_ok=True)
keep = []
for mv, q, c, wp in best[:8]:
    P = points(q)
    hand = P[np.argmax(np.linalg.norm(P - points(HOME)[0], axis=1))]
    print(f"move {mv:.2f} rad | q {np.round(q, 3).tolist()} | box margin {c['box']:.2f} torso {c['torso']:.2f} head {c['head']:.2f} "
          f"basket-box margin {c['nbox']:.2f} over table {c['over_table']:.2f} lowest z {c['low']:.2f} width {c['wide']:.2f} joint margin {c['jmargin']:.2f} | path: table {wp['table']:.2f} torso {wp['torso']:.2f} head {wp['head']:.2f} "
          f"| gripper at {np.round(points(q)[6], 2).tolist()}")
    keep.append(dict(q=np.round(q, 4).tolist(), move=mv, check=c, path=wp, gripper=np.round(points(q)[6], 3).tolist()))
json.dump(dict(home=HOME.tolist(), candidates=keep), open(os.path.join(OUT, "candidates.json"), "w"), indent=1)
print("wrote", os.path.join(OUT, "candidates.json"))
