"""Shape of the small sitting panda plush (2 user photos, 2026-11-19), numpy only (no Isaac Sim needed).

The toy is a smooth union of simple parts (ellipsoids and capsules), written as signed distance functions (SDF) and
turned into one closed triangle mesh with surface nets on a 1 mm grid. Every face is then given to the part it lies on:
  black   ears, arms, legs, the shoulder band (body above BAND_Z)
  white   the rest of the body, the tail, the back and sides of the head
  face    the front of the head and the muzzle: one mesh with a planar (y, z) projection onto face.png, which carries
          the eye patches, the embroidered eyes and the nose (build_softtoy_usd.py draws it)
Colliders: one convex hull per part group (body, head, ears, arms, legs), from the mesh vertices of that group.

Frame: x = front (the face looks along +x), y = the toy's left, z up; origin = the floor under the body's centre.
All sizes below are in mm at SCALE = 1 and were read off the photos (no ruler measurement yet): sitting height to the
top of the ears 126 mm, head 52 mm wide, 94 mm across the feet. A ruler measurement only needs SCALE (uniform) or the
part table changed, then a rebuild.
"""
import math

import numpy as np

SCALE = 1.0          # uniform scale on every size below (set it from a measured height: SCALE = measured / HEIGHT_MM)
GRID_MM = 1.0        # surface-nets cell size
HEIGHT_MM = 126.0    # top of the ears above the floor at SCALE 1 (the mesh's z extent)

# ---- parts (mm): kind, centre / end points, radii, smooth-union blend radius with what came before
PARTS = {
    #  name        kind        geometry                                                   blend
    "body_lo": ("ellipsoid", dict(c=(-4, 0, 27), r=(29, 32, 29)),                         0.0),
    "body_hi": ("ellipsoid", dict(c=(-3, 0, 58), r=(23, 26, 22)),                         8.0),
    "head":    ("ellipsoid", dict(c=(0, 0, 97), r=(23, 26, 25)),                          6.0),
    "muzzle":  ("ellipsoid", dict(c=(16, 0, 88), r=(11, 15, 10)),                         5.0),
    "ear_l":   ("ear",       dict(c=(-6, 19, 114), r=(3.5, 9.5, 9.0), tilt=45.0),         2.5),
    "ear_r":   ("ear",       dict(c=(-6, -19, 114), r=(3.5, 9.5, 9.0), tilt=-45.0),       2.5),
    "arm_l":   ("capsule",   dict(a=(5, 23, 66), b=(23, 25, 10), r=10.0),                 4.0),
    "arm_r":   ("capsule",   dict(a=(5, -23, 66), b=(23, -25, 10), r=10.0),               4.0),
    "leg_l":   ("capsule",   dict(a=(-4, 19, 16), b=(25, 33, 14), r=14.0),                5.0),
    "leg_r":   ("capsule",   dict(a=(-4, -19, 16), b=(25, -33, 14), r=14.0),              5.0),
    "tail":    ("ellipsoid", dict(c=(-32, 0, 13), r=(5, 5, 6)),                           2.0),
}
BAND_Z = (53.0, 57.0)      # body faces above this z are black (front, back): the shoulder band under the head
HEAD_C = PARTS["head"][1]["c"]
FACE_MIN_COS = 0.15        # head/muzzle faces whose direction from the head centre has x > this (of its length) = face
FACE_UV = dict(cy=0.0, cz=92.0, half=34.0)   # the face texture covers y, z in [c - half, c + half] (mm)

# what each part looks like and which collider it belongs to
MATERIAL = {"body_lo": "body", "body_hi": "body", "tail": "white", "head": "head", "muzzle": "head",
            "ear_l": "black", "ear_r": "black", "arm_l": "black", "arm_r": "black", "leg_l": "black", "leg_r": "black"}
COLLIDER = {"body_lo": "body", "body_hi": "body", "tail": "body", "head": "head", "muzzle": "head",
            "ear_l": "ear_l", "ear_r": "ear_r", "arm_l": "arm_l", "arm_r": "arm_r", "leg_l": "leg_l", "leg_r": "leg_r"}


# ------------------------------------------------------------------ signed distance functions (points (N, 3), mm)
def sd_ellipsoid(p, c, r):
    """Approximate SDF of an axis-aligned ellipsoid (Quilez's bound, exact on the axes)."""
    q = (p - np.asarray(c, float)) / np.asarray(r, float)
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / np.asarray(r, float), axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sd_ear(p, c, r, tilt):
    """A flat ellipsoid (thin along x) rolled `tilt` deg about x: the ears lean outward."""
    t = math.radians(tilt)
    q = p - np.asarray(c, float)
    y, z = q[:, 1] * math.cos(t) + q[:, 2] * math.sin(t), -q[:, 1] * math.sin(t) + q[:, 2] * math.cos(t)
    return sd_ellipsoid(np.stack([q[:, 0], y, z], 1), (0, 0, 0), r)


def sd_capsule(p, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    h = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - a - h[:, None] * ab, axis=1) - r


def part_sdf(name, p):
    kind, g, _ = PARTS[name]
    if kind == "ellipsoid":
        return sd_ellipsoid(p, g["c"], g["r"])
    if kind == "ear":
        return sd_ear(p, g["c"], g["r"], g["tilt"])
    return sd_capsule(p, g["a"], g["b"], g["r"])


def smin(a, b, k):
    """Polynomial smooth minimum (blend radius k mm; k = 0: plain union)."""
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def toy_sdf(p):
    """The whole toy: smooth union of the parts, cut flat at the floor (z = 0, softly, 2 mm)."""
    d = None
    for name, (_, _, k) in PARTS.items():
        s = part_sdf(name, p)
        d = s if d is None else smin(d, s, k)
    return -smin(-d, p[:, 2], 2.0)          # smooth max(d, -z)


def owner(p):
    """Index (into PARTS) of the part each point lies on: the nearest part surface."""
    return np.argmin(np.stack([part_sdf(n, p) for n in PARTS], 1), axis=1)


# ------------------------------------------------------------------ surface nets
def surface_nets(f, lo, hi, h):
    """Closed triangle mesh of {f < 0} inside the box lo..hi (mm) on a grid of cell size h.
    One vertex per sign-changing cell (the mean of its edge crossings, then projected onto the surface along the
    gradient), one quad (two triangles) per sign-changing grid edge. Returns points (V, 3), triangles (F, 3)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    v = f(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)).reshape(n)
    inside = v < 0
    # cells: corner offsets and the 12 edges as corner index pairs
    corners = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)])
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(corners[a] - corners[b]).sum() == 1]
    cv = np.stack([v[c[0]:n[0] - 1 + c[0], c[1]:n[1] - 1 + c[1], c[2]:n[2] - 1 + c[2]] for c in corners], -1)
    cin = cv < 0
    active = cin.any(-1) & ~cin.all(-1)
    idx = np.full(active.shape, -1, int)
    cells = np.argwhere(active)
    idx[active] = np.arange(len(cells))
    cvv = cv[active]                                                  # (C, 8)
    acc, cnt = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a, b in edges:
        va, vb = cvv[:, a], cvv[:, b]
        m = (va < 0) != (vb < 0)
        t = np.where(m, va / np.where(m, va - vb, 1.0), 0.0)
        pa, pb = corners[a], corners[b]
        acc += m[:, None] * (pa + t[:, None] * (pb - pa))
        cnt += m
    pts = lo + h * (cells + acc / np.maximum(cnt, 1)[:, None])
    for _ in range(3):                                                # project onto the zero level set
        d, g = f(pts), gradient(f, pts)
        pts = pts - (d / np.maximum((g * g).sum(1), 1e-9))[:, None] * g
    # quads: for every grid edge along axis `a` whose ends differ in sign, the 4 cells sharing that edge
    tris = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        sl0 = [slice(0, n[i]) for i in range(3)]; sl1 = list(sl0)
        sl0[a] = slice(0, n[a] - 1); sl1[a] = slice(1, n[a])
        flip = inside[tuple(sl0)] != inside[tuple(sl1)]
        e = np.argwhere(flip)
        e = e[(e[:, b] > 0) & (e[:, c] > 0) & (e[:, b] < n[b] - 1) & (e[:, c] < n[c] - 1)]
        outward = inside[tuple(e.T)]                                  # inside at the lower end: surface faces +a
        def cell(db, dc):
            q = e.copy(); q[:, b] -= db; q[:, c] -= dc
            return idx[tuple(q.T)]
        c00, c10, c11, c01 = cell(1, 1), cell(0, 1), cell(0, 0), cell(1, 0)
        q0 = np.stack([c00, c10, c11], 1); q1 = np.stack([c00, c11, c01], 1)
        r0 = np.stack([c00, c11, c10], 1); r1 = np.stack([c00, c01, c11], 1)
        tris += [np.where(outward[:, None], q0, r0), np.where(outward[:, None], q1, r1)]
    tris = np.concatenate(tris)
    return pts, tris[(tris >= 0).all(1)]


def gradient(f, p, eps=0.25):
    d = np.eye(3) * eps
    return np.stack([(f(p + d[i]) - f(p - d[i])) / (2 * eps) for i in range(3)], 1)


# ------------------------------------------------------------------ the toy
def build_mesh():
    """Returns dict with
      pts (V, 3) m, normals (V, 3), tris (F, 3)
      groups {"black", "white", "face"}: triangle indices of each look
      face_uv (V, 2): planar face-texture coordinates (used by the face triangles)
      colliders {name: (K, 3) m points}: one convex hull each
    """
    lo, hi = np.array([-45.0, -55.0, -3.0]), np.array([48.0, 55.0, 135.0])
    pts, tris = surface_nets(toy_sdf, lo, hi, GRID_MM)
    nrm = gradient(toy_sdf, pts)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    # faces must wind counter-clockwise seen from outside: check against the gradient
    fn = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    cen = pts[tris].mean(1)
    if (np.einsum("ij,ij->i", fn, gradient(toy_sdf, cen)) < 0).mean() > 0.5:
        tris = tris[:, [0, 2, 1]]
    names = list(PARTS)
    own = owner(cen)
    look = np.array([MATERIAL[names[i]] for i in own])
    # body: black shoulder band above BAND_Z (lower at the front than at the back), white below
    zb = np.interp(cen[:, 0], [-25.0, 25.0], [BAND_Z[1], BAND_Z[0]])
    look = np.where(look == "body", np.where(cen[:, 2] > zb, "black", "white"), look)
    # head + muzzle: the front is the face texture, the rest plain white
    dvec = cen - np.asarray(HEAD_C, float)
    front = dvec[:, 0] > FACE_MIN_COS * np.linalg.norm(dvec, axis=1)
    look = np.where(look == "head", np.where(front, "face", "white"), look)
    groups = {g: np.nonzero(look == g)[0] for g in ("black", "white", "face")}
    u = (pts[:, 1] - (FACE_UV["cy"] - FACE_UV["half"])) / (2 * FACE_UV["half"])
    v = (pts[:, 2] - (FACE_UV["cz"] - FACE_UV["half"])) / (2 * FACE_UV["half"])
    face_uv = np.stack([u, v], 1)             # seen from the front (+x), the toy's left (+y) is on the image's right
    vown = owner(pts)
    colliders = {}
    for name in dict.fromkeys(COLLIDER.values()):
        sel = np.isin(vown, [i for i, n in enumerate(names) if COLLIDER[n] == name])
        colliders[name] = pts[sel] * 1e-3 * SCALE
    return dict(pts=pts * 1e-3 * SCALE, normals=nrm, tris=tris, groups=groups, face_uv=face_uv, colliders=colliders)


def box_uv(pts, nrm, tris, tile_m=0.02):
    """Face-varying UVs (F*3, 2) for the fur noise: each triangle projected along its dominant normal axis."""
    fn = nrm[tris].mean(1)
    ax = np.abs(fn).argmax(1)
    p = pts[tris]                                                     # (F, 3, 3)
    uu = np.where(ax[:, None] == 0, p[:, :, 1], p[:, :, 0])
    vv = np.where(ax[:, None] == 2, p[:, :, 1], p[:, :, 2])
    return np.stack([uu, vv], -1).reshape(-1, 2) / tile_m


if __name__ == "__main__":       # quick numbers without Isaac Sim
    m = build_mesh()
    p = m["pts"]
    print(f"vertices {len(p)}, triangles {len(m['tris'])}, groups " + ", ".join(f"{k} {len(v)}" for k, v in m["groups"].items()))
    print("extent (m): x %.4f..%.4f  y %.4f..%.4f  z %.4f..%.4f" % (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(),
                                                                       p[:, 1].max(), p[:, 2].min(), p[:, 2].max()))
    for k, c in m["colliders"].items():
        print(f"  collider {k}: {len(c)} points, x {c[:, 0].min():.3f}..{c[:, 0].max():.3f} "
              f"y {c[:, 1].min():.3f}..{c[:, 1].max():.3f} z {c[:, 2].min():.3f}..{c[:, 2].max():.3f}")
