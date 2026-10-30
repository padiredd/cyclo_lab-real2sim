"""Geometry of the can and the tray (pure numpy; meshes as (points, triangles, normals, uvs) with metres, z up, origin
at the bottom centre: the object stands on the table at z = 0).

Can: Pepsi 7.5 fl oz mini can (Canpack 22.2 cl 'fit' / Ball 7.5 oz specs): body 57.6 mm, height 103.8 mm, neck 52.3 mm,
standing ring 45.5 mm. A lathe (surface of revolution) of one profile, split into
  printed   the blue printed metal: bottom chime -> body -> shoulder -> neck (carries the label UVs)
  bottom    bare aluminium underneath: standing ring and the domed base
  lid       bare aluminium on top: double seam, countersink and the lid panel
plus the pull tab (a flat aluminium ring). Collision: the convex hull of the outer profile (collision_points).

Cup: the blue plastic tumbler (user, 2026-10-29): 3.5 in rim, 2.5 in bottom, 5.5 in tall, straight taper; one lathe of
the outer wall, rolled rim, inner wall and recessed foot (cup_meshes). Collision: a solid taper with a straight grip
band at the top (cup_collision_parts).

Tray: the woven bamboo tray (user photos): 28 cm square at the rim (11 in, user), 5 cm tall (user), walls flaring out
from a ~24.5 cm base, rounded corners; parts
  floor     flat woven floor (weave texture, planar UVs)
  walls     flared woven walls (u along the perimeter, v up the slant, same texel scale as the floor)
  rim       the bent-bamboo band around the top (7 x 12 mm cross-section)
Collision: a floor box and 4 slanted wall boxes (tray_colliders).
"""
import math

import numpy as np

# ---------------------------------------------------------------------------------------------------- can
CAN_SEGMENTS = 96
# (r, z) in mm, from the centre of the base, outward over the standing ring, up the body, over the seam, to the lid
# centre. Indices split the parts (shared points are duplicated per part).
CAN_PROFILE_MM = [
    (0.0, 9.5), (8.0, 9.0), (14.0, 7.6), (18.5, 5.4), (21.2, 2.8), (22.4, 0.8), (22.75, 0.0),     # domed base -> ring
    (23.4, 0.15), (24.2, 0.5),                                                                     # ring outer edge
    (25.2, 1.1), (26.4, 2.2), (27.5, 3.8), (28.3, 5.8), (28.7, 7.8), (28.8, 9.5),                 # chime (printed)
    (28.8, 30.0), (28.8, 60.0), (28.8, 87.0),                                                      # body
    (28.6, 90.0), (28.1, 92.6), (27.4, 94.8), (26.7, 96.6), (26.2, 97.8),                          # shoulder -> neck
    (26.5, 98.6), (26.75, 99.8), (26.75, 102.6), (26.55, 103.5), (26.1, 103.8),                    # double seam
    (25.6, 103.6), (25.3, 102.6), (24.9, 100.9), (24.4, 100.4), (23.8, 100.6),                     # countersink
    (12.0, 100.7), (0.0, 100.7),                                                                    # lid panel
]
CAN_PARTS = {"bottom": (0, 9), "printed": (8, 23), "lid": (22, 35)}   # [start, end) profile index ranges
CAN_HEIGHT, CAN_RADIUS = 0.1038, 0.0288


def _lathe(profile, segments, uv_v=None):
    """Surface of revolution of profile [(r, z)] (m) about z; outward normals for a bottom-centre -> top-centre profile.
    Returns points (P, 3), triangles (T, 3), normals (P, 3), uvs (P, 2): u = angle / 2 pi, v = uv_v per profile point."""
    prof = np.asarray(profile, float)
    n = len(prof)
    ang = np.linspace(0.0, 2 * np.pi, segments + 1)                 # seam column duplicated for the UVs
    tang = np.gradient(prof, axis=0)
    nrm2 = np.stack([tang[:, 1], -tang[:, 0]], 1)                   # (dz, -dr): outward for this traversal
    nrm2 /= np.linalg.norm(nrm2, axis=1, keepdims=True) + 1e-12
    c, s = np.cos(ang), np.sin(ang)
    pts = np.stack([prof[:, 0, None] * c[None], prof[:, 0, None] * s[None], np.repeat(prof[:, 1, None], len(ang), 1)], -1)
    nrm = np.stack([nrm2[:, 0, None] * c[None], nrm2[:, 0, None] * s[None], np.repeat(nrm2[:, 1, None], len(ang), 1)], -1)
    v = np.zeros(n) if uv_v is None else np.asarray(uv_v, float)
    uvs = np.stack([np.repeat((ang / (2 * np.pi))[None], n, 0), np.repeat(v[:, None], len(ang), 1)], -1)
    idx = np.arange(n * len(ang)).reshape(n, len(ang))
    tris = []
    for i in range(n - 1):
        for j in range(segments):
            a, b, cc, d = idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j]
            tris += [[a, b, cc], [a, cc, d]]
    return pts.reshape(-1, 3), np.asarray(tris), nrm.reshape(-1, 3), uvs.reshape(-1, 2)


def can_meshes(segments=CAN_SEGMENTS):
    """{part: (points, triangles, normals, uvs)} for bottom, printed, lid and tab."""
    prof = np.asarray(CAN_PROFILE_MM) / 1000.0
    out = {}
    for name, (i0, i1) in CAN_PARTS.items():
        p = prof[i0:i1]
        v = None
        if name == "printed":                                       # label v = arc length fraction up the profile
            seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            v = seg / seg[-1]
        out[name] = _lathe(p, segments, v)
    out["tab"] = can_tab()
    return out


def can_tab(z=0.1009, thickness=0.0006):
    """The pull tab: a flat stadium-shaped aluminium ring (outer 19 x 11 mm, finger hole 8 x 5 mm), riveted near the lid
    centre, pointing along +x. Built as a strip between the outer and the hole outline (same angular samples)."""
    def stadium(cx, length, width, k=48):
        r = width / 2; half = length / 2 - r
        t = np.linspace(0, 2 * np.pi, k, endpoint=False)
        x = np.where(np.cos(t) >= 0, half, -half) + r * np.cos(t)
        return np.stack([cx + x, r * np.sin(t)], 1)
    outer, hole = stadium(0.0055, 0.019, 0.011), stadium(0.0095, 0.008, 0.005)
    k = len(outer)
    pts, tris, nrm = [], [], []
    for zz, up in ((z + thickness, 1.0), (z, -1.0)):                 # top and bottom faces
        base = len(pts)
        pts += [[x, y, zz] for x, y in outer] + [[x, y, zz] for x, y in hole]
        nrm += [[0, 0, up]] * (2 * k)
        for i in range(k):
            j = (i + 1) % k
            o0, o1, h0, h1 = base + i, base + j, base + k + i, base + k + j
            tris += [[o0, o1, h1], [o0, h1, h0]] if up > 0 else [[o0, h1, o1], [o0, h0, h1]]
    for ring, sign in ((outer, 1.0), (hole, -1.0)):                  # outer side wall and the hole's wall
        base = len(pts)
        cen = ring.mean(0)
        for x, y in ring:
            d = np.array([x, y]) - cen; d = sign * d / (np.linalg.norm(d) + 1e-12)
            pts += [[x, y, z], [x, y, z + thickness]]; nrm += [[d[0], d[1], 0]] * 2
        for i in range(k):
            j = (i + 1) % k
            a, b, c, d = base + 2 * i, base + 2 * j, base + 2 * j + 1, base + 2 * i + 1
            tris += [[a, b, c], [a, c, d]] if sign > 0 else [[a, c, b], [a, d, c]]
    pts = np.asarray(pts)
    return pts, np.asarray(tris), np.asarray(nrm, float), np.zeros((len(pts), 2))


def can_collision_points(segments=32):
    """Points whose convex hull is the can's collision shape (outer profile only)."""
    prof = np.asarray(CAN_PROFILE_MM) / 1000.0
    outer = prof[(prof[:, 0] >= 22.0e-3)]
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    return np.concatenate([np.stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, z)], 1) for r, z in outer])


# ---------------------------------------------------------------------------------------------------- cup
# The blue plastic tumbler (user photo data_local/can_tray_photos/cup_top_3p5in.jpg + user measurements, 2026-10-29):
# 3.5 in across the rim, 2.5 in across the bottom, 5.5 in tall, straight taper. Thin wall, rolled rim, recessed foot.
CUP = dict(top_d=0.0889, bottom_d=0.0635, height=0.1397, wall=0.0015, base=0.0022, foot=0.0025, bead=0.0013)


def cup_profile_mm(c=CUP):
    """(r, z) mm, underside centre -> foot ring -> outer wall -> rolled rim -> inner wall -> inside bottom centre."""
    rb, rt, h = c["bottom_d"] * 500, c["top_d"] * 500, c["height"] * 1000
    w, base, foot, bead = c["wall"] * 1000, c["base"] * 1000, c["foot"] * 1000, c["bead"] * 1000
    slope = (rt - rb) / h                                          # radius gained per mm of height
    r_at = lambda z: rb + slope * z
    prof = [(0.0, foot), (rb - 4.0, foot), (rb - 2.2, foot * 0.4), (rb - 1.2, 0.0), (rb - 0.3, 0.3), (r_at(1.5), 1.5)]
    prof += [(r_at(z), z) for z in np.linspace(6, h - 2 * bead, 12)]                       # outer wall
    cx, cz = r_at(h - bead) + 0.2, h - bead                                                # rolled rim: a round bead
    prof += [(cx + bead * math.cos(a), cz + bead * math.sin(a)) for a in np.radians(np.linspace(-60, 180, 9))]
    prof += [(r_at(z) - w, z) for z in np.linspace(h - 2 * bead - 0.5, foot + base + 3, 12)]  # inner wall, down
    prof += [(r_at(foot + base) - w - 1.5, foot + base), (0.0, foot + base)]               # inside bottom
    return prof


def cup_meshes(segments=96):
    """{part: (points, triangles, normals, uvs)}: the whole cup as one lathe."""
    return {"body": _lathe(np.asarray(cup_profile_mm()) / 1000.0, segments)}


CUP_GRIP_BAND_Z = 0.11          # m; from here up the collider is a cylinder at the rim's width (see cup_collision_parts)


def cup_collision_parts(segments=32):
    """[points] per convex collision part: the taper below CUP_GRIP_BAND_Z and a straight band (at the rim bead's radius)
    above it. A rigid tapered cup squeezed by parallel pads touches them only along the widest edge and pops out (a
    real plastic cup flexes and conforms); the band gives the pads a surface to press on. It sticks out at most
    ~4 mm past the visual taper, at the band's bottom; the collider is invisible."""
    rb, rt, h = CUP["bottom_d"] / 2, CUP["top_d"] / 2 + CUP["bead"], CUP["height"]
    r_band = rb + (CUP["top_d"] / 2 - rb) * CUP_GRIP_BAND_Z / h
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = lambda r, z: np.stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, z)], 1)
    return [np.concatenate([ring(rb, 0.0), ring(r_band, CUP_GRIP_BAND_Z)]),
            np.concatenate([ring(rt, CUP_GRIP_BAND_Z), ring(rt, h)])]


# ---------------------------------------------------------------------------------------------------- tray
TRAY = dict(top=0.280, top_radius=0.045, base=0.245, base_radius=0.030, height=0.050, floor_z=0.004,
            rim_width=0.007, rim_height=0.012, wall_rings=6, perimeter_points=160)
WEAVE_TILE_M = 0.0436            # m per weave texture tile (4 periods of 1.09 cm, textures.py)
RIM_TILE_M = 0.30                # m of rim per rim texture repeat


def rounded_square(size, radius, n):
    """(n, 2) points around a rounded square (counter-clockwise from +x), sampled at equal perimeter fractions, and the
    (n, 2) outward unit normals. Same n -> corresponding points on squares of different sizes."""
    h = size / 2 - radius
    straight, arc = 2 * h, math.pi * radius / 2
    L = 4 * (straight + arc)
    pts, nrm = [], []
    for k in range(n):
        s = (k / n) * L + straight / 2                               # start mid-way along the +x side
        s %= L
        side, rem = int(s // (straight + arc)), s % (straight + arc)
        rot = side * math.pi / 2
        if rem < straight:                                            # straight edge, in the frame of side 0 (+x)
            p, q = (size / 2, -h + rem), (1.0, 0.0)
        else:
            a = (rem - straight) / radius
            p, q = (h + radius * math.cos(a), h + radius * math.sin(a)), (math.cos(a), math.sin(a))
        c, sn = math.cos(rot), math.sin(rot)
        pts.append((c * p[0] - sn * p[1], sn * p[0] + c * p[1])); nrm.append((c * q[0] - sn * q[1], sn * q[0] + c * q[1]))
    return np.asarray(pts), np.asarray(nrm), L


def tray_meshes(t=TRAY):
    """{part: (points, triangles, normals, uvs)} for floor, walls and rim."""
    n = t["perimeter_points"]
    out = {}
    # floor: fan from the centre, planar UVs
    ring, _, _ = rounded_square(t["base"], t["base_radius"], n)
    pts = np.r_[[[0.0, 0.0]], ring]
    p3 = np.c_[pts, np.full(len(pts), t["floor_z"])]
    tris = np.asarray([[0, 1 + k, 1 + (k + 1) % n] for k in range(n)])
    out["floor"] = (p3, tris, np.tile([0.0, 0.0, 1.0], (len(p3), 1)), pts / WEAVE_TILE_M)
    # walls: rings from the floor outline up to the bottom of the rim, flaring out (a slight outward bulge)
    z_top = t["height"] - t["rim_height"] / 2
    rings, rnorm, lens = [], [], []
    for i in range(t["wall_rings"]):
        f = i / (t["wall_rings"] - 1)
        g = f ** 0.85                                                  # flare a bit faster near the top
        size = t["base"] + (t["top"] - t["rim_width"] - t["base"]) * g
        radius = t["base_radius"] + (t["top_radius"] - t["base_radius"]) * g
        r2, n2, L = rounded_square(size, radius, n)
        rings.append(np.c_[r2, np.full(n, t["floor_z"] + (z_top - t["floor_z"]) * f)]); rnorm.append(n2); lens.append(L)
    rings = np.asarray(rings)                                          # (R, n, 3)
    slant = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rings, axis=0), axis=2).mean(1))]
    L_mid = lens[len(lens) // 2]
    cols = np.r_[np.arange(n), 0]                                      # close the loop with a duplicated seam column
    P, N, UV, T = [], [], [], []
    for i in range(len(rings)):
        for c_i, k in enumerate(cols):
            P.append(rings[i, k]); N.append([*rnorm[i][k], 0.0])
            UV.append([(c_i / n) * L_mid / WEAVE_TILE_M, slant[i] / WEAVE_TILE_M])
    W = len(cols)
    for i in range(len(rings) - 1):
        for j in range(n):
            a, b, c, d = i * W + j, i * W + j + 1, (i + 1) * W + j + 1, (i + 1) * W + j
            T += [[a, b, c], [a, c, d]]
    out["walls"] = (np.asarray(P), np.asarray(T), np.asarray(N, float), np.asarray(UV))
    # rim: a rounded-rectangle tube swept along the top outline
    cen, cn, Lr = rounded_square(t["top"] - t["rim_width"], t["top_radius"] - t["rim_width"] / 2, n)
    w2, h2, rr = t["rim_width"] / 2, t["rim_height"] / 2, 0.0025
    sec = []                                                           # (offset outward, dz, normal_out, normal_z)
    for cx, cz, a0 in ((w2 - rr, h2 - rr, 0), (-w2 + rr, h2 - rr, 90), (-w2 + rr, -h2 + rr, 180), (w2 - rr, -h2 + rr, 270)):
        for a in np.radians(np.linspace(a0, a0 + 90, 5)):
            sec.append((cx + rr * math.cos(a), cz + rr * math.sin(a), math.cos(a), math.sin(a)))
    sec.append(sec[0])
    zc = t["height"] - h2
    P, N, UV, T = [], [], [], []
    m = len(sec)
    for c_i, k in enumerate(cols):
        for s_i, (o, dz, no, nz) in enumerate(sec):
            P.append([cen[k, 0] + o * cn[k, 0], cen[k, 1] + o * cn[k, 1], zc + dz])
            N.append([no * cn[k, 0], no * cn[k, 1], nz])
            UV.append([(c_i / n) * Lr / RIM_TILE_M, s_i / (m - 1)])
    for c_i in range(n):
        for s_i in range(m - 1):
            a, b = c_i * m + s_i, (c_i + 1) * m + s_i
            T += [[a, a + 1, b + 1], [a, b + 1, b]]
    out["rim"] = (np.asarray(P), np.asarray(T), np.asarray(N, float), np.asarray(UV))
    return out


def tray_colliders(t=TRAY, thickness=0.006):
    """[(name, centre (3,), size (3,), rot_xyz_deg (3,))] boxes: the floor and 4 walls slanted like the real ones."""
    base, top, h = t["base"], t["top"], t["height"]
    flare = (top - base) / 2
    tilt = math.degrees(math.atan2(flare, h))
    slant = math.hypot(flare, h)
    out = [("floor", np.array([0.0, 0.0, t["floor_z"] / 2]), np.array([base, base, t["floor_z"]]), np.zeros(3))]
    for name, ax, sign in (("wall_px", 0, 1), ("wall_nx", 0, -1), ("wall_py", 1, 1), ("wall_ny", 1, -1)):
        c = np.zeros(3); c[ax] = sign * (base / 2 + flare / 2 + thickness / 2); c[2] = h / 2
        size = np.array([thickness, (base + top) / 2, slant]) if ax == 0 else np.array([(base + top) / 2, thickness, slant])
        rot = np.array([0.0, sign * tilt, 0.0]) if ax == 0 else np.array([-sign * tilt, 0.0, 0.0])
        out.append((name, c, size, rot))
    return out
