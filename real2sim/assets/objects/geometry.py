"""Geometry of the can, the cup, the bottle and the tray (pure numpy; meshes as (points, triangles, normals, uvs) with metres, z up, origin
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

Bottle: BODYARMOR 28 fl oz sports-drink bottle (user photo): see the bottle section at the end.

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
# The cup of the cup-to-basket handover task (user measurements 2026-11-03): 6.25 in tall, 3.5 in across the top, 2 3/8 in
# across the bottom, a straight cone. Same wall/foot/rim details. Built as cup_handover.usda (build_usd.py cup_handover);
# CUP above stays as it was so the can_tray assets and data remain reproducible.
CUP_HANDOVER = dict(CUP, top_d=0.0889, bottom_d=0.060325, height=0.15875)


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


def cup_meshes(segments=96, c=CUP):
    """{part: (points, triangles, normals, uvs)}: the whole cup as one lathe."""
    return {"body": _lathe(np.asarray(cup_profile_mm(c)) / 1000.0, segments)}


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


CUP_HOLLOW_WALL = 0.012         # m, invisible collider wall (real 1.5 mm; thin enough that the inner pad stays well inside the rim, the fingers stop near 0.97; the pinch TCP sits on its mid-plane)


CUP_HOLLOW_BAND = 0.030         # m, the top of the collider wall is VERTICAL (constant radius) over this height: a pinch
                                # across a tapered wall gets edge contacts that shove the cup; the visual stays tapered


CUP_HOLLOW_GRIP_BAND = (0.025, 0.050)   # m: the collider wall is also VERTICAL here (at the band top's radius, <= 2.3 mm
                                        # outside the visual taper) where the right hand grips the body (near the bottom, as the
                                        # real right hand: it closes to 0.53 = ~63-70 mm), so parallel pads press a cylinder


def cup_hollow_collision_parts(segments=24, wall=CUP_HOLLOW_WALL, band=CUP_HOLLOW_BAND, grip_band=CUP_HOLLOW_GRIP_BAND, c=CUP,
                               solid_grip=False):
    """[points] per convex part of a HOLLOW cup collider (cup_basket task, 2026-11-02): a floor disc plus thin wall slabs
    around the circumference (`segments` sectors), so a gripper can pinch the rim with one pad inside and one outside, as
    the real robot does. Along the height each sector is split into pieces: tapered floor -> grip_band, VERTICAL over
    grip_band (body grasp), tapered up to the rim band, VERTICAL rim band (pinch). Each piece spans one angular sector (with
    a small overlap), between the outer radius and `wall` inside it; the floor is the bottom up to foot + base.
    solid_grip (2026-11-03, handover cup): everything below the top of grip_band is SOLID (a taper frustum + the vertical
    grip cylinder) instead of floor + wall slabs. The right hand squeezes the body there; squeezed hard, its pads sank
    4-8 mm into the slab seams. Nothing reaches inside the cup that low (the left pinches the rim, 16-26 mm below the top)."""
    rb, rt, h = c["bottom_d"] / 2, c["top_d"] / 2 + c["bead"], c["height"]
    z0 = c["foot"] + c["base"]
    r_at = lambda z: rb + (rt - rb) * z / h
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    floor = np.concatenate([np.stack([rb * np.cos(ang), rb * np.sin(ang), np.zeros_like(ang)], 1),
                            np.stack([rb * np.cos(ang), rb * np.sin(ang), np.full_like(ang, z0)], 1)])
    parts = [floor]
    step = 2 * np.pi / segments
    zb = h - band
    g0, g1 = grip_band if grip_band else (None, None)
    ring = lambda r, z: np.stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, z)], 1)
    # (z_lo, z_hi, outer radius at z_lo, outer radius at z_hi)
    if solid_grip:
        assert grip_band, "solid_grip needs a grip band"
        parts = [np.concatenate([ring(rb, 0.0), ring(r_at(g0), g0)]),           # solid taper up to the grip band
                 np.concatenate([ring(r_at(g1), g0), ring(r_at(g1), g1)])]      # solid vertical grip cylinder
        pieces = [(g1, zb, r_at(g1), r_at(zb)), (zb, h, rt, rt)]               # hollow wall slabs above
    elif grip_band:
        pieces = [(z0, g0, r_at(z0), r_at(g0)), (g0, g1, r_at(g1), r_at(g1)), (g1, zb, r_at(g1), r_at(zb)), (zb, h, rt, rt)]
    else:
        pieces = [(z0, zb, r_at(z0), r_at(zb)), (zb, h, rt, rt)]
    for k in range(segments):
        a0, a1 = k * step - 0.08 * step, (k + 1) * step + 0.08 * step
        for za, zz, ra, rz in pieces:
            pts = []
            for a in (a0, a1):
                for z, ro in ((za, ra), (zz, rz)):
                    ri = ro - wall
                    pts.append((ro * math.cos(a), ro * math.sin(a), z)); pts.append((ri * math.cos(a), ri * math.sin(a), z))
            parts.append(np.array(pts))
    return parts


# ---------------------------------------------------------------------------------------------------- tray
TRAY = dict(top=0.280, top_radius=0.045, base=0.245, base_radius=0.030, height=0.050, floor_z=0.004,
            rim_width=0.007, rim_height=0.012, wall_rings=6, perimeter_points=160)
BASKET = dict(TRAY, height=0.0826)   # cup_basket task: the same woven tray, 3.25 in tall (user measurement 2026-11-02)
BASKET_ROUND = dict(BASKET, fillet=0.025)   # the real basket's base (the top, upturned) curves into its walls
                                            # (real head / wrist frames, 2026-11-17; replay_test/look/README.md)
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
    fil = t.get("fillet", 0.0)
    if fil > 0:   # the floor (the top of the upturned basket) curves into the walls with this radius
        ring, _, _ = rounded_square(t["base"] - 2 * fil, max(0.004, t["base_radius"] - fil), n)
        pts = np.r_[[[0.0, 0.0]], ring]
        out["floor"] = (np.c_[pts, np.full(len(pts), t["floor_z"])], tris, np.tile([0.0, 0.0, 1.0], (len(pts), 1)),
                        pts / WEAVE_TILE_M)
        for phi in np.radians(np.linspace(0.0, 90.0, 7)[:-1]):        # quarter circle, floor -> wall (wall row 0)
            size = t["base"] - 2 * fil * (1 - math.sin(phi))
            radius = max(0.004, t["base_radius"] - fil * (1 - math.sin(phi)))
            r2, n2, L = rounded_square(size, radius, n)
            rings.append(np.c_[r2, np.full(n, t["floor_z"] + fil * (1 - math.cos(phi)))])
            rnorm.append(n2 * math.sin(phi)); lens.append(L)
    for i in range(t["wall_rings"]):
        f = i / (t["wall_rings"] - 1)
        g = f ** 0.85                                                  # flare a bit faster near the top
        size = t["base"] + (t["top"] - t["rim_width"] - t["base"]) * g
        radius = t["base_radius"] + (t["top_radius"] - t["base_radius"]) * g
        z = t["floor_z"] + (z_top - t["floor_z"]) * f
        if fil > 0 and z < t["floor_z"] + fil:                         # this part of the wall is the fillet now
            continue
        r2, n2, L = rounded_square(size, radius, n)
        rings.append(np.c_[r2, np.full(n, z)]); rnorm.append(n2); lens.append(L)
    rings = np.asarray(rings)                                          # (R, n, 3)
    slant = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rings, axis=0), axis=2).mean(1))]
    L_mid = lens[len(lens) // 2]
    cols = np.r_[np.arange(n), 0]                                      # close the loop with a duplicated seam column
    P, N, UV, T = [], [], [], []
    for i in range(len(rings)):
        for c_i, k in enumerate(cols):
            nxy = rnorm[i][k]
            P.append(rings[i, k]); N.append([*nxy, -math.sqrt(max(0.0, 1.0 - float(nxy @ nxy)))])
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
    fil = t.get("fillet", 0.0)
    out = [("floor", np.array([0.0, 0.0, t["floor_z"] / 2]), np.array([base - 2 * fil, base - 2 * fil, t["floor_z"]]),
            np.zeros(3))]
    for name, ax, sign in (("wall_px", 0, 1), ("wall_nx", 0, -1), ("wall_py", 1, 1), ("wall_ny", 1, -1)):
        hz = h - (fil if fil > 0 else 0.0)                              # with a fillet the walls start at its top
        zc = h - hz / 2
        off = flare * (zc / h)                                          # the slanted wall's outward offset at zc
        c = np.zeros(3); c[ax] = sign * (base / 2 + off + thickness / 2); c[2] = zc
        sl = math.hypot(flare * hz / h, hz)
        size = np.array([thickness, (base + top) / 2, sl]) if ax == 0 else np.array([(base + top) / 2, thickness, sl])
        rot = np.array([0.0, sign * tilt, 0.0]) if ax == 0 else np.array([-sign * tilt, 0.0, 0.0])
        out.append((name, c, size, rot))
        if fil > 0:   # the fillet as a 45 deg chamfer from the floor's edge (inset fil, z 0) to the wall's foot (z fil),
            # its outer face on that line like the floor's and the walls' outer faces
            k = thickness / 2 * math.sqrt(0.5)
            c = np.zeros(3); c[ax] = sign * (base / 2 - fil / 2 + k); c[2] = fil / 2 - k
            w = fil * math.sqrt(2.0) + thickness
            size = np.array([thickness, base - 2 * fil, w]) if ax == 0 else np.array([base - 2 * fil, thickness, w])
            rot = np.array([0.0, sign * 45.0, 0.0]) if ax == 0 else np.array([-sign * 45.0, 0.0, 0.0])
            out.append((name.replace("wall", "chamfer"), c, size, rot))
    return out


# ---------------------------------------------------------------------------------------------------- bottle
# BODYARMOR Zero Sugar Fruit Punch 28 fl oz (828 mL) PET bottle (user photo data_local/can_tray_photos/
# bottle_bodyarmor_28oz.jpg, 2026-10-30). Size: the only published figure is Amazon's single-bottle package
# 3.39 x 3.39 x 8.28 in (86 x 86 x 210 mm, 1.75 lb); the photo's stocky proportions agree, so the bottle is 210 mm tall
# and 84 mm across the body (a 28 oz Gatorade, for comparison, is ~240 x 79 mm). Confirm with a ruler.
# Bottom to top: clear PET base (standing ring 70 mm, ~16 mm tall) -> shrink sleeve over the body (foot bulge, a foot
# groove and 3 grip grooves 3.5 mm deep, then a smooth 37 mm panel) and the rounded shoulder -> clear neck: support ring,
# tamper band (stays on the neck once opened), threads and the open mouth at 208 mm -> the cap, a SEPARATE asset
# (cap.usda, 2026-10-30): white 38 mm closure, 40.4 mm wide, 16 mm tall, hollow, resting on the tamper band around
# the threads (collider 2.5 mm clear of them, so a slightly off-centre grip cannot jam cap and neck together) by gravity
# only, so it can be lifted off and put back. Bottle + cap = 210 mm.
BOTTLE = dict(height=0.2125, body_r=0.042, groove_r=0.0385, base_ring_r=0.035, cap_r=0.0205, sleeve_z=(0.016, 0.179),
              panel_z=(0.095, 0.132),        # the smooth panel between the top groove and the shoulder (the grip)
              neck_top=0.2105,                # the open mouth (bottle alone, without the cap)
              cap_seat_z=0.1935, cap_h=0.019) # screwed down, the cap's ceiling rests on the mouth and its rim is here;
                                              # cap origin = that rim. 38 mm finish: see NECK / SCREW below


def _bottle_groove(z, r=42.0, rg=38.5):
    """(r, z) mm of one rounded groove centred at z, from the body radius r down to rg and back."""
    return [(r - 0.7, z - 3.5), (rg + 0.7, z - 2.0), (rg, z), (rg + 0.7, z + 2.0), (r - 0.7, z + 3.5)]


_B_BASE = [(0.0, 7.0), (9.0, 6.5), (18.0, 5.0), (25.0, 3.0), (30.0, 1.2), (33.0, 0.2), (35.0, 0.0),     # domed base -> ring
           (37.0, 0.3), (39.0, 1.5), (40.5, 3.5), (41.3, 6.0), (41.6, 10.0), (41.6, 16.0)]                # clear base wall
_B_SLEEVE = ([(41.6, 16.0), (42.0, 20.0), (42.0, 28.0)] + _bottle_groove(31.5)                            # foot bulge, groove
             + [(42.0, 35.0), (42.0, 48.0)] + _bottle_groove(51.5)                                        # rib, groove
             + [(42.0, 55.0), (42.0, 68.0)] + _bottle_groove(71.5)
             + [(42.0, 75.0), (42.0, 88.0)] + _bottle_groove(91.5)
             + [(42.0, 95.0), (42.0, 115.0), (42.0, 132.0),                                               # smooth panel
                (41.6, 139.0), (40.3, 146.0), (38.2, 153.0), (35.0, 160.0), (30.8, 166.0), (25.8, 171.0),  # shoulder
                (20.4, 175.0), (16.0, 177.5), (14.0, 179.0)])
# the neck below the finish: the shoulder ends at the 35 mm neck root; support ring 42 mm at 191-194 (0.5 mm proud of the
# cap, as on the real bottle); above it the threaded finish is a separate parametric solid (neck_thread_mesh)
_B_NECK = [(14.0, 179.0), (17.5, 180.5), (17.5, 189.5), (21.0, 191.0), (21.0, 194.0), (17.5, 194.0)]
_B_INSIDE = [(16.5, 171.0), (0.0, 170.0)]                           # the drink's surface, seen down the 33 mm bore
BOTTLE_PARTS_MM = {"base": _B_BASE, "sleeve": _B_SLEEVE, "neck": _B_NECK, "inside": _B_INSIDE}
# THE SCREW THREAD, real geometry (2026-10-30): 38 mm 3-start juice / sports-drink finish (Cetie GME30.25 '38/33-16.5':
# thread diameter 38, bore 33, finish height 16.5 mm, 3 starts; alpaco.it: 4 mm pitch -> 12 mm lead, 1.6 mm deep). Right-
# hand: a counter-clockwise turn (from above) raises the cap lead / 2 pi = 1.91 mm per rad. The neck ridges run from
# z 201 to 208.5 mm, the cap's internal ridges sit 7-13 mm above its rim; screwed down they interleave, and after a rise
# of `travel` (~6.5 mm, about 2/3 turn: only the tapered run-outs still overlap) the cap lifts off. Both are closed meshes
# simulated with PhysX SDF collision (build_usd), so twisting, pulling and re-capping are all contact physics.
SCREW = dict(starts=3, pitch=4.0, lead=12.0, depth=1.5, travel=0.0065,   # free: probed 2026-10-30, the run-out tapers overlap earlier than 9 mm
             neck_root_r=17.5, neck_z=(201.0, 208.5), bore_r=16.5, mouth_z=210.5, bore_bottom_z=170.0,
             cap_out_r=20.5, cap_in_r=19.4, cap_thread_z=(7.0, 13.0), cap_ceiling_z=17.0, cap_top_z=19.0,
             ridge_base_hw=(0.9, 1.0), ridge_crest_hw=(0.25, 0.3), taper=1.0, segments=144, dz=0.2)   # (neck, cap) mm
# the cap's VISUAL lathe, in its own frame (origin = the centre of its bottom rim): cavity ceiling -> inner wall down ->
# rim -> outer wall up -> rounded top edge -> top centre (the cup's trick: outward normals on every face). 41 mm wide,
# 19 mm tall, 38.8 mm cavity (the internal thread is in the collision solid only, cap_thread_mesh)
CAP_PROFILE_MM = [(0.0, 17.0), (19.4, 17.0), (19.4, 0.0), (20.5, 0.0), (20.5, 17.4), (19.9, 18.5), (18.3, 19.0), (0.0, 19.0)]
BOTTLE_SEGMENTS = 96


def bottle_sleeve_arc():
    """(z (mm), s (mm)) along the sleeve profile: arc length from the sleeve's bottom edge. The label texture's v is
    s / s[-1], so a feature printed at height z sits at v = bottle_label_v(z)."""
    p = np.asarray(_B_SLEEVE)
    return p[:, 1], np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def bottle_label_v(z_mm):
    z, s = bottle_sleeve_arc()
    return np.interp(z_mm, z, s) / s[-1]


def bottle_radius_mm(z_mm):
    """Outer radius (mm) at height z (mm), along the whole profile (z is non-decreasing along it)."""
    p = np.asarray(_B_BASE + _B_SLEEVE + _B_NECK[:-1])
    return np.interp(z_mm, p[:, 1], p[:, 0])


def bottle_liquid_profile_mm(top=28.0, wall=0.8):
    """The drink seen through the clear base: the base profile shifted inside the PET wall, closed flat at z = top
    (under the sleeve, never visible)."""
    inner = [(max(r - wall, 0.0), z + wall) for r, z in _B_BASE]
    return inner + [(inner[-1][0], top), (0.0, top)]


def bottle_meshes(segments=BOTTLE_SEGMENTS):
    """{part: (points, triangles, normals, uvs)} for base, sleeve (label UVs), neck, inside, liquid and the threaded
    finish (no cap)."""
    out = {}
    for name, prof in BOTTLE_PARTS_MM.items():
        p = np.asarray(prof) / 1000.0
        v = None
        if name == "sleeve":
            _, s = bottle_sleeve_arc()
            v = s / s[-1]
        out[name] = _lathe(p, segments, v)
    out["liquid"] = _lathe(np.asarray(bottle_liquid_profile_mm()) / 1000.0, segments)
    p, t, n = neck_thread_mesh()
    out["finish"] = (p, t, n, np.zeros((len(p), 2)))
    return out


def _rings(sel, segments):
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    return np.concatenate([np.stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, z)], 1) for r, z in sel])


def bottle_collision_parts(segments=32):
    """[points] per convex collision part: the body (standing ring to the shoulder start; the grooves are filled, a rigid
    bottle's pads rest on the rib crests), the shoulder dome, and the neck with the support ring. The threaded finish
    above it is neck_thread_mesh (SDF)."""
    prof = np.asarray(_B_BASE + _B_SLEEVE + _B_NECK) / 1000.0
    r, z = prof[:, 0], prof[:, 1]
    return [_rings(prof[(r >= 0.032) & (z <= 0.133)], segments),
            _rings(prof[(z >= 0.131) & (z <= 0.1795) & (r >= 0.0139)], segments),
            _rings(prof[(z >= 0.1785) & (z <= 0.1941)], segments)]       # + neck_thread_mesh as an SDF collider


def cap_mesh(segments=BOTTLE_SEGMENTS):
    """(points, triangles, normals, uvs) of the hollow cap, origin at its bottom rim centre."""
    return _lathe(np.asarray(CAP_PROFILE_MM) / 1000.0, segments)


def _ridge(d_mm, base_hw, crest_hw, depth):
    """Height of a rounded trapezoid ridge at axial distance d_mm from its centre line (flat crest, cosine flanks)."""
    d = np.abs(d_mm)
    f = np.clip((d - crest_hw) / max(base_hw - crest_hw, 1e-6), 0.0, 1.0)
    return depth * 0.5 * (1.0 + np.cos(np.pi * f))


def _window(z, z0, z1, taper):
    """1 inside [z0 + taper, z1 - taper], cosine ramps to 0 at z0 and z1, 0 outside: the thread's run-in and run-out."""
    w = np.ones_like(z)
    w = np.where(z < z0 + taper, 0.5 * (1 - np.cos(np.pi * np.clip((z - z0) / taper, 0, 1))), w)
    w = np.where(z > z1 - taper, 0.5 * (1 - np.cos(np.pi * np.clip((z1 - z) / taper, 0, 1))), w)
    return np.where((z < z0) | (z > z1), 0.0, w)


def thread_height(theta, z_bottle, which):
    """Ridge height (mm) at angle theta (rad, counter-clockwise from +x) and height z_bottle (mm, bottle frame) for the
    3-start right-hand thread: which = "neck" (ridges centred at phase 0.5) or "cap" (phase 0, half a pitch away, so a
    cap at yaw 0 screwed down has its ridges in the neck's grooves)."""
    S = SCREW
    u = (z_bottle - S["lead"] / (2 * np.pi) * theta) / S["pitch"]           # helix phase, 1 per pitch
    centre = 0.5 if which == "neck" else 0.0
    d = (np.mod(u - centre + 0.5, 1.0) - 0.5) * S["pitch"]                   # axial distance to the nearest ridge (mm)
    k = 0 if which == "neck" else 1
    return _ridge(d, S["ridge_base_hw"][k], S["ridge_crest_hw"][k], S["depth"])


def _param_solid(rows, segments):
    """Closed solid from a loop of profile rows: rows = [(radius_fn or float, z)], radius_fn(theta) -> (segments,) radii.
    Consecutive rows (and the last with the first) are joined by quads around theta: a torus-topology watertight mesh.
    Returns points (m), triangles (outward winding, fixed by the signed volume) and area-weighted vertex normals."""
    th = np.arange(segments) * 2 * np.pi / segments
    pts = []
    for r, z in rows:
        rr = r(th) if callable(r) else np.full_like(th, float(r))
        pts.append(np.stack([rr * np.cos(th), rr * np.sin(th), np.full_like(th, float(z))], 1))
    pts = np.concatenate(pts) / 1000.0
    n = len(rows)
    tris = []
    for i in range(n):
        a, b = i * segments, ((i + 1) % n) * segments
        for j in range(segments):
            j2 = (j + 1) % segments
            tris += [[a + j, a + j2, b + j2], [a + j, b + j2, b + j]]
    tris = np.asarray(tris)
    p0, p1, p2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    if (p0 * fn).sum() < 0:                                                   # signed volume < 0: flip
        tris = tris[:, ::-1]; fn = -fn
    nrm = np.zeros_like(pts)
    for c in range(3):
        np.add.at(nrm, tris[:, c], fn)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    return pts, tris, nrm


def neck_thread_mesh(segments=None, dz=None):
    """The threaded finish as one closed solid (bottle frame, mm -> m): outer wall from the support ring (z 194) up to
    the mouth with the 3 ridges, the mouth lip, the bore down to the drink and back out. Visual and SDF collision."""
    S = SCREW
    seg, dz = segments or S["segments"], dz or S["dz"]
    rows = []
    zs = np.r_[np.arange(194.0, S["neck_z"][0] - 1.0, 1.0), np.arange(S["neck_z"][0] - 1.0, S["neck_z"][1] + 1.0 + 1e-9, dz),
               np.arange(S["neck_z"][1] + 2.0, S["mouth_z"] - 0.6, 1.0)]
    for z in zs:
        rows.append(((lambda th, z=z: S["neck_root_r"] + thread_height(th, z, "neck") * _window(np.full_like(th, z), *S["neck_z"], S["taper"])), z))
    rows += [(S["neck_root_r"] - 0.3, S["mouth_z"] - 0.2), (S["neck_root_r"] - 0.6, S["mouth_z"]),               # rounded lip
             (S["bore_r"] + 0.3, S["mouth_z"]), (S["bore_r"], S["mouth_z"] - 0.4),
             (S["bore_r"], S["bore_bottom_z"] + 1.0), (S["neck_root_r"], S["bore_bottom_z"])]                   # bore, bottom
    return _param_solid(rows, seg)


def cap_thread_mesh(segments=None, dz=None):
    """The cap as one closed solid with its internal thread (cap frame: origin = bottom rim centre, mm -> m). The ridge
    phase is written in the bottle frame of a cap screwed down at yaw 0 (rim at BOTTLE cap_seat_z), so it interleaves
    with the neck's ridges there. A 0.8 mm hole at the top centre keeps the torus topology; it is in the collision
    solid only (the visual cap is the CAP_PROFILE_MM lathe)."""
    S = SCREW
    seg, dz = segments or S["segments"], dz or S["dz"]
    seat = BOTTLE["cap_seat_z"] * 1000.0
    z0, z1 = S["cap_thread_z"]
    rows = []
    zs = np.r_[np.arange(0.0, z0 - 1.0, 1.0), np.arange(z0 - 1.0, z1 + 1.0 + 1e-9, dz), np.arange(z1 + 2.0, S["cap_ceiling_z"] - 0.5, 1.0)]
    for z in zs:
        rows.append(((lambda th, z=z: S["cap_in_r"] - thread_height(th, z + seat, "cap") * _window(np.full_like(th, z), z0, z1, S["taper"])), z))
    rows += [(S["cap_in_r"], S["cap_ceiling_z"]), (10.0, S["cap_ceiling_z"]), (0.4, S["cap_ceiling_z"]),      # ceiling
             (0.4, S["cap_top_z"]), (10.0, S["cap_top_z"]), (S["cap_out_r"] - 1.2, S["cap_top_z"]),             # top
             (S["cap_out_r"] - 0.3, S["cap_top_z"] - 0.6), (S["cap_out_r"], S["cap_top_z"] - 1.5),              # rounded edge
             (S["cap_out_r"], 6.0), (S["cap_out_r"], 0.0)]                                                       # outer wall, rim
    return _param_solid(rows, seg)
