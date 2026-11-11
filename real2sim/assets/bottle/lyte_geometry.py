"""Geometry of the BODYARMOR LYTE 28 oz bottle and its opened 38 mm cap (user photos 2026-11-05 in
data_local/bottle_cap_photos/). Pure numpy; meshes are (points, triangles, normals, uvs) in metres, z up.

Sources (README "Dimensions"):
  bottle   the same blow mould as the BODYARMOR Fruit Punch 28 oz modelled for can_tray (shoulder, four grip grooves,
           smooth panel, clear base: compare bottle_lyte_28oz.jpg with ../../can_tray photo); width 3.39-3.42 in
           (Amazon / Rite Aid / Fleet Farm single-bottle listings; 12-pack case 14.13 x 10.2 x 8.46 in) -> 86 mm, so
           the can_tray profile (84 mm) is widened by 43/42 over the body, blended back to the original at the neck.
           Shoulder top and neck MEASURED on bottle_lyte_28oz.jpg (2026-11-05, user: "the structure below the cap is not
           that thin"; analysis/measure_shoulder.py, scale 24.6 px/mm from the 38.0 mm thread crests): the shoulder is a
           steep cone up to r 20.6 at z 181.4 (the sleeve's top edge), then a short flare into a WIDE 36.2 mm neck
           (8.5 mm straight), a 41.5 mm support ring (1.6 mm), the 41.5 mm tamper band (5.9 mm), the thread zone (10.7
           mm) and the mouth (36 mm lip). The Fruit Punch mould's narrow 28-35 mm stem was wrong for this bottle.
  finish   38 mm 3-start PET finish (4 mm pitch, 12 mm lead, crests 38.0 mm, root 36.0 mm (photo: lip 36.3), ridges at
           201-208.5 mm, mouth 210.5 mm); the tamper band stays on the neck after opening: white ring 193.8-199.7 mm,
           41.5 mm wide, right above the clear 41.5 mm support ring (192.2-193.8).
  cap      the opened shell (user: 3/8 in deep): rim to ceiling 9.5 mm, so screwed down its rim is at 201.0 mm and its
           ceiling rests on the mouth (210.5); top 1.5 mm -> 11.0 mm tall (side photo: height / width 0.30-0.36);
           41.5 mm over the knurl (= the band it was moulded with, measured). Outside: 114 vertical knurl ribs (FFT of cap_side.jpg) between a smooth 1.6 mm band
           at the rim and a 1.4 mm band at the top; inside: 3-start thread, a bore-seal ring that plugs the mouth, and an
           embossed starburst on the ceiling (cap_inside.jpg). Translucent natural PP.
Frames: the bottle's origin is its bottom centre; the cap's origin is its rim centre (screwed down = bottle z CAP_SEAT).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
from real2sim.assets.objects import geometry as G   # noqa: E402  (can_tray: lathe helpers, the Fruit Punch mould profile, the 38 mm thread)

WIDEN = 43.0 / 42.0                    # 84 -> 86 mm body
WIDEN_Z = (139.0, 175.0)               # mm: full widening below 139 (top of the shoulder curve), none above 175
# 3-start, lead 12 mm, neck ridges 201-208.5, mouth 210.5 (mm, bottle frame); root 36.0 / crests 38.0 mm (photo: lip 36.3)
SCREW = dict(G.SCREW, neck_root_r=18.0, depth=1.0, bore_bottom_z=193.0)
CAP_SEAT = 0.2010                      # m: rim of the screwed-down cap above the bottle's bottom
CAP = dict(depth=9.5, top=1.5, wall_in_r=19.3, out_r=20.65, knurl_r=20.75, knurl_root_r=20.4, ribs=114,
           knurl_z=(1.6, 9.6), edge_r=0.8, seal_r=(15.4, 16.4), seal_len=3.0,
           thread_z=(0.5, 7.5), thread_crest_r=18.3)          # mm, cap frame
CAP_H = (CAP["depth"] + CAP["top"]) / 1000.0                 # 0.011 m
BAND = dict(z=(193.8, 199.7), in_r=18.3, out_r=20.75)         # mm, bottle frame: the tamper band left on the neck
BOTTLE_H = SCREW["mouth_z"] / 1000.0                          # 0.2105 m without the cap; 0.212 m with it
RELEASE_RISE = SCREW["travel"]                                # 6.5 mm (~195 deg): the threads let go (can_tray probe)


def _widen(profile):
    out = []
    for r, z in profile:
        w = np.clip((WIDEN_Z[1] - z) / (WIDEN_Z[1] - WIDEN_Z[0]), 0.0, 1.0)
        out.append((r * (1.0 + (WIDEN - 1.0) * w), z))
    return out


# shoulder top MEASURED (r, z mm; measure_shoulder.py, right silhouette, both sides agree 173-179): replaces the Fruit
# Punch mould above z 160 (its shoulder pinched in to a 28 mm stem)
SHOULDER_TOP = [(33.6, 165.0), (32.2, 168.0), (30.5, 170.5), (28.5, 172.9), (26.3, 175.3), (24.1, 177.8),
                (22.7, 179.0), (21.5, 180.2), (20.6, 181.4)]
B_BASE = _widen(G._B_BASE)
B_SLEEVE = [p for p in _widen(G._B_SLEEVE) if p[1] <= 160.0] + SHOULDER_TOP
# above the sleeve: clear flare (glass, the drink shows through it), then the empty neck and the support ring
B_NECK_LOW = [(20.6, 181.4), (19.4, 182.2), (18.5, 183.2), (18.1, 184.3)]
B_NECK = [(18.1, 184.3), (18.1, 192.2), (20.75, 192.3), (20.75, 193.8), (18.0, 193.8)]
FULL = False                           # user 2026-11-05: the real bottle is EMPTY (no drink visuals; mass in build_lyte_usd)
FILL_Z = 183.5                         # mm: the drink reaches the flare at the top of the shoulder (bottle_lyte_28oz.jpg)
B_INSIDE = [(19.6, 179.5), (19.8, 181.4), (18.6, 182.6), (17.4, FILL_Z), (0.0, FILL_Z)]   # 0.8 mm inside the PET
BODY_R = 42.0 * WIDEN                                         # mm


def sleeve_arc():
    p = np.asarray(B_SLEEVE)
    return p[:, 1], np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def label_v(z_mm):
    z, s = sleeve_arc()
    return np.interp(z_mm, z, s) / s[-1]


def radius_mm(z_mm):
    p = np.asarray(B_BASE + B_SLEEVE + B_NECK_LOW[1:] + B_NECK[1:-1])
    return np.interp(z_mm, p[:, 1], p[:, 0])


def liquid_profile_mm(top=28.0, wall=0.8):
    inner = [(max(r - wall, 0.0), z + wall) for r, z in B_BASE]
    return inner + [(inner[-1][0], top), (0.0, top)]


def band_mesh(segments=96):
    """The tamper band left on the neck: a closed ring with chamfered edges (bottle frame)."""
    z0, z1 = BAND["z"]
    ri, ro = BAND["in_r"], BAND["out_r"]
    prof = [(ri, z0), (ro - 0.4, z0), (ro, z0 + 0.4), (ro, z1 - 0.3), (ro - 0.3, z1), (ri, z1)]
    rows = [(r, z) for r, z in prof]
    return G._param_solid(rows, segments)


class _lyte_screw:
    """Run can_tray's thread functions with this bottle's SCREW (root 36 mm, 1 mm deep, bore cut at 193 mm)."""
    def __enter__(self):
        self.saved, G.SCREW = G.SCREW, SCREW

    def __exit__(self, *exc):
        G.SCREW = self.saved


def finish_mesh():
    """The threaded finish (can_tray's 3-start solid) with this bottle's root/depth and its bore cut off just below the
    band (z 193; can_tray runs it down to 170 mm, which, rendered opaque, would hide the drink)."""
    with _lyte_screw():
        return G.neck_thread_mesh()


def bottle_meshes(segments=G.BOTTLE_SEGMENTS):
    """{part: (points, triangles, normals, uvs)}: base, sleeve (label UVs), neck_low, neck, inside, liquid, finish, band."""
    out = {}
    parts = {"base": B_BASE, "sleeve": B_SLEEVE, "neck_low": B_NECK_LOW, "neck": B_NECK}
    if FULL:                                    # the drink: in the neck (B_INSIDE) and in the clear base (liquid)
        parts["inside"] = B_INSIDE
    for name, prof in parts.items():
        v = None
        if name == "sleeve":
            _, s = sleeve_arc()
            v = s / s[-1]
        out[name] = G._lathe(np.asarray(prof) / 1000.0, segments, v)
    if FULL:
        out["liquid"] = G._lathe(np.asarray(liquid_profile_mm()) / 1000.0, segments)
    p, t, n = finish_mesh()
    out["finish"] = (p, t, n, np.zeros((len(p), 2)))
    p, t, n = band_mesh()
    out["band"] = (p, t, n, np.zeros((len(p), 2)))
    return out


def _rings(sel, segments):
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    return np.concatenate([np.stack([r * np.cos(ang), r * np.sin(ang), np.full_like(ang, z)], 1) for r, z in sel])


def bottle_collision_parts(segments=32):
    """[points (m)] per convex part: body (grooves filled), shoulder dome, neck below the support ring, support ring,
    and the finish with the tamper band (a cylinder at the band's width up to the mouth; the cap never touches it: the
    screw joint holds the cap, and bottle-cap collision is off)."""
    prof = np.asarray(B_BASE + B_SLEEVE) / 1000.0
    r, z = prof[:, 0], prof[:, 1]
    body = _rings(prof[(r >= 0.032) & (z <= 0.133)], segments)
    shoulder = _rings(prof[z >= 0.131], segments)
    neck = _rings([(0.0206, 0.1814), (0.0181, 0.1843), (0.0181, 0.1922)], segments)
    ring = _rings([(0.02075, 0.1922), (0.02075, 0.1938)], segments)
    s = SCREW
    crest = (s["neck_root_r"] + s["depth"]) / 1000
    finish = _rings([(0.0180, 0.1938), (BAND["out_r"] / 1000, BAND["z"][0] / 1000), (BAND["out_r"] / 1000, BAND["z"][1] / 1000),
                     (crest, s["neck_z"][0] / 1000), (crest, s["mouth_z"] / 1000)], segments)
    return [body, shoulder, neck, ring, finish]


# ---------------------------------------------------------------------------------------------------- cap
def _knurl(th):
    """Outer radius (mm) of the knurled band at angle th: CAP['ribs'] flat-topped ribs, rounded flanks."""
    c = CAP
    u = np.mod(th * c["ribs"] / (2 * np.pi), 1.0)                  # 0..1 across one rib period
    d = np.abs(u - 0.5) * 2.0                                       # 0 at the rib centre, 1 at the groove
    f = np.clip((d - 0.45) / 0.35, 0.0, 1.0)                        # flat crest 45 % of the period, then the flank
    return c["knurl_root_r"] + (c["knurl_r"] - c["knurl_root_r"]) * 0.5 * (1 + np.cos(np.pi * f))


def cap_solid(segments=None):
    """The cap shell as one closed solid (cap frame, m): smooth rim band -> knurled skirt -> smooth top band -> rounded
    edge -> top -> (0.4 mm centre hole, keeps the torus topology) -> ceiling -> bore-seal ring -> inner wall with the
    3-start thread -> rim. Used for the visual (translucent) and its convex hull for the collider."""
    c, s = CAP, SCREW
    seg = segments or c["ribs"] * 8
    k0, k1 = c["knurl_z"]
    H = c["depth"] + c["top"]
    rows = [(c["out_r"] - 0.25, 0.0), (c["out_r"], 0.3), (c["out_r"], k0 - 0.4)]
    for z in np.linspace(k0, k1, 6):
        rows.append((_knurl, z))
    rows += [(c["out_r"], k1 + 0.4), (c["out_r"], H - c["edge_r"]), (c["out_r"] - 0.25, H - 0.25), (c["out_r"] - c["edge_r"], H),
             (10.0, H), (0.4, H),                                                     # top
             (0.4, c["depth"]), (c["seal_r"][0] - 0.3, c["depth"]),                   # ceiling to the seal ring
             (c["seal_r"][0], c["depth"] - c["seal_len"] + 0.4), (c["seal_r"][0] + 0.3, c["depth"] - c["seal_len"]),
             (c["seal_r"][1] - 0.2, c["depth"] - c["seal_len"]), (c["seal_r"][1], c["depth"] - c["seal_len"] + 0.5),
             (c["seal_r"][1], c["depth"]), (c["wall_in_r"], c["depth"])]               # bore seal ring
    z0, z1 = c["thread_z"]
    seat = CAP_SEAT * 1000.0
    for z in np.r_[np.arange(c["depth"] - 0.5, z1 + 1.0, -1.0), np.arange(z1 + 1.0, z0 - 1.0 - 1e-9, -s["dz"] * 2),
                   np.arange(z0 - 1.0, 0.25, -0.5)]:
        if z <= 0.2:
            continue
        rows.append(((lambda th, z=z: c["wall_in_r"] - (c["wall_in_r"] - c["thread_crest_r"]) / s["depth"]
                      * G.thread_height(th, z + seat, "cap") * G._window(np.full_like(th, z), z0, z1, s["taper"])), z))
    rows.append((c["wall_in_r"], 0.0))
    with _lyte_screw():
        return G._param_solid(rows, seg)


def cap_collision_points(segments=48):
    """Convex hull points of the cap's outside (the knurl is 0.35 mm: a smooth cylinder at the crest radius)."""
    c = CAP
    H = c["depth"] + c["top"]
    return _rings([(c["out_r"] / 1000, 0.0), (c["knurl_r"] / 1000, c["knurl_z"][0] / 1000),
                   (c["knurl_r"] / 1000, c["knurl_z"][1] / 1000), (c["out_r"] / 1000, (H - c["edge_r"]) / 1000),
                   ((c["out_r"] - c["edge_r"]) / 1000, H / 1000)], segments)


def starburst_disc(radius=0.0150, z=None, segments=96):
    """A flat disc (cap frame) just below the ceiling carrying the embossed starburst texture (planar UVs 0..1)."""
    z = (CAP["depth"] - 0.15) / 1000.0 if z is None else z
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    pts = np.concatenate([[[0.0, 0.0, z]], np.stack([radius * np.cos(ang), radius * np.sin(ang), np.full_like(ang, z)], 1)])
    tris = np.asarray([[0, 1 + j, 1 + (j + 1) % segments] for j in range(segments)])
    nrm = np.tile([0.0, 0.0, -1.0], (len(pts), 1))
    uvs = 0.5 + 0.5 * pts[:, :2] / radius
    return pts, tris, nrm, uvs


if __name__ == "__main__":
    p, t, n = cap_solid()
    print(f"cap solid: {len(p)} points, {len(t)} triangles, z {p[:, 2].min() * 1000:.2f}..{p[:, 2].max() * 1000:.2f} mm, "
          f"r max {np.linalg.norm(p[:, :2], axis=1).max() * 1000:.2f} mm")
    print(f"body diameter {2 * BODY_R:.1f} mm; bottle {BOTTLE_H * 1000:.1f} mm, with cap {(CAP_SEAT + CAP_H) * 1000:.1f} mm; "
          f"cap ceiling at {(CAP_SEAT * 1000 + CAP['depth']):.1f} mm (mouth {SCREW['mouth_z']}); release rise "
          f"{RELEASE_RISE * 1000:.1f} mm = {RELEASE_RISE / (SCREW['lead'] / 1000) * 360:.0f} deg")
    print(f"circumference at the body {2 * math.pi * BODY_R:.1f} mm")
