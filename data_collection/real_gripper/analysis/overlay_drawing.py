"""Overlay the sim gripper (ROBOTIS rh_p12_rn_a STL meshes, posed by the real robot.urdf) on ROBOTIS's official
RH-P12-RN drawing (RH-P12-RN.pdf, 2020-02-21, Rev 1 with fingertip pads), front view, in millimetres.

The drawing is a true-scale CAD export: its front view's bounding box is 151 x 116.3 mm (the dimensioned width and height)
to 0.03 %, so drawing points convert to mm with one scale; the origin is put at the bottom centre of the mounting flange,
x = across the fingers, z = up the gripper. The sim meshes are posed fully open (all finger joints 0, as in the drawing)
in the gripper base frame, whose z = 0 is the flange bottom and y the closing axis, and projected onto that plane.
Run (host): data_local/.tools_venv/bin/python data_collection/real_gripper/analysis/overlay_drawing.py
Output: data_collection/real_gripper/analysis/drawing_overlay.png (+ _tip.png zoom), printed measurements
"""
import json
import os
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
from urdf_fk import URDF, link_pose, load  # noqa: E402

DOCS = os.path.join(HERE, "..", "..", "..", "data_local", "real_gripper_ref", "robotis_docs")
STL = "/home/local/ASURITE/opatil3/src/ai_worker/ffw_description/meshes/common/rh_p12_rn_a"   # = the USD's meshes
FRONT_BOX = (90, 320, 220, 400)   # page pt around the drawing's front view


def stl(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return a["v"].reshape(-1, 3, 3).astype(float) * 0.001   # mm -> m, (tris, 3, 3)


def drawing_mm():
    segs = [np.array(c) for c in json.load(open(os.path.join(DOCS, "drawing_segs.json")))["segs"]]
    x0, x1, y0, y1 = FRONT_BOX
    keep = [c for c in segs if ((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1)).all()]
    P = np.concatenate(keep)
    xc, yb = (P[:, 0].min() + P[:, 0].max()) / 2, P[:, 1].max()
    s = 0.5 * (151 / (P[:, 0].max() - P[:, 0].min()) + 116.3 / (P[:, 1].max() - P[:, 1].min()))
    return [np.stack([(c[:, 0] - xc) * s, (yb - c[:, 1]) * s], 1) for c in keep], s


def sim_tris(q=0.0, pads=None):
    """{link: (tris, 3, 2) projected (y, z) in mm} for the left gripper at finger joint q, gripper base frame."""
    joints = load(URDF)
    qd = {"gripper_l_joint1": q}
    out = {}
    for link, mesh in (("gripper_l_rh_p12_rn_base", "base"), ("gripper_l_rh_p12_rn_r1", "r1"), ("gripper_l_rh_p12_rn_r2", "r2"),
                       ("gripper_l_rh_p12_rn_l1", "l1"), ("gripper_l_rh_p12_rn_l2", "l2")):
        T = link_pose(joints, link, qd, root="gripper_l_rh_p12_rn_base")
        v = stl(os.path.join(STL, f"{mesh}.stl"))
        w = v @ T[:3, :3].T + T[:3, 3]
        out[mesh] = w[..., 1:] * 1000
        if pads and mesh in ("r2", "l2"):
            out[mesh + "_pad"] = pads(mesh, T)
    return out


def render(draw_polys, sim, xlim, zlim, px_per_mm, path, title):
    W, H = int((xlim[1] - xlim[0]) * px_per_mm), int((zlim[1] - zlim[0]) * px_per_mm)
    im = Image.new("RGB", (W, H + 30), "white")
    d = ImageDraw.Draw(im, "RGBA")
    f = lambda p: [((x - xlim[0]) * px_per_mm, 30 + (zlim[1] - z) * px_per_mm) for x, z in p]
    for g in np.arange(np.ceil(xlim[0] / 5) * 5, xlim[1], 5):
        d.line(f([(g, zlim[0]), (g, zlim[1])]), fill=(225, 225, 225) if g % 10 else (200, 200, 200), width=1)
    for g in np.arange(np.ceil(zlim[0] / 5) * 5, zlim[1], 5):
        d.line(f([(xlim[0], g), (xlim[1], g)]), fill=(225, 225, 225) if g % 10 else (200, 200, 200), width=1)
    colors = {"base": (90, 90, 255, 70), "r1": (255, 60, 60, 70), "l1": (255, 60, 60, 70), "r2": (0, 170, 0, 70),
              "l2": (0, 170, 0, 70), "r2_pad": (255, 150, 0, 140), "l2_pad": (255, 150, 0, 140)}
    for name, tris in sim.items():
        for t in tris:
            d.polygon(f(t), fill=colors[name])
    for c in draw_polys:
        d.line(f(c), fill=(0, 0, 0), width=max(1, int(px_per_mm / 6)))
    d.text((5, 5), title, fill=(0, 0, 0))
    im.save(path)


if __name__ == "__main__":
    polys, s = drawing_mm()
    print(f"drawing scale {s:.5f} mm/pt")
    sim = sim_tris(0.0)
    allp = np.concatenate([t.reshape(-1, 2) for t in sim.values()])
    print(f"sim at q=0: width {allp[:, 0].max() - allp[:, 0].min():.2f} mm (drawing 151), height {allp[:, 1].max():.2f} mm "
          f"(drawing 116.3), bottom z {allp[:, 1].min():.2f}")
    render(polys, sim, (-80, 80), (-5, 122), 6, os.path.join(HERE, "drawing_overlay.png"),
           "black: ROBOTIS drawing (Rev 1)   colour: sim STL meshes (base blue, link1 red, finger green), q = 0, mm grid 5/10")
    render(polys, sim, (40, 80), (60, 122), 24, os.path.join(HERE, "drawing_overlay_tip.png"), "right fingertip zoom, 1 mm = 24 px")
