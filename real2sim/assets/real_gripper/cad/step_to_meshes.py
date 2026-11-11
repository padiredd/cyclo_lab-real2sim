"""Tessellate ROBOTIS's official RH-P12-RN STEP assembly (data_local/real_gripper_ref/robotis_cad/RH-P12-RN.stp, Creo,
2021-09-01) into one STL per solid, unnamed (OpenCascade BRepMesh via cadquery-ocp), in the STEP's own frame and millimetres, and
render silhouettes along the three STEP axes.
Run (host): data_local/.tools_venv/bin/python real2sim/assets/real_gripper/cad/step_to_meshes.py
Output: real2sim/assets/real_gripper/cad/step_meshes/<i>_<part>.stl, parts.json (name, bbox, triangles), views.png
"""
import json
import os
import struct

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.realpath(__file__))
STEP = os.path.join(HERE, "..", "..", "..", "..", "data_local", "real_gripper_ref", "robotis_cad", "RH-P12-RN.stp")
OUT = os.path.join(HERE, "step_meshes")
LIN_DEFL, ANG_DEFL = 0.05, 0.3   # mm, rad


def write_stl(path, tris):
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            n = n / (np.linalg.norm(n) or 1)
            f.write(struct.pack("<12fH", *n, *t.ravel(), 0))


def triangles(shape):
    tris = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            pts = np.array([[p.X(), p.Y(), p.Z()] for p in (tri.Node(i).Transformed(trsf) for i in range(1, tri.NbNodes() + 1))])
            idx = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
            if face.Orientation() == TopAbs_REVERSED:
                idx = idx[:, ::-1]
            tris.append(pts[idx])
        exp.Next()
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


def main():
    os.makedirs(OUT, exist_ok=True)
    reader = STEPControl_Reader()
    assert reader.ReadFile(STEP) == IFSelect_RetDone, "STEP read failed"
    reader.TransferRoots()
    leaves = [("", reader.OneShape())]   # this OCP build has no XCAF label sequences: parts are named from their shapes
    parts, meshes = [], []
    k = 0
    for name, shape in leaves:
        BRepMesh_IncrementalMesh(shape, LIN_DEFL, False, ANG_DEFL, True)
        exp = TopExp_Explorer(shape, TopAbs_SOLID)
        solids = []
        while exp.More():
            solids.append(exp.Current())
            exp.Next()
        for j, solid in enumerate(solids or [shape]):
            tris = triangles(solid)
            if not len(tris):
                continue
            k += 1
            fname = f"{k:02d}_{name or 'part'}{'_' + str(j) if len(solids) > 1 else ''}.stl"
            write_stl(os.path.join(OUT, fname), tris)
            v = tris.reshape(-1, 3)
            parts.append(dict(name=name, file=fname, triangles=len(tris),
                              bbox_min=v.min(0).round(2).tolist(), bbox_max=v.max(0).round(2).tolist()))
            meshes.append((name, tris))
            print(f"{k:2d} {name:22s} {len(tris):6d} tris  bbox {v.min(0).round(1)} .. {v.max(0).round(1)}", flush=True)
    json.dump(parts, open(os.path.join(OUT, "parts.json"), "w"), indent=1)

    allv = np.concatenate([m.reshape(-1, 3) for _, m in meshes])
    lo, hi = allv.min(0), allv.max(0)
    s = 4.0   # px per mm
    names = sorted({n for n, _ in meshes})
    panels = []
    for drop, title in ((2, "along Z"), (1, "along Y"), (0, "along X")):
        ax = [i for i in range(3) if i != drop]
        W, H = int((hi[ax[0]] - lo[ax[0]]) * s) + 20, int((hi[ax[1]] - lo[ax[1]]) * s) + 40
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im, "RGBA")
        for name, m in meshes:
            i = names.index(name)
            col = (int(40 + 47 * i) % 220, int(90 + 83 * i) % 220, int(160 + 29 * i) % 220, 90)
            for t in m:
                d.polygon([(10 + (p[ax[0]] - lo[ax[0]]) * s, 30 + (hi[ax[1]] - p[ax[1]]) * s) for p in t], fill=col)
        d.text((5, 5), f"view {title} (STEP frame, 4 px/mm)", fill="black")
        panels.append(im)
    sheet = Image.new("RGB", (sum(p.width for p in panels) + 20 * len(panels), max(p.height for p in panels)), "white")
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0))
        x += p.width + 20
    sheet.save(os.path.join(OUT, "views.png"))
    print("saved", os.path.join(OUT, "views.png"))


if __name__ == "__main__":
    main()
