import sys
from pxr import Usd, UsdGeom
for f in sys.argv[1:]:
    st = Usd.Stage.Open(f)
    dp = st.GetDefaultPrim()
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(dp)
    print(f, "default prim", dp.GetPath(), "bbox", bb.ComputeAlignedRange())
    for p in st.Traverse():
        if p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p); print("   ", p.GetPath(), "points", len(m.GetPointsAttr().Get() or []), "purpose", UsdGeom.Imageable(p).GetPurposeAttr().Get(), "visible", UsdGeom.Imageable(p).ComputeVisibility())
            break
    s = UsdGeom.Stage = None
    stage = Usd.Stage.CreateInMemory()
    x = stage.DefinePrim("/W/obj", "Xform"); x.GetReferences().AddReference(f)
    print("    referenced: children", [c.GetName() for c in x.GetChildren()][:6])
