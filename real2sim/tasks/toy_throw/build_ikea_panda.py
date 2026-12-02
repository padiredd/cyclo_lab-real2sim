"""The real toy: IKEA DJUNGELSKOG soft toy, mini/panda, 706.061.09 (ikea.com product page, read 2026-11-19):
"Length 4 1/4"" = 108 mm (the sitting height, to the ear tops), package weight 1 oz (28 g, so the toy is ~27 g),
fabric 100 % polyester, filling 100 % polyester hollow fibre (no pellets: the mass is spread evenly).

Builds the panda plush of assets/softtoy at that size and mass, rigid + deformable, into data_local/toy_throw_assets/ikea/
(its own textures/ too). The shared data_local/softtoy_assets and the other toy_throw assets stay untouched (a texture
rewritten under a running sim crashes it).
Run: real2sim/run.sh --gpu 4 --name build_ikea_panda real2sim/tasks/toy_throw/build_ikea_panda.py [folder [contact N/m]]
(e.g. ikea_k3000 3000: a stiffer plush contact, so the 6 N m squeeze does not sink the pads ~2 cm into the 45 mm head)
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import os

HEIGHT_MM = 108.0       # IKEA "Length 4 1/4 in"
MASS_KG = 0.027         # IKEA package weight 1 oz (28.3 g) minus the tag
OUT = "data_local/toy_throw_assets/" + (sys.argv[1] if len(sys.argv) > 1 else "ikea")
CONTACT_K = float(sys.argv[2]) if len(sys.argv) > 2 else None   # N/m per contact point (default: the asset's 1000)

from real2sim.assets.softtoy import softtoy_geometry as G              # noqa: E402
from real2sim.assets.softtoy import build_softtoy_usd as BS            # noqa: E402  (launches the Isaac Sim app)

G.SCALE = HEIGHT_MM / G.HEIGHT_MM
BS.OUT = OUT
BS.MASS = MASS_KG
if CONTACT_K:
    BS.COMPLIANCE = (CONTACT_K, CONTACT_K / 100.0)        # stiffness N/m, damping N s/m per contact point
BS.COM = tuple(round(c * G.SCALE, 4) for c in (-0.004, 0.0, 0.048))    # hollow fibre: the middle of the body, not low
os.makedirs(OUT, exist_ok=True)
m, hulls = BS.build(f"{OUT}/panda_plush.usda")
p = m["pts"]
print(f"[BUILD] rigid {OUT}/panda_plush.usda: scale {G.SCALE:.4f}, height {1000 * p[:, 2].max():.1f} mm, "
      f"x {1000 * p[:, 0].min():.1f}..{1000 * p[:, 0].max():.1f} y {1000 * p[:, 1].min():.1f}..{1000 * p[:, 1].max():.1f} mm, "
      f"mass {BS.MASS} kg, COM {BS.COM}, contact {BS.COMPLIANCE}", flush=True)
m, vol, density = BS.build_deformable(f"{OUT}/panda_plush_deformable.usda")
print(f"[BUILD] deformable {OUT}/panda_plush_deformable.usda: volume {vol * 1e6:.0f} cm^3, density {density:.0f} kg/m^3 "
      f"({BS.MASS} kg)", flush=True)
print("[BUILD] done", flush=True)
os._exit(0)
