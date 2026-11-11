"""Mesh textures for the white steel drawer unit (RGBA tiles, holes = alpha 0, pure numpy + PIL).

  mesh_diamond.png  expanded-metal diamond mesh of the TOP panel: diamond openings on a lattice, long diagonal along u,
                    ~45 % open; one tile = DIAMOND_TILE_M (4 x 4 diamonds of 10 x 5 mm pitch).
  mesh_perf.png     the finer perforated sheet of the DRAWER baskets: staggered round holes, 2.4 mm holes on a 3.4 mm
                    pitch (~45 % open); one tile = PERF_TILE_M.
Both are white powder coat (sRGB ~(232, 232, 228)) with a little noise and a darker rim around every hole so the
strands read as rounded wire. Flat images do not render in Isaac Sim's RTX, hence the noise.
Run: python3 real2sim/assets/drawer_unit/drawer_textures.py [out_dir]   (default data_local/drawer_unit_assets/textures)
"""
import math
import os
import sys

import numpy as np
from PIL import Image

WHITE = np.array([232, 232, 228], float)
DIAMOND_TILE_M = 0.040      # m; 4 diamonds of 10 mm along u, 8 diamonds of 5 mm along v
PERF_TILE_M = 0.0272        # m; 8 hole pitches of 3.4 mm along u (the rows are staggered, so 2 rows per period)


def _finish(cover, rim, path, seed):
    """cover: 1 on metal, 0 in a hole (anti-aliased); rim: 0..1 how close to a hole edge (shading)."""
    rng = np.random.default_rng(seed)
    shade = 1.0 - 0.28 * rim                                   # wire edges darker: rounded strand look
    rgb = WHITE[None, None] * shade[..., None]
    rgb += rng.normal(0, 3.0, rgb.shape)
    rgba = np.concatenate([rgb.clip(0, 255), (255 * cover)[..., None]], -1).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(path)


def diamond(path, px=512, nu=4, open_frac=0.45, seed=0):
    """Diamond (rhombus) openings: nu diamonds along u, 2 nu along v (10 x 5 mm pitch in DIAMOND_TILE_M)."""
    y, x = np.mgrid[0:px, 0:px].astype(float) + 0.5
    pu, pv = px / nu, px / (2 * nu)                            # pitch in px
    # staggered lattice: rows offset by half a pitch, diamond = |du|/a + |dv|/b <= 1
    u, v = x / pu, y / pv
    row = np.floor(v)
    u_off = u - 0.5 * (row % 2)
    du, dv = (u_off - np.floor(u_off) - 0.5), (v - row - 0.5)  # -0.5..0.5 inside each lattice cell
    # rhombus half-diagonals in cell units (the cell is already 2:1 in mm): open area = 2 a b = open_frac
    a = b = math.sqrt(open_frac / 2.0)
    d = np.abs(du) / a + np.abs(dv) / b                        # 1 on the hole edge
    edge_px = 1.5
    # distance to the rhombus edge in px (approximate): (d - 1) * typical half size
    dist = (d - 1.0) * min(a * pu, b * pv)
    cover = np.clip(0.5 + dist / edge_px, 0, 1)                # 0 inside, 1 outside, anti-aliased
    rim = np.clip(1.0 - dist / (0.22 * min(pu, pv)), 0, 1) * (cover > 0)
    _finish(cover, rim, path, seed)


def perforated(path, px=512, nu=8, hole_frac=0.70, seed=1):
    """Staggered round holes: nu holes along u, hole diameter = hole_frac * pitch (0.70 -> ~44 % open)."""
    y, x = np.mgrid[0:px, 0:px].astype(float) + 0.5
    pitch = px / nu
    row_h = pitch * math.sqrt(3) / 2                           # hexagonal stagger
    nrow = int(round(px / row_h)); row_h = px / nrow            # keep the tile periodic
    row = np.floor(y / row_h)
    cx = (np.floor((x - 0.5 * pitch * (row % 2)) / pitch) + 0.5) * pitch + 0.5 * pitch * (row % 2)
    cy = (row + 0.5) * row_h
    r = np.hypot(x - cx, y - cy)
    hole_r = 0.5 * hole_frac * pitch
    dist = r - hole_r                                          # px outside the hole edge
    cover = np.clip(0.5 + dist / 1.5, 0, 1)
    rim = np.clip(1.0 - dist / (0.25 * pitch), 0, 1) * (cover > 0)
    _finish(cover, rim, path, seed)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data_local/drawer_unit_assets/textures"
    os.makedirs(out, exist_ok=True)
    diamond(f"{out}/mesh_diamond.png")
    perforated(f"{out}/mesh_perf.png")
    for n in ("mesh_diamond", "mesh_perf"):
        a = np.asarray(Image.open(f"{out}/{n}.png"))[..., 3] / 255.0
        print(f"[TEX] {n}.png open fraction {1 - a.mean():.2f}")
    print(f"[TEX] wrote {out}/mesh_diamond.png, {out}/mesh_perf.png")
