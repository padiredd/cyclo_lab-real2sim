"""Textures of the panda plush (numpy + PIL only):

  fur_white.png, fur_black.png   tileable plush noise (clumps ~0.6 mm, fibres ~0.12 mm), FUR_TILE_M per tile, box-mapped
  face.png                       the front of the head (softtoy_geometry.FACE_UV: y, z in [c - half, c + half] mm) on the
                                 same white plush: black eye patches with the embroidered eyes (white ring, black pupil)
                                 and the black embroidered nose; drawn from photo img1 (close-up of the face)
Run alone (writes to data_local/softtoy_assets/textures): python real2sim/assets/softtoy/softtoy_textures.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from real2sim.assets.softtoy import softtoy_geometry as G

FUR_TILE_M = 0.02                         # m of surface per fur tile (softtoy_geometry.box_uv)
FUR_PX = 512
FACE_PX = 1024
WHITE = (236, 233, 226)                   # sRGB, the plush's off-white (photo, head in the light)
BLACK = (30, 30, 33)                      # sRGB, the black plush
THREAD_WHITE = (247, 246, 241)            # the embroidered eye rings: brighter and smoother than the fur
THREAD_BLACK = (14, 14, 16)

# face features, (y, z) in mm on the front projection (toy's left = +y), read off the face close-up in img1
EYE = dict(y=14.5, z=99.0, a=4.0, b=8.0, tilt=16.0,        # black patch: half width, half height, top leans inward (deg)
           ring=(2.2, 3.0), ring_up=1.6, ring_in=0.8,      # white ring half axes; its centre up / inward of the patch's
           pupil=(1.25, 2.2), pupil_in=0.55, pupil_down=0.3)
NOSE = dict(z=88.5, lobe_y=3.6, lobe=(3.9, 3.2), top=(6.6, 2.1), top_dz=2.4)   # two lobes + a flat top: 15 x 8 mm


def fur_noise(n, px_per_mm, seed):
    """Tileable noise, zero mean, unit std: plush clumps + fibres (gaussian-filtered white noise via FFT)."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n)
    f2 = f[:, None] ** 2 + f[None, :] ** 2
    out = np.zeros((n, n))
    for sigma_mm, w in ((0.6, 0.45), (0.12, 0.55)):
        s = sigma_mm * px_per_mm
        k = np.exp(-2 * math.pi ** 2 * s * s * f2)
        x = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * k))
        out += w * (x - x.mean()) / (x.std() + 1e-12)
    return out / out.std()


def tint(base, noise, amount):
    """sRGB image (H, W, 3) uint8: base colour scaled by (1 + amount * noise)."""
    img = np.asarray(base, float)[None, None, :] * (1.0 + amount * noise[..., None])
    return np.clip(img, 0, 255)


def _ellipse_poly(cy, cz, a, b, ang_deg, egg=0.0, k=96):
    """Points (y, z) of an ellipse with half axes a (across) and b (along), its long axis turned ang_deg from +z
    toward -y; egg > 0 widens the top (+b) end."""
    t = math.radians(ang_deg)
    ax_b = np.array([-math.sin(t), math.cos(t)])          # long axis (up)
    ax_a = np.array([math.cos(t), math.sin(t)])
    s = np.linspace(0, 2 * math.pi, k, endpoint=False)
    along, across = np.sin(s), np.cos(s)
    width = a * (1.0 + egg * along)
    return [(cy + across[i] * width[i] * ax_a[0] + along[i] * b * ax_b[0],
             cz + across[i] * width[i] * ax_a[1] + along[i] * b * ax_b[1]) for i in range(k)]


def face_masks(n):
    """Antialiased masks (n, n) in 0..1: black (patches + nose + pupils) and white thread (eye rings)."""
    ss = 3                                                   # supersampling
    N = n * ss
    lo_y, lo_z, span = G.FACE_UV["cy"] - G.FACE_UV["half"], G.FACE_UV["cz"] - G.FACE_UV["half"], 2 * G.FACE_UV["half"]

    def px(pts):
        return [((y - lo_y) / span * N, (1.0 - (z - lo_z) / span) * N) for y, z in pts]

    black, ring = Image.new("L", (N, N), 0), Image.new("L", (N, N), 0)
    db, dr = ImageDraw.Draw(black), ImageDraw.Draw(ring)
    e = EYE
    for side in (1, -1):                                     # +1: the toy's left eye (image right)
        ang = side * e["tilt"]                               # top leans toward the centre line
        t = math.radians(ang)
        up, inward = np.array([-math.sin(t), math.cos(t)]), np.array([-side * math.cos(t), -side * math.sin(t)])
        c = np.array([side * e["y"], e["z"]])
        db.polygon(px(_ellipse_poly(*c, e["a"], e["b"], ang, egg=0.22)), fill=255)
        rc = c + e["ring_up"] * up + e["ring_in"] * inward
        dr.polygon(px(_ellipse_poly(*rc, *e["ring"], ang)), fill=255)
        pc = rc + e["pupil_in"] * inward - e["pupil_down"] * up
        pupil = Image.new("L", (N, N), 0)
        ImageDraw.Draw(pupil).polygon(px(_ellipse_poly(*pc, *e["pupil"], ang)), fill=255)
        ring = Image.fromarray(np.minimum(np.asarray(ring), 255 - np.asarray(pupil)))   # pupil cuts the ring
        dr = ImageDraw.Draw(ring)
    nz = NOSE
    for side in (1, -1):
        db.polygon(px(_ellipse_poly(side * nz["lobe_y"], nz["z"], *nz["lobe"], 0.0)), fill=255)
    db.polygon(px(_ellipse_poly(0.0, nz["z"] + nz["top_dz"], *nz["top"], 0.0)), fill=255)
    # soften the stitched edges a little, then back to n x n
    out = []
    for m in (black, ring):
        m = m.filter(ImageFilter.GaussianBlur(ss * 0.8)).resize((n, n), Image.LANCZOS)
        out.append(np.asarray(m, float) / 255.0)
    return out


def write_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fur_ppm = FUR_PX / (FUR_TILE_M * 1000)
    Image.fromarray(tint(WHITE, fur_noise(FUR_PX, fur_ppm, 1), 0.035).astype(np.uint8)).save(f"{out_dir}/fur_white.png")
    Image.fromarray(tint(BLACK, fur_noise(FUR_PX, fur_ppm, 2), 0.15).astype(np.uint8)).save(f"{out_dir}/fur_black.png")
    face_ppm = FACE_PX / (2 * G.FACE_UV["half"])
    white = tint(WHITE, fur_noise(FACE_PX, face_ppm, 3), 0.035)
    black = tint(THREAD_BLACK, fur_noise(FACE_PX, face_ppm, 4), 0.25)
    thread = tint(THREAD_WHITE, fur_noise(FACE_PX, face_ppm, 5), 0.02)
    mb, mr = face_masks(FACE_PX)
    img = white * (1 - mb[..., None]) + black * mb[..., None]
    img = img * (1 - mr[..., None]) + thread * mr[..., None]
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(f"{out_dir}/face.png")
    return ["fur_white.png", "fur_black.png", "face.png"]


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "data_local", "softtoy_assets", "textures")
    print(write_all(os.path.realpath(out)))
