"""Textures for the can and tray assets, drawn to match the user's photos (data_local/can_tray_photos/).

  can_label.png    the printed can body, unwrapped: u = around the can (0..1 = 360 deg, 181 mm), v = up the printed
                   profile from the bottom chime to the neck (~98 mm). Pepsi-blue background, the red/white/blue
                   globe, the lowercase "pepsi" wordmark, the "100 CALORIES PER CAN" box, "7.5 FL OZ (222 mL)", the
                   white nutrition panel and the ingredient lines, laid out as in can_pepsi_mini.jpg.
  weave.png        RGBA tile of the tray's open plain weave: bamboo strips at +-45 deg, 7.8 mm apart, 3.4 mm wide
                   (68 % cover, measured with analysis/measure_weave.py), alternating over/under; holes are alpha 0.
                   One tile = 4 x 4 weave periods = 4.36 cm.
  bamboo_rim.png   the bent-bamboo rim band: grain along the band (u), two stacked strips (v).

Colours are the median photo colours (sRGB): can blue (10, 60, 155), red (170, 40, 30); bamboo strips (219, 200, 161),
rim (197, 175, 141) (bamboo used a touch warmer, (196, 166, 116) / (182, 150, 104): the sim lights wash it out). Every texture carries a little noise: flat images do not render in Isaac Sim's RTX (see the
surroundings README). Pure numpy + PIL (no Isaac Sim needed).
Run: /isaac-sim/python.sh data_collection/can_tray/assets/textures.py [out_dir]   (default data_local/can_tray_assets/textures)
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/isaac-sim/exts/omni.isaac.core_archive/pip_prebundle/matplotlib/mpl-data/fonts/ttf"]
BLUE, BLUE_DARK, RED, WHITE = (10, 60, 155), (6, 40, 112), (170, 40, 30), (236, 238, 240)
BAMBOO, RIM = np.array([196, 166, 116], float), np.array([182, 150, 104], float)   # warmer than the photo medians: the sim lights wash them out

# can label geometry (mm on the unwrapped label; the printed profile is ~98 mm tall, the circumference 181 mm)
LABEL_W_MM, LABEL_H_MM = 2 * math.pi * 28.8, 98.0
WEAVE_PERIOD_X_M = 0.0109          # m, weave repeat along the tray edges (= strip spacing * sqrt 2)
WEAVE_TILE_PERIODS = 4             # weave periods per texture tile


def font(name, size):
    for d in FONT_DIRS:
        if os.path.exists(os.path.join(d, name)):
            return ImageFont.truetype(os.path.join(d, name), size)
    return ImageFont.load_default()


def add_noise(img, sigma, seed):
    """Gaussian noise on the RGB channels (keeps alpha)."""
    a = np.asarray(img).astype(float)
    a[..., :3] += np.random.default_rng(seed).normal(0, sigma, a[..., :3].shape)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


# ---------------------------------------------------------------------------------------------------- can label
def can_label(path, w=2048, h=1024):
    s = w / LABEL_W_MM                                     # px per mm (u); v is stretched to h / LABEL_H_MM
    sv = h / LABEL_H_MM
    P = lambda x, y: (x * s, h - y * sv)                   # label mm (x right, y up) -> image px
    # background: Pepsi blue, a little darker toward the bottom chime and the neck (printing over the curved metal)
    yy = np.linspace(1, 0, h)[:, None]                     # 1 = top row
    shade = 1 - 0.25 * np.exp(-((yy - 0.0) / 0.10) ** 2) - 0.20 * np.exp(-((yy - 1.0) / 0.08) ** 2)
    bg = np.array(BLUE, float)[None, None] * shade[..., None] * np.ones((1, w, 1))
    img = Image.fromarray(bg.astype(np.uint8))
    d = ImageDraw.Draw(img)

    def globe(cx, cy, r):
        """The red/white/blue globe: white rim, red top, blue bottom, a white 'smile' band, thick on the right."""
        box = [P(cx - r, cy + r), P(cx + r, cy - r)]
        d.ellipse([box[0], box[1]], fill=WHITE)
        ri = r * 0.90
        n = 400
        for i in range(n):                                  # fill column by column (the wave splits each column)
            x = -ri + 2 * ri * (i + 0.5) / n
            half = math.sqrt(max(ri * ri - x * x, 0))
            t = (x + ri) / (2 * ri)                         # 0 left .. 1 right
            wave_lo = ri * (-0.05 - 0.35 * t + 0.25 * math.sin(math.pi * t))      # bottom edge of the white band
            wave_hi = wave_lo + ri * (0.04 + 0.30 * t ** 1.6)                    # band thickens to the right
            x0, x1 = P(cx + x - ri / n, 0)[0], P(cx + x + ri / n, 0)[0]
            for lo, hi, col in ((-half, min(wave_lo, half), BLUE), (max(wave_hi, -half), half, RED)):
                if hi > lo:
                    d.rectangle([x0, P(0, cy + hi)[1], x1 + 1, P(0, cy + lo)[1]], fill=col)
            if min(wave_hi, half) > max(wave_lo, -half):
                d.rectangle([x0, P(0, cy + min(wave_hi, half))[1], x1 + 1, P(0, cy + max(wave_lo, -half))[1]], fill=WHITE)

    def text(x, y, string, f, fill=WHITE, anchor="ms"):
        d.text(P(x, y), string, font=f, fill=fill, anchor=anchor)

    # front: globe + wordmark (left third of the photo), calories box + volume (centre right), nutrition panel (right)
    globe(40, 60, 19)
    text(40, 24, "pepsi", font("DejaVuSans.ttf", int(15 * sv)))
    bx0, by0, bx1, by1 = 78, 30, 100, 47
    d.rounded_rectangle([P(bx0, by1), P(bx1, by0)], radius=2.5 * s, outline=WHITE, width=max(2, int(0.8 * s)))
    text(89, 40.5, "100", font("DejaVuSans-Bold.ttf", int(6.5 * sv)))
    text(89, 35.0, "CALORIES", font("DejaVuSans-Bold.ttf", int(2.7 * sv)))
    text(89, 31.5, "PER CAN", font("DejaVuSans-Bold.ttf", int(2.4 * sv)))
    text(89, 22.0, "7.5 FL OZ", font("DejaVuSansCondensed.ttf" if os.path.exists("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf") else "DejaVuSans.ttf", int(4.6 * sv)))
    text(89, 16.0, "(222 mL)", font("DejaVuSans.ttf", int(4.4 * sv)))
    # nutrition facts panel: white box, blue rules and text lines
    nx0, ny0, nx1, ny1 = 106, 40, 132, 84
    d.rectangle([P(nx0, ny1), P(nx1, ny0)], fill=WHITE)
    text(nx0 + 1.2, ny1 - 5, "Nutrition Facts", font("DejaVuSans-Bold.ttf", int(2.8 * sv)), fill=BLUE_DARK, anchor="ls")
    rng = np.random.default_rng(3)
    yline = ny1 - 8.5
    for k in range(14):
        heavy = k in (2, 4, 11)
        d.rectangle([P(nx0 + 1, yline + (0.6 if heavy else 0.25)), P(nx1 - 1, yline)], fill=BLUE_DARK)
        wtxt = rng.uniform(8, 20)
        d.rectangle([P(nx0 + 1.2, yline - 0.9), P(nx0 + 1.2 + wtxt, yline - 2.0)], fill=BLUE_DARK)
        yline -= 2.9
    # ingredient / bottler lines under the panel (white small print)
    for k in range(7):
        y = 37 - 2.6 * k
        d.rectangle([P(104, y), P(104 + rng.uniform(18, 28), y - 1.1)], fill=(205, 210, 225))
    # back of the can: a second globe + wordmark (cans carry the brand on both sides)
    globe(160, 60, 19)
    text(160, 24, "pepsi", font("DejaVuSans.ttf", int(15 * sv)))
    img = img.filter(ImageFilter.GaussianBlur(0.6))        # print softness
    img = add_noise(img, 2.0, 1)
    img.save(path)


# ---------------------------------------------------------------------------------------------------- tray weave
def weave(path, px=512, strip_frac=0.40, seed=0):
    """RGBA plain weave: two strip families at +-45 deg, alternating over/under; alpha 0 in the holes."""
    rng = np.random.default_rng(seed)
    period_x = px / WEAVE_TILE_PERIODS                     # px, repeat along the tile edges
    dsp = period_x / math.sqrt(2)                          # px, spacing between parallel strips
    y, x = np.mgrid[0:px, 0:px].astype(float) + 0.5
    a, b = (x + y) / math.sqrt(2), (x - y) / math.sqrt(2)  # along the -45 / +45 strip normals
    ia, ib = np.floor(a / dsp), np.floor(b / dsp)
    fa, fb = a / dsp - ia, b / dsp - ib                    # position across the strip spacing (0..1)
    half = strip_frac / 2

    def cover(f):                                          # 1 inside a strip (centred on f = 0.5), anti-aliased
        dist = np.abs(f - 0.5) * dsp - half * dsp
        return np.clip(0.5 - dist, 0, 1)

    ca, cb = cover(fa), cover(fb)                          # family A: strips along +45 (indexed by ia); B along -45
    n_strips = WEAVE_TILE_PERIODS                          # strips per family per tile (keeps the tile periodic)
    tone_a = 1 + 0.06 * rng.standard_normal(n_strips)[(ia % n_strips).astype(int)]
    tone_b = 1 + 0.06 * rng.standard_normal(n_strips)[(ib % n_strips).astype(int)]
    # fibre streaks along each strip: fine noise across the strip, constant along it
    fib = rng.standard_normal(4096)
    streak_a = 1 + 0.05 * fib[((fa * 256).astype(int) + 911 * (ia % n_strips).astype(int)) % 4096]
    streak_b = 1 + 0.05 * fib[((fb * 256).astype(int) + 577 * (ib % n_strips).astype(int)) % 4096]
    # rounded strip cross-section: edges darker
    prof_a = 0.80 + 0.20 * np.sin(np.pi * np.clip((fa - 0.5 + half) / strip_frac, 0, 1))
    prof_b = 0.80 + 0.20 * np.sin(np.pi * np.clip((fb - 0.5 + half) / strip_frac, 0, 1))
    a_on_top = ((ia + ib) % 2 == 0)
    col_a = tone_a * streak_a * prof_a
    col_b = tone_b * streak_b * prof_b
    # where a strip dips under the other one it is darker (occlusion), the strip on top a touch brighter
    both = (ca > 0) & (cb > 0)
    under_dark = 0.72
    col = np.where(both, np.where(a_on_top, col_a * 1.04, col_b * 1.04), np.where(ca >= cb, col_a, col_b))
    # occlusion just beside a crossing on the strip that goes under
    near_b_edge = np.clip(1 - (np.abs(fb - 0.5) * dsp - half * dsp) / 3.0, 0, 1)   # within 3 px of a B strip
    near_a_edge = np.clip(1 - (np.abs(fa - 0.5) * dsp - half * dsp) / 3.0, 0, 1)
    col = np.where(~both & (ca > 0) & ~a_on_top, col * (1 - (1 - under_dark) * near_b_edge), col)
    col = np.where(~both & (cb > 0) & a_on_top, col * (1 - (1 - under_dark) * near_a_edge), col)
    rgb = BAMBOO[None, None] * col[..., None]
    alpha = np.maximum(ca, cb)
    rgba = np.concatenate([rgb.clip(0, 255), (255 * alpha)[..., None]], -1).astype(np.uint8)
    img = add_noise(Image.fromarray(rgba), 2.5, seed + 1)
    img.save(path)


# ---------------------------------------------------------------------------------------------------- tray rim
def bamboo_rim(path, w=2048, h=128, seed=2):
    """Bent-bamboo band: grain along u, two stacked strips (a thin dark line between them), a few darker nodes."""
    rng = np.random.default_rng(seed)
    v = (np.arange(h) + 0.5) / h
    grain = 1 + 0.035 * np.repeat(rng.standard_normal((h, 1)), w, 1)
    grain *= 1 + 0.025 * np.convolve(rng.standard_normal(w + 64), np.ones(64) / 8, "valid")[:w][None]
    seam = 1 - 0.30 * np.exp(-((v - 0.5) / 0.02) ** 2)[:, None]          # line between the two strips
    edges = 0.86 + 0.14 * np.sin(np.pi * ((v * 2) % 1.0))[:, None]       # each strip rounded
    nodes = np.ones((h, w))
    for u0 in rng.uniform(0, w, 5):
        nodes *= 1 - 0.18 * np.exp(-((np.arange(w) - u0) / 6) ** 2)[None]
    rgb = RIM[None, None] * (grain * seam * edges * nodes)[..., None]
    img = add_noise(Image.fromarray(rgb.clip(0, 255).astype(np.uint8)), 2.0, seed + 1)
    img.save(path)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data_local/can_tray_assets/textures"
    os.makedirs(out, exist_ok=True)
    can_label(f"{out}/can_label.png")
    weave(f"{out}/weave.png")
    bamboo_rim(f"{out}/bamboo_rim.png")
    print("wrote", out)
