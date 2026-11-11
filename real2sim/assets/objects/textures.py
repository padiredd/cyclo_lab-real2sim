"""Textures for the can, bottle and tray assets, drawn to match the user's photos (data_local/can_tray_photos/).

  can_label.png    the printed can body, unwrapped: u = around the can (0..1 = 360 deg, 181 mm), v = up the printed
                   profile from the bottom chime to the neck (~98 mm). Pepsi-blue background, the red/white/blue
                   globe, the lowercase "pepsi" wordmark, the "100 CALORIES PER CAN" box, "7.5 FL OZ (222 mL)", the
                   white nutrition panel and the ingredient lines, laid out as in can_pepsi_mini.jpg.
  bottle_label.png the BODYARMOR bottle's shrink sleeve, unwrapped: u = around the bottle (0..1 = 360 deg, 264 mm at
                   the body), v = up the sleeve by arc length (geometry.bottle_label_v(z), ~189 mm). Red body with the
                   white vertical stripe ("BODYARMOR" reading upward), the claims to its right, fruit art to its left,
                   a nutrition panel and small print at the back; white "ice" shoulder band with "ZERO SUGAR" and
                   "FRUIT PUNCH". Fonts: Lato (OFL) copied to data_local/can_tray_assets/fonts/ (the container has no
                   system fonts).
  weave.png        RGBA tile of the tray's open plain weave: bamboo strips at +-45 deg, 7.8 mm apart, 3.4 mm wide
                   (68 % cover, measured with analysis/measure_weave.py), alternating over/under; holes are alpha 0.
                   One tile = 4 x 4 weave periods = 4.36 cm.
  bamboo_rim.png   the bent-bamboo rim band: grain along the band (u), two stacked strips (v).

Colours are the median photo colours (sRGB): can blue (10, 60, 155), red (170, 40, 30); bamboo strips (219, 200, 161),
rim (197, 175, 141) (bamboo used a touch warmer, (196, 166, 116) / (182, 150, 104): the sim lights wash it out). Every texture carries a little noise: flat images do not render in Isaac Sim's RTX (see the
surroundings README). Pure numpy + PIL (no Isaac Sim needed).
Run: /isaac-sim/python.sh real2sim/assets/objects/textures.py [out_dir]   (default data_local/can_tray_assets/textures)
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.realpath(__file__))
FONT_DIRS = [os.path.join(HERE, "..", "..", "..", "data_local", "can_tray_assets", "fonts"), "/usr/share/fonts/truetype/dejavu", "/isaac-sim/exts/omni.isaac.core_archive/pip_prebundle/matplotlib/mpl-data/fonts/ttf"]
BLUE, BLUE_DARK, RED, WHITE = (10, 60, 155), (6, 40, 112), (170, 40, 30), (236, 238, 240)
B_RED, B_WHITE, B_BLACK = (230, 45, 28), (242, 242, 236), (20, 20, 22)   # bottle sleeve (photo medians, lit side)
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


# ---------------------------------------------------------------------------------------------------- bottle sleeve
def stamp(img, xy, text, fnt, fill, anchor="mm", stretch=1.0, rotate=0, size=None):
    """Paste text at xy (px): rendered to a mask, optionally stretched horizontally (stretch), forced to size (w, h) px
    or rotated (deg, counter-clockwise), then anchored ("l/m/r" + "t/m/b") at xy."""
    l, t, r, b = fnt.getbbox(text)
    m = Image.new("L", (r - l + 4, b - t + 4), 0)
    ImageDraw.Draw(m).text((2 - l, 2 - t), text, font=fnt, fill=255)
    if size is not None:
        m = m.resize(size, Image.LANCZOS)
    elif stretch != 1.0:
        m = m.resize((int(m.width * stretch), m.height), Image.LANCZOS)
    if rotate:
        m = m.rotate(rotate, expand=True)
    W, H = m.size
    ox = {"l": 0, "m": W / 2, "r": W}[anchor[0]]; oy = {"t": 0, "m": H / 2, "b": H}[anchor[1]]
    img.paste(Image.new("RGB", m.size, fill), (int(xy[0] - ox), int(xy[1] - oy)), m)


def bottle_label(path, w=2048, h=1536, seed=5):
    """The BODYARMOR 28 oz shrink sleeve (see the module docstring). Positions are in mm: x around the bottle (0 = the
    back seam, the front faces x = 132) and z up the bottle (sleeve bottom 16, red/white boundary 132 = the shoulder)."""
    from real2sim.assets.objects import geometry as G
    circ = 2 * math.pi * G.BOTTLE["body_r"] * 1000               # mm around the body
    su, sv = w / circ, h / float(G.bottle_sleeve_arc()[1][-1])    # px per mm around / up the sleeve
    X = lambda x: x * su
    Y = lambda z: h * (1 - float(G.bottle_label_v(z)))
    fs = lambda mm: int(mm * sv / 0.72)                            # font size (px) for a cap height in mm
    black, bold, reg = (lambda n: font("Lato-Black.ttf", n)), (lambda n: font("Lato-Bold.ttf", n)), (lambda n: font("Lato-Regular.ttf", n))
    red_top, front, stripe = 132.0, 132.0, (106.0, 126.0)
    img = Image.new("RGB", (w, h), B_RED)
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed)
    # shoulder band: white with grey "crushed ice" facets
    d.rectangle([0, 0, w, Y(red_top)], fill=B_WHITE)
    for _ in range(260):
        cx, cy, rr = rng.uniform(0, w), rng.uniform(0, Y(red_top)), rng.uniform(16, 60)
        ang = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(4, 7)))
        poly = [(cx + rr * rng.uniform(0.6, 1.0) * math.cos(a), cy + 0.7 * rr * rng.uniform(0.6, 1.0) * math.sin(a)) for a in ang]
        g = int(rng.uniform(188, 226))
        d.polygon(poly, fill=(g, g, g + 4))
    # fruit art left of the stripe (drawn first: the stripe overlaps the orange slice)
    ox, oz, orad = 94.0, 58.0, 12.0                                # orange slice
    d.ellipse([X(ox - orad), Y(oz + orad), X(ox + orad), Y(oz - orad)], fill=(250, 150, 25))
    d.ellipse([X(ox - orad + 1.3), Y(oz + orad - 1.3), X(ox + orad - 1.3), Y(oz - orad + 1.3)], fill=(252, 178, 48))
    for k in range(8):
        a = k * math.pi / 4
        d.line([X(ox), Y(oz), X(ox + (orad - 1.3) * math.cos(a)), Y(oz + (orad - 1.3) * math.sin(a))], fill=(255, 232, 170), width=max(2, int(0.7 * su)))
    d.polygon([(X(78), Y(18)), (X(104), Y(18)), (X(91), Y(46))], fill=(246, 198, 42))           # pineapple wedge
    for k in range(6):
        f = (k + 1) / 7
        d.line([(X(78 + 13 * f), Y(18 + 28 * f)), (X(104 - 13 * f), Y(18 + 28 * f))], fill=(226, 170, 30), width=2)
    d.line([(X(96), Y(84)), (X(101), Y(96))], fill=(96, 60, 20), width=max(2, int(0.9 * su)))  # cherry stem
    d.ellipse([X(96 - 6), Y(78 + 6), X(96 + 6), Y(78 - 6)], fill=(120, 12, 24))
    d.ellipse([X(96 - 3.5), Y(78 + 4.5), X(96 - 0.5), Y(78 + 1.5)], fill=(200, 90, 100))
    # the white stripe with BODYARMOR reading upward
    d.rectangle([X(stripe[0]), Y(red_top) - 2, X(stripe[1]), h], fill=B_WHITE)
    stamp(img, (X(116), Y(126)), "BODYARMOR", black(160), B_BLACK, anchor="mt", rotate=90,
          size=(int(104 * sv), int(15 * su)))
    # claims to the right of the stripe
    x0 = X(131)
    for z, txt, mm, f in ((126, "SPORTS", 6.5, black), (119, "DRINK", 6.5, black), (110, "ZERO SUGAR", 5.0, bold),
                          (102, "1,220mg", 5.0, bold), (96.5, "ELECTROLYTES", 4.3, bold), (89, "NATURAL", 4.8, bold),
                          (83.5, "FLAVORS &", 4.8, bold), (78, "SWEETENERS", 4.8, bold), (70.5, "NO ARTIFICIAL", 4.8, bold),
                          (65, "DYES", 4.8, bold), (57.5, "B VITAMINS", 4.8, bold), (50, "ANTIOXIDANTS", 4.8, bold),
                          (44.5, "VITAMINS A, C, & E", 4.3, bold), (41.0, "per container", 2.4, reg),
                          (37.0, "Fruit Punch", 2.7, reg), (33.8, "Flavor with other", 2.7, reg), (30.6, "Natural Flavors", 2.7, reg),
                          (27.4, "*Fruit Images", 2.4, reg), (24.6, "Depict Flavor Only", 2.4, reg),
                          (20.5, "28 FL OZ", 3.4, bold), (17.4, "(828mL)", 2.4, bold)):
        stamp(img, (x0, Y(z)), txt, f(fs(mm)), B_BLACK, anchor="lb")
    # shoulder band text (stretched by body radius / local radius: the sleeve shrinks onto the shoulder)
    st = lambda z: G.BOTTLE["body_r"] * 1000 / float(G.bottle_radius_mm(z))
    for xc in (front - 6, 30.0):                                   # front and back
        stamp(img, (X(xc), Y(160)), "ZERO", black(fs(14)), B_BLACK, anchor="mb", stretch=st(166))
        stamp(img, (X(xc + 6), Y(153)), "SUGAR", bold(fs(6)), B_BLACK, anchor="mb", stretch=st(157))
        stamp(img, (X(xc), Y(146)), "FRUIT", bold(fs(5)), B_RED, anchor="mb", stretch=st(149))
        stamp(img, (X(xc), Y(140)), "PUNCH", bold(fs(5)), B_RED, anchor="mb", stretch=st(143))
    # back: nutrition panel, small print, barcode
    d.rounded_rectangle([X(12), Y(124), X(50), Y(40)], radius=1.5 * su, fill=B_WHITE)
    stamp(img, (X(13.5), Y(119)), "Nutrition Facts", black(fs(3.4)), B_BLACK, anchor="lb")
    zl = 116.0
    for k in range(16):
        heavy = k in (1, 3, 10, 14)
        d.rectangle([X(13.5), Y(zl), X(48.5), Y(zl - (0.7 if heavy else 0.25))], fill=B_BLACK)
        d.rectangle([X(13.5), Y(zl - 1.6), X(13.5 + rng.uniform(10, 28)), Y(zl - 3.1)], fill=B_BLACK)
        zl -= 4.6
    for k in range(14):                                            # ingredient lines, white on red
        z = 112 - 4.2 * k
        d.rectangle([X(54), Y(z), X(54 + rng.uniform(12, 20)), Y(z - 1.6)], fill=(245, 225, 220))
    d.rectangle([X(200), Y(48), X(228), Y(24)], fill=B_WHITE)
    xb = 202.0
    while xb < 226:
        wb = rng.choice([0.4, 0.6, 0.9])
        d.rectangle([X(xb), Y(46), X(xb + wb), Y(30)], fill=B_BLACK); xb += wb + rng.choice([0.4, 0.6, 0.9])
    img = img.filter(ImageFilter.GaussianBlur(0.5))
    img = add_noise(img, 2.0, 2)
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
    bottle_label(f"{out}/bottle_label.png")
    weave(f"{out}/weave.png")
    bamboo_rim(f"{out}/bamboo_rim.png")
    print("wrote", out)
