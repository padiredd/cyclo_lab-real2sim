"""Textures for the BODYARMOR LYTE Peach Mango 28 oz bottle and its cap, drawn from the user's photos
(data_local/bottle_cap_photos/bottle_lyte_28oz.jpg, cap_inside.jpg).

  lyte_label.png   the shrink sleeve unwrapped: u = around the bottle (0..1 = 360 deg, 270 mm at the 86 mm body), v = up
                   the sleeve by arc length (lyte_geometry.label_v). Layout measured on the photo (front = x 135 mm,
                   heights from the bottle's 5.3 px/mm body scale):
                     shoulder (z 132-181.4): peach, coral ring at the top edge (z 177.5-181.4), "LYTE" (z 143-158), "35
                     CALORIES" (z 138), "PEACH MANGO" (z 118-128, on the top of the body)
                     body: a peach stripe (front -21 .. +9 mm) with "BODYARMOR" reading upward (z 17-109); coral right
                     panel with the claims (SPORTS DRINK z 113 ... 28 FL OZ z 20), thin divider lines; coral left side
                     with peach slices (z 15-60); back: nutrition panel, small print, barcode
  cap_starburst.png opaque disc decal for the cap's ceiling: PP colour, 16 embossed rays + mould numbers
Colours: photo medians, lit side, text pixels removed (analysis/measure_photos.py): peach (215, 139, 98), coral
(188, 98, 74), print (54, 37, 29) sRGB, used as measured (a 6 % lift looked washed out under the sim lights).
Run (container): /isaac-sim/python.sh real2sim/assets/bottle/lyte_textures.py [out_dir]
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.realpath(__file__))
from real2sim.assets.bottle import lyte_geometry as L       # noqa: E402
from real2sim.assets.objects.textures import add_noise, font, stamp   # noqa: E402  (can_tray helpers)

lift = lambda c, k=1.0: tuple(int(min(255, v * k)) for v in c)
PEACH, CORAL, INK = lift((215, 139, 98)), lift((188, 98, 74)), (54, 37, 29)
CORAL_RING = lift((200, 92, 62))
FRONT = 135.0                                   # mm around the label: the front (stripe / LYTE side) faces the camera


def lyte_label(path, w=2048, h=1536, seed=7):
    circ = 2 * math.pi * L.BODY_R
    su, sv = w / circ, h / float(L.sleeve_arc()[1][-1])
    X = lambda x: x * su
    Y = lambda z: h * (1 - float(L.label_v(z)))
    fs = lambda mm: int(mm * sv / 0.72)
    black, bold, reg = (lambda n: font("Lato-Black.ttf", n)), (lambda n: font("Lato-Bold.ttf", n)), (lambda n: font("Lato-Regular.ttf", n))
    st = lambda z: L.BODY_R / float(L.radius_mm(z))          # the sleeve shrinks onto the shoulder: stretch text there
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (w, h), CORAL)
    d = ImageDraw.Draw(img)
    # shoulder: peach all round, coral ring at the top edge
    d.rectangle([0, 0, w, Y(132)], fill=PEACH)
    d.rectangle([0, 0, w, Y(177.5)], fill=CORAL_RING)          # top 4 mm (photo)
    # front peach area under the shoulder (PEACH MANGO) joining the stripe
    d.rectangle([X(FRONT - 45), Y(132), X(FRONT + 40), Y(113)], fill=PEACH)
    # peach slices left of the stripe (drawn before the stripe: it overlaps them)
    for cx, cz, rr, a0 in ((FRONT - 27, 30, 13, 200), (FRONT - 33, 48, 11, 230)):
        bb = [X(cx - rr), Y(cz + rr), X(cx + rr), Y(cz - rr)]
        d.pieslice(bb, a0, a0 + 180, fill=(236, 120, 60))                      # skin
        inner = [X(cx - rr + 1.6), Y(cz + rr - 1.6), X(cx + rr - 1.6), Y(cz - rr + 1.6)]
        d.pieslice(inner, a0, a0 + 180, fill=(250, 196, 70))                   # flesh
        d.pieslice([X(cx - 0.35 * rr), Y(cz + 0.35 * rr), X(cx + 0.35 * rr), Y(cz - 0.35 * rr)], a0, a0 + 180, fill=(232, 150, 52))
    # the peach stripe with BODYARMOR reading upward
    s0, s1 = FRONT - 21, FRONT + 9
    d.rectangle([X(s0), Y(113), X(s1), h], fill=PEACH)
    stamp(img, (X(FRONT - 6), Y(109)), "BODYARMOR", black(160), INK, anchor="mt", rotate=90, size=(int(92 * sv), int(19 * su)))
    # shoulder text (front)
    stamp(img, (X(FRONT - 5), Y(143)), "LYTE", black(fs(15)), INK, anchor="mb", stretch=st(150))
    stamp(img, (X(FRONT - 3), Y(136.5)), "35 CALORIES†", black(fs(4.6)), INK, anchor="mb", stretch=st(138))
    stamp(img, (X(FRONT - 4), Y(124.5)), "PEACH", reg(fs(4.4)), INK, anchor="mb")
    stamp(img, (X(FRONT - 4), Y(118.5)), "MANGO", reg(fs(4.4)), INK, anchor="mb")
    # back shoulder: LYTE again, smaller
    stamp(img, (X(FRONT - 135 + 20), Y(147)), "LYTE", black(fs(10)), INK, anchor="mb", stretch=st(150))
    # claims panel right of the stripe: laid out top-down with a pixel cursor (the grooves stretch z -> v unevenly, so
    # placing lines by z overlaps them); divider lines between the groups, as on the photo
    x0 = X(s1 + 3)
    groups = [[("SPORTS", 4.6, black), ("DRINK", 4.6, black), ("3g SUGAR†", 3.0, bold)],
              [("1,740mg", 3.2, bold), ("ELECTROLYTES†", 2.8, bold)],
              [("NATURAL", 3.4, black), ("FLAVORS &", 3.4, black), ("SWEETENERS", 3.4, black)],
              [("NO ARTIFICIAL", 3.4, black), ("DYES", 3.4, black)],
              [("B VITAMINS", 3.0, bold)],
              [("ANTIOXIDANTS", 3.4, black), ("VITAMINS A, C, & E", 2.8, bold)],
              [("CALCIUM +", 3.2, black), ("VITAMIN D", 3.2, black)],
              [("COCONUT", 2.8, black), ("WATER", 2.8, black), ("1g/container", 1.8, reg)],
              [("Peach Mango", 1.9, reg), ("Flavor with other", 1.9, reg), ("Natural Flavors", 1.9, reg),
               ("*Fruit Images", 1.7, reg), ("Depict Flavor Only", 1.7, reg)],
              [("28 FL OZ", 3.0, black), ("(828mL)", 1.9, bold)]]
    y = Y(113.5)
    gap = 0.6 * sv                                                 # px between a divider and the text around it
    for gi, g in enumerate(groups):
        for txt, mm, f in g:
            fnt = f(fs(mm))
            stamp(img, (x0, y), txt, fnt, INK, anchor="lt")       # stamp's "t" = top of the text's own ink box
            l, t, r, b = fnt.getbbox(txt)
            y += (b - t) + 0.28 * mm * sv                          # ink height + leading
        if gi < len(groups) - 2:
            y += gap
            d.rectangle([x0, y, X(s1 + 31), y + max(2, 0.25 * sv)], fill=INK)
            y += gap
    # barcode just past the claims (visible at the photo's right edge), nutrition panel at the back
    d.rectangle([X(s1 + 36), Y(48), X(s1 + 52), Y(22)], fill=(244, 240, 232))
    xb = s1 + 37.0
    while xb < s1 + 51:
        wb = rng.choice([0.35, 0.5, 0.8])
        d.rectangle([X(xb), Y(46), X(xb + wb), Y(26)], fill=INK); xb += wb + rng.choice([0.35, 0.5, 0.8])
    bx = FRONT - 135 + 6
    d.rounded_rectangle([X(bx), Y(110), X(bx + 38), Y(30)], radius=1.5 * su, fill=PEACH)
    stamp(img, (X(bx + 1.5), Y(105.5)), "Nutrition Facts", black(fs(3.2)), INK, anchor="lb")
    zl = 102.5
    for k in range(15):
        heavy = k in (1, 3, 9, 13)
        d.rectangle([X(bx + 1.5), Y(zl), X(bx + 36.5), Y(zl - (0.6 if heavy else 0.22))], fill=INK)
        d.rectangle([X(bx + 1.5), Y(zl - 1.5), X(bx + 1.5 + rng.uniform(10, 26)), Y(zl - 2.9)], fill=INK)
        zl -= 4.6
    for k in range(24):                                            # ingredient small print next to the panel
        z = 104 - 2.6 * k
        d.rectangle([X(bx + 42), Y(z), X(bx + 42 + rng.uniform(14, 24)), Y(z - 0.7)], fill=lift(INK, 1.6))
    img = img.filter(ImageFilter.GaussianBlur(0.5))
    add_noise(img, 2.0, seed + 1).save(path)


def cap_starburst(path, px=512, rays=16, seed=3):
    """Opaque disc decal for the cap's ceiling (u, v = 0..1 over the disc's diameter): the natural PP colour with the
    embossed starburst (slightly brighter rays) and a few mould-cavity marks, as in cap_inside.jpg."""
    rng = np.random.default_rng(seed)
    base = (226, 229, 228)
    img = Image.new("RGB", (px, px), base)
    d = ImageDraw.Draw(img)
    c = px / 2
    for k in range(rays):
        a = 2 * math.pi * k / rays + rng.uniform(-0.03, 0.03)
        ln = c * (0.55 if k % 2 else 0.80)
        tip = (c + ln * math.cos(a), c + ln * math.sin(a))
        d.polygon([(c + 6 * math.cos(a + math.pi / 2), c + 6 * math.sin(a + math.pi / 2)), tip,
                   (c + 6 * math.cos(a - math.pi / 2), c + 6 * math.sin(a - math.pi / 2))], fill=(247, 249, 248))
        d.line([(c, c), tip], fill=(196, 200, 199), width=1)          # the ridge's shaded side
    for k, txt in enumerate(("E", "4", "A", "16", "C", "3")):          # mould marks around the starburst
        a = 2 * math.pi * (k + 0.5) / 6
        d.text((c + 0.84 * c * math.cos(a), c + 0.84 * c * math.sin(a)), txt, font=font("Lato-Bold.ttf", 34),
               fill=(205, 209, 208), anchor="mm")
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    add_noise(img, 1.5, seed + 1).save(path)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data_local/bottle_cap_assets/textures"
    os.makedirs(out, exist_ok=True)
    lyte_label(f"{out}/lyte_label.png")
    cap_starburst(f"{out}/cap_starburst.png")
    print("wrote", out)
