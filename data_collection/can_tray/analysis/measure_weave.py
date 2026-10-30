"""Weave period and strip fraction of the real tray, from the top-down photo (data_local/can_tray_photos/tray_top.jpg).
Container: /isaac-sim/python.sh data_collection/can_tray/analysis/measure_weave.py data_local/can_tray_photos/tray_top.jpg"""
import sys, numpy as np
from PIL import Image
im = np.asarray(Image.open(sys.argv[1]).convert("HSV")).astype(float)
s = im[..., 1] / 255; v = im[..., 2] / 255
crop = (s[600:1000, 400:800] > 0.17).astype(float)        # bamboo strip mask in the floor centre (1200x1600 image)
print("strip fraction", crop.mean().round(3))
px_per_cm = (1170 - 90) / 28.0
for name, line in (("diag +45", np.array([crop[i, i] for i in range(400)])), ("diag -45", np.array([crop[i, 399 - i] for i in range(400)])),
                   ("row", crop[200]), ("col", crop[:, 200])):
    x = line - line.mean(); ac = np.correlate(x, x, "full")[len(x) - 1:]; ac /= ac[0]
    peaks = [k for k in range(4, 120) if ac[k] > ac[k - 1] and ac[k] >= ac[k + 1] and ac[k] > 0.1]
    step = np.sqrt(2) if name.startswith("diag") else 1.0
    print(f"{name}: first autocorr peaks (px along line) {peaks[:4]} -> period {peaks[0] * step / px_per_cm:.2f} cm" if peaks else f"{name}: no peak")
