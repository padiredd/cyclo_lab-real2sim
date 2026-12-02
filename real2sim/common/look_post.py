"""Per-camera image pipeline applied to a rendered sim frame, and the real-vs-sim image numbers. Pure numpy / cv2
(used inside the container by look_server.py and on the host by the fits and sheets).

A real camera is not a renderer: each one has its own exposure, white balance, tone curve, sharpness and noise. The
"post" block of a look holds, per camera, what turns the render into that camera's picture:

    {"cam_left_head": {"color": {"degree": 2, "coef": [[...], [...], [...]]},   # per-channel polynomial on 0-1 values,
                                                                                 # or "matrix": 3x4 affine (then curve)
                       "auto_exposure": {"target": 0.19, "strength": 0.9},       # see exposure_gain
                       "blur_sigma": 0.8,                                        # px, Gaussian
                       "vignette": k,                                            # brightness x (1 - k r^2), r = 1 at the corner
                       "noise_std": 1.5},                                        # grey levels, per pixel
     "cam_left_wrist": {...}, "cam_right_wrist": {...}}
"""
import cv2
import numpy as np

CAMS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist")
CLASSES = ("background", "table", "board", "robot", "rod", "block", "cup", "basket")


# The real cameras' calibration (camera_info of the recordings; identical in the rod, block and cup datasets up to
# 0.2 px of head focal length). K = fx, fy, cx, cy of the sensor's own (landscape) image; D = plumb_bob k1 k2 p1 p2 k3
# (the head images are rectified: no distortion). ROT90: the wrist videos are that image turned by np.rot90(k = 1).
REAL_CAMERAS = {
    "cam_left_head": {"size": (672, 376), "K": (335.83, 335.83, 328.083, 182.042), "D": None, "rot90": 0},
    "cam_left_wrist": {"size": (424, 240), "K": (217.0693, 216.7939, 212.3068, 117.2747),
                       "D": (-0.052128057926893234, 0.06418121606111526, 3.28361893480178e-05, 0.0003574663423933089,
                             -0.021834442391991615), "rot90": 1},
    "cam_right_wrist": {"size": (424, 240), "K": (217.1053, 216.8049, 214.9651, 120.7622),
                        "D": (-0.05471568554639816, 0.060790982097387314, 9.765002323547378e-05, 0.0007512466399930418,
                              -0.020196279510855675), "rot90": 1},
}
_MAPS = {}


def distort_maps(cam):
    """(map_x, map_y), each (H, W) float32 in the sensor's landscape image: the ideal pinhole pixel that every pixel
    of the real (distorted) image shows."""
    if cam not in _MAPS:
        c = REAL_CAMERAS[cam]
        w, h = c["size"]
        fx, fy, cx, cy = c["K"]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        pts = np.stack([u.ravel(), v.ravel()], 1)[:, None, :]
        ideal = cv2.undistortPoints(pts, K, np.array(c["D"]), P=K).reshape(h, w, 2).astype(np.float32)
        _MAPS[cam] = (ideal[..., 0], ideal[..., 1])
    return _MAPS[cam]


def distort(img, cam, nearest=False):
    """A pinhole render (as stored: wrist images already turned to portrait) -> what the real lens records: every
    pixel of the real (distorted) image takes the render's value at its ideal pinhole position."""
    c = REAL_CAMERAS[cam]
    if not c["D"]:
        return img
    land = np.rot90(img, k=-c["rot90"])
    out = cv2.remap(np.ascontiguousarray(land), *distort_maps(cam),
                    interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(np.rot90(out, k=c["rot90"]))


def lens_attrs(cam, focal_length=10.4):
    """USD camera attributes that give the render the real lens' focal lengths and off-centre optical axis:
    {horizontalAperture, verticalAperture, horizontalApertureOffset, verticalApertureOffset} (mm). Measured on the
    renderer: +1 mm horizontal offset moves the picture 1 mm (of aperture) to the left, +1 mm vertical moves it down."""
    c = REAL_CAMERAS[cam]
    w, h = c["size"]
    fx, fy, cx, cy = c["K"]
    ha, va = w * focal_length / fx, h * focal_length / fy
    return {"horizontalAperture": ha, "verticalAperture": va,
            "horizontalApertureOffset": -(cx - (w - 1) / 2) * ha / w, "verticalApertureOffset": (cy - (h - 1) / 2) * va / h}


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.04045) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 0.0031308) ** (1 / 2.4) - 0.055)


def exposure_gain(x, ae):
    """The real cameras expose automatically: a picture that would come out dark (a dark object filling the view) is
    brightened, a bright one darkened. Gain on the linear-light image so that its mean moves toward ae["target"]:
    (target / mean) ** strength, limited to ae["range"]. x: the image after the colour response, 0-1 encoded."""
    mean = float(srgb_to_linear(x).mean())
    lo, hi = ae.get("range", (0.5, 2.5))
    return float(np.clip((ae["target"] / max(mean, 1e-4)) ** ae["strength"], lo, hi))


def merge_looks(base, extra):
    """extra on top of base: lists (lights, shaders, attrs) are joined, dicts updated key by key, the rest replaced."""
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, list) and isinstance(out.get(k), list) and k in ("lights", "shaders", "attrs"):
            out[k] = out[k] + v
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def apply_post(img, post, rng=None, cam=None):
    """img: (H, W, 3) uint8 (any channel order; the colour fit is made in the same order). post: one camera's dict.
    cam: with post["distort"], the camera whose real lens distortion is applied first."""
    if not post:
        return img
    if post.get("distort") and cam:
        img = distort(img, cam)
    x = img.astype(np.float32) / 255.0
    color = post.get("color")
    if color:
        if "matrix" in color:
            # (3, 4): out = M [in, 1], made in linear light (the camera's colour mixing and exposure), then encoded again
            m = np.asarray(color["matrix"], np.float32)
            x = linear_to_srgb(np.clip(srgb_to_linear(x) @ m[:, :3].T + m[:, 3], 0.0, None))
        if "coef" in color:
            c = np.asarray(color["coef"], np.float32)            # (3, degree + 1), lowest power first
            x = np.clip(x, 0.0, 1.0)
            x = sum(c[None, None, :, k] * x ** k for k in range(c.shape[1]))
        if "lut" in color:                                       # (3, 256) per-channel tables
            lut = np.asarray(color["lut"], np.float32)
            idx = np.clip(np.rint(np.clip(x, 0, 1) * 255), 0, 255).astype(np.int32)
            x = np.stack([lut[c][idx[..., c]] for c in range(3)], -1) / 255.0
    if post.get("auto_exposure"):
        x = np.clip(x, 0.0, 1.0)
        x = linear_to_srgb(np.clip(exposure_gain(x, post["auto_exposure"]) * srgb_to_linear(x), 0.0, 1.0))
    if post.get("vignette"):
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        x = x * (1.0 - float(post["vignette"]) * r2)[..., None]
    if post.get("blur_sigma"):
        x = cv2.GaussianBlur(x, (0, 0), float(post["blur_sigma"]))
    if post.get("noise_std") and rng is not None:
        x = x + rng.normal(0.0, float(post["noise_std"]) / 255.0, x.shape).astype(np.float32)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def region_stats(real, sim, seg, down=4):
    """Per region (CLASSES by the sim's segmentation) and for the whole image: mean |real - sim| on the images shrunk
    by `down` (area average: texture detail and 1-2 px edges do not count, colour, shading and placement do), the pixel
    count and the mean colour of each. real, sim: (H, W, 3) uint8, seg: (H, W) uint8 class ids."""
    h, w = real.shape[:2]
    size = (w // down, h // down)
    r = cv2.resize(real, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    s = cv2.resize(sim, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.resize(seg, size, interpolation=cv2.INTER_NEAREST)
    diff = np.abs(r - s).mean(-1)
    out = {"all": {"n": int(diff.size), "diff": float(diff.mean()), "real": r.reshape(-1, 3).mean(0).tolist(),
                   "sim": s.reshape(-1, 3).mean(0).tolist()}}
    for k, name in enumerate(CLASSES):
        m = g == k
        if m.sum() >= 8:
            out[name] = {"n": int(m.sum()), "diff": float(diff[m].mean()), "real": r[m].mean(0).tolist(),
                         "sim": s[m].mean(0).tolist()}
    return out


def pool(stats_list):
    """Pixel-weighted mean of region_stats dicts."""
    out = {}
    for st in stats_list:
        for name, v in st.items():
            o = out.setdefault(name, {"n": 0, "diff": 0.0, "real": np.zeros(3), "sim": np.zeros(3)})
            o["n"] += v["n"]
            o["diff"] += v["diff"] * v["n"]
            o["real"] += np.asarray(v["real"]) * v["n"]
            o["sim"] += np.asarray(v["sim"]) * v["n"]
    return {name: {"n": o["n"], "diff": round(o["diff"] / o["n"], 2), "real": (o["real"] / o["n"]).round(1).tolist(),
                   "sim": (o["sim"] / o["n"]).round(1).tolist()} for name, o in out.items()}
