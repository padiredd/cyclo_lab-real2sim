"""Backdrop surfaces (env frame), shared by the offline texture baking (host) and the scene (container). Pure python.

Each surface is a quad given by its corner at texture coordinate (s, t) = (0, 0) and the two edge vectors along s and
t. USD texture coordinates have t = 0 at the BOTTOM row of the image, so image row r (from the top) is t = 1 - (r+0.5)/H.
"""


def surfaces(cfg):
    """{name: (origin, edge_s, edge_t, (width_px, height_px))} for a SurroundingsConfig."""
    x0, x1 = cfg.x_range
    y, h, z = cfg.y_half, cfg.wall_height, cfg.floor_z
    quads = {
        # floor: s along -y (left to right as the head camera sees it), t along +x (away from the robot)
        "floor": ((x0, y, z), (0.0, -2 * y, 0.0), (x1 - x0, 0.0, 0.0)),
        # back wall facing the robot: s along -y, t up
        "back": ((x1, y, z), (0.0, -2 * y, 0.0), (0.0, 0.0, h)),
        # left wall (+y): s along +x, t up; right wall (-y): s along -x, t up (both read left to right from inside)
        "left": ((x0, y, z), (x1 - x0, 0.0, 0.0), (0.0, 0.0, h)),
        "right": ((x1, -y, z), (x0 - x1, 0.0, 0.0), (0.0, 0.0, h)),
    }
    out = {}
    for name, (o, es, et) in quads.items():
        ls, lt = sum(v * v for v in es) ** 0.5, sum(v * v for v in et) ** 0.5
        scale = cfg.texture_px / max(ls, lt)
        out[name] = (o, es, et, (max(1, round(ls * scale)), max(1, round(lt * scale))))
    return out


def corners(origin, edge_s, edge_t):
    """The quad's four corners in (s, t) order (0, 0), (1, 0), (1, 1), (0, 1)."""
    o, s, t = origin, edge_s, edge_t
    return [tuple(o), tuple(o[i] + s[i] for i in range(3)), tuple(o[i] + s[i] + t[i] for i in range(3)),
            tuple(o[i] + t[i] for i in range(3))]
