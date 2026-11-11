"""Geometry of a rectangular block with a vertical through-hole (pure numpy/trimesh, no Isaac Sim needed)."""
import numpy as np
import trimesh


def hole_block_mesh(size, hole_radius, segments=32):
    """trimesh.Trimesh of a size[0] x size[1] x size[2] block with a vertical hole of hole_radius through its centre."""
    lx, ly, lz = size
    hx, hy, hz = lx / 2, ly / 2, lz / 2
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    circle = np.stack([hole_radius * np.cos(ang), hole_radius * np.sin(ang)], 1)
    # point on the rectangle outline in the same direction (angles hit the corners when segments % 8 == 0)
    scale = np.minimum(hx / np.maximum(np.abs(np.cos(ang)), 1e-9), hy / np.maximum(np.abs(np.sin(ang)), 1e-9))
    square = np.stack([scale * np.cos(ang), scale * np.sin(ang)], 1)
    n = segments
    # vertex layout: [top circle, top square, bottom circle, bottom square]
    top_c = np.c_[circle, np.full(n, hz)]
    top_s = np.c_[square, np.full(n, hz)]
    bot_c = np.c_[circle, np.full(n, -hz)]
    bot_s = np.c_[square, np.full(n, -hz)]
    v = np.concatenate([top_c, top_s, bot_c, bot_s])
    TC, TS, BC, BS = 0, n, 2 * n, 3 * n
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[TC + i, TS + i, TS + j], [TC + i, TS + j, TC + j]]          # top ring (normal +z)
        faces += [[BC + i, BS + j, BS + i], [BC + i, BC + j, BS + j]]          # bottom ring (normal -z)
        faces += [[TS + i, BS + i, BS + j], [TS + i, BS + j, TS + j]]          # outer wall (normal outward)
        faces += [[TC + i, BC + j, BC + i], [TC + i, TC + j, BC + j]]          # hole wall (normal inward)
    mesh = trimesh.Trimesh(vertices=v, faces=np.asarray(faces), process=True)
    mesh.fix_normals()
    return mesh
