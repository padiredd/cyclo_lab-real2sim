"""A rectangular block with a vertical through-hole, spawned as a mesh (the real pink/green foam block has a hole).

HoleBlockCfg is an Isaac Lab mesh spawner config: size (length x, width y, height z) and hole_radius. The mesh is built
from geometry (no asset file): a top and bottom ring (square outline minus the circle), the four outer walls and the
inner cylinder wall. Collisions use Isaac Lab's default for meshes, the convex hull, i.e. the solid block without the
hole; the fingers only ever touch the outer faces, so that is fine for grasping.
Import only after the Isaac Sim app is launched.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
from dataclasses import MISSING
from typing import Callable

import isaacsim.core.utils.prims as prim_utils
from isaaclab.sim.spawners.meshes import meshes_cfg
from isaaclab.sim.spawners.meshes.meshes import _spawn_mesh_geom_from_mesh
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass

from real2sim.assets.objects.hole_block_mesh import hole_block_mesh


@clone
def spawn_hole_block(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the block at prim_path (the clone decorator resolves a regex path to one prim per env)."""
    mesh = hole_block_mesh(cfg.size, cfg.hole_radius, cfg.segments)
    _spawn_mesh_geom_from_mesh(prim_path, cfg, mesh, translation, orientation, None)
    return prim_utils.get_prim_at_path(prim_path)


@configclass
class HoleBlockCfg(meshes_cfg.MeshCfg):
    """Block with a vertical through-hole. size = (length, width, height) in m."""
    func: Callable = spawn_hole_block
    size: tuple = MISSING
    hole_radius: float = 0.01
    segments: int = 32
