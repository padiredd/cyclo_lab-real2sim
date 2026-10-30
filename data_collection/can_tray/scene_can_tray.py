"""The pick-cube scene (../scene.py) with the object (cup or can) and the tray (assets/) instead of the block.

The block stays in the env config (PickCubeScene measures the table height from it) but is invisible and parked on the
far corner of the table, out of reach and out of every camera. reset() places the object and the tray first, so they
settle together with the robot during the base class's settle ticks.
Import only after the Isaac Sim app is launched.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "assets")]
from assets import can_cfg, cup_cfg, tray_cfg   # noqa: E402
from collect_config import CubeConfig           # noqa: E402
from scene import PickCubeScene                 # noqa: E402
from sim_cameras import rod_rot_with_yaw        # noqa: E402

BLOCK_PARK = (1.15, 0.90)   # m, env frame: far corner of the table top (flat to x 1.24, |y| 0.98)


class CanTrayScene(PickCubeScene):
    """obj_kind: "cup" or "can"; the object is self.obj, the tray self.tray."""
    def __init__(self, num_envs, device, scene_cfg, obj_kind="cup"):
        cube = CubeConfig()

        def hook(env_cfg):
            env_cfg.scene.cube.spawn.visible = False
            env_cfg.scene.cube.init_state.pos = (*BLOCK_PARK, cube.spawn_z)
            env_cfg.scene.obj = {"cup": cup_cfg, "can": can_cfg}[obj_kind]()
            env_cfg.scene.tray = tray_cfg()

        super().__init__(num_envs, device, cube, scene_cfg, cfg_hook=hook)
        self.obj, self.tray = self.unwrapped.scene["obj"], self.unwrapped.scene["tray"]

    def _place(self, obj, xy_yaw, z):
        n = self.num_envs
        pose = torch.zeros(n, 7, device=self.device)
        pose[:, 0:2] = xy_yaw[:, 0:2] + self.origins[:, 0:2]
        pose[:, 2] = z + self.origins[:, 2]
        pose[:, 3:] = torch.tensor([rod_rot_with_yaw((1.0, 0.0, 0.0, 0.0), float(y)) for y in xy_yaw[:, 2]], device=self.device)
        ids = torch.arange(n, device=self.device)
        obj.write_root_pose_to_sim(pose, env_ids=ids)
        obj.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids=ids)

    def reset(self, obj_xy_yaw, tray_xy_yaw, generator=None):
        """obj_xy_yaw, tray_xy_yaw (N, 3): x, y (env frame, m), yaw (deg). Robot to the yaml start, both on the table,
        settle. Returns the settled object and tray root poses (world): (pos (N, 3), quat (N, 4)) each."""
        table = 0.7256 + 0.001                     # the table's collision top (+1 mm); the origins are the bottom centres
        self._place(self.obj, obj_xy_yaw, table)
        self._place(self.tray, tray_xy_yaw, table)
        n = self.num_envs
        park = torch.tensor([[*BLOCK_PARK, 0.0]] * n, device=self.device)
        super().reset(park, generator)
        return ((self.obj.data.root_pos_w.clone(), self.obj.data.root_quat_w.clone()),
                (self.tray.data.root_pos_w.clone(), self.tray.data.root_quat_w.clone()))

    def pose_env(self, obj):
        """(N, 7) root pose of the object or tray in the env frame (bottom centre, wxyz)."""
        return torch.cat([obj.data.root_pos_w - self.origins, obj.data.root_quat_w], -1)
