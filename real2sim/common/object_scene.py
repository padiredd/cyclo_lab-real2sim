"""The pick-cube scene (../scene.py) with the object (cup, can or bottle) and the tray (assets/) instead of the block.

The block stays in the env config (PickCubeScene measures the table height from it) but is invisible and parked on the
far corner of the table, out of reach and out of every camera. reset() places the object and the tray first, so they
settle together with the robot during the base class's settle ticks.
Import only after the Isaac Sim app is launched.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # repo root, so `import real2sim...` works
import os
import sys

import torch

HERE = os.path.dirname(os.path.realpath(__file__))
from real2sim.assets.objects.objects import CAP_SEAT_Z, bottle_cfg, can_cfg, cap_cfg, cup_cfg, tray_cfg   # noqa: E402
from real2sim.assets.objects import geometry as G                            # noqa: E402
import isaaclab.utils.math as mu                # noqa: E402
from real2sim.common.collect_config import CubeConfig           # noqa: E402
from real2sim.common.scene import PickCubeScene                 # noqa: E402
from real2sim.common.cameras import rod_rot_with_yaw        # noqa: E402

BLOCK_PARK = (1.15, 0.90)   # m, env frame: far corner of the table top (flat to x 1.24, |y| 0.98)


class ObjectTrayScene(PickCubeScene):
    """obj_kind: "cup", "can" or "bottle"; the object is self.obj, the tray self.tray.
    The bottle comes with its screw cap: self.cap is a separate rigid body whose internal 3-start thread meshes with the
    bottle's finish (PhysX SDF collision, see assets/geometry.py SCREW). Nothing but contact holds it: it must be
    twisted counter-clockwise ~3/4 turn to come off, pulling does not work, and it can be screwed back on. reset()
    puts it screwed down at the bottle's yaw. For the thread contact the physics runs at 120 Hz (control stays 15 Hz)
    with the Factory nut-bolt PhysX settings. screw_state() reports the cap's turn and rise. self.cap is None for the
    other objects."""
    def __init__(self, num_envs, device, scene_cfg, obj_kind="cup", cfg_hook=None):
        """cfg_hook(env_cfg): optional extra edits to the env config (e.g. an observer camera for a video)."""
        cube = CubeConfig()
        self.obj_kind = obj_kind

        def hook(env_cfg):
            env_cfg.scene.cube.spawn.visible = False
            env_cfg.scene.cube.init_state.pos = (*BLOCK_PARK, cube.spawn_z)
            env_cfg.scene.obj = {"cup": cup_cfg, "can": can_cfg, "bottle": bottle_cfg}[obj_kind]()
            env_cfg.scene.tray = tray_cfg()
            if obj_kind == "bottle":
                env_cfg.scene.cap = cap_cfg()
                env_cfg.sim.dt = 1.0 / 120.0                          # thread contact: 120 Hz physics (Factory nut-bolt)
                env_cfg.decimation = round(1.0 / (15.0 * env_cfg.sim.dt))
                env_cfg.sim.render_interval = env_cfg.decimation
                px = env_cfg.sim.physx
                px.bounce_threshold_velocity = 0.2
                px.friction_offset_threshold = 0.01
                px.friction_correlation_distance = 0.00625
                px.gpu_max_num_partitions = 1                          # Factory: "important for stable simulation"
            if cfg_hook is not None:
                cfg_hook(env_cfg)

        super().__init__(num_envs, device, cube, scene_cfg, cfg_hook=hook)
        self.obj, self.tray = self.unwrapped.scene["obj"], self.unwrapped.scene["tray"]
        self.cap = self.unwrapped.scene["cap"] if obj_kind == "bottle" else None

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
        if self.cap is not None:
            self._place(self.cap, obj_xy_yaw, table + CAP_SEAT_Z)      # screwed down: same yaw as the bottle
        n = self.num_envs
        park = torch.tensor([[*BLOCK_PARK, 0.0]] * n, device=self.device)
        super().reset(park, generator)
        return ((self.obj.data.root_pos_w.clone(), self.obj.data.root_quat_w.clone()),
                (self.tray.data.root_pos_w.clone(), self.tray.data.root_quat_w.clone()))

    def screw_state(self):
        """(turn deg (N,), rise m (N,), on_neck (N,) bool) of the cap relative to the bottle: turn = yaw of the cap about
        the bottle's axis (counter-clockwise from above positive, unwrapped only within +-180), rise = height of the
        cap's rim above its screwed-down seat, on_neck = rise below the thread travel. Zeros for other objects."""
        n = self.num_envs
        if self.cap is None:
            z = torch.zeros(n, device=self.device)
            return z, z, torch.zeros(n, dtype=torch.bool, device=self.device)
        qb, qc = self.obj.data.root_quat_w, self.cap.data.root_quat_w
        rel = mu.quat_mul(mu.quat_inv(qb), qc)
        turn = torch.rad2deg(mu.euler_xyz_from_quat(rel)[2])
        turn = (turn + 180.0) % 360.0 - 180.0
        up = mu.quat_apply(qb, torch.tensor([[0.0, 0.0, 1.0]], device=self.device).expand(n, 3))
        rise = ((self.cap.data.root_pos_w - self.obj.data.root_pos_w) * up).sum(-1) - CAP_SEAT_Z
        return turn, rise, rise < G.SCREW["travel"]

    def pose_env(self, obj):
        """(N, 7) root pose of the object or tray in the env frame (bottom centre, wxyz)."""
        return torch.cat([obj.data.root_pos_w - self.origins, obj.data.root_quat_w], -1)
