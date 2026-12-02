"""The can-tray scene with the tray turned upside down (the real "basket") and the cup on the robot's left.

Differences from can_tray.scene_can_tray.ObjectTrayScene: the tray is placed rotated 180 deg about x with its origin (the
tray's floor centre, now the top) TRAY_HEIGHT above the table, so its rim rests on the table and the cup can be set on
its upturned base; the table height honours scene_cfg.table_raise (--table_in 29.25), which the can-tray reset did not.
Import only after the Isaac Sim app is launched.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import os
import sys

import torch

HERE = os.path.dirname(os.path.realpath(__file__))
from real2sim.common.object_scene import BLOCK_PARK, ObjectTrayScene   # noqa: E402
from real2sim.common.cameras import rod_rot_with_yaw              # noqa: E402
from real2sim.tasks.cup_basket.cup_basket_config import TRAY_HEIGHT             # noqa: E402

SCANNED_TABLE_TOP = 0.7256        # m, collect_config.SCANNED_TABLE_TOP
FLIPPED = (0.0, 1.0, 0.0, 0.0)    # wxyz: 180 deg about x


class CupBasketScene(ObjectTrayScene):
    def __init__(self, num_envs, device, scene_cfg, cfg_hook=None, hollow_cup=True, cup_usd="cup_handover.usda"):
        """hollow_cup: a pinchable cup collider (wall slabs) instead of the solid taper. cup_usd: which hollow cup file;
        cup_handover.usda (default since 2026-11-03) = the measured 6.25 in cup with a solid grip section,
        cup_hollow.usda = the old 5.5 in cup (v0-v2 runs)."""
        cup_usd = scene_cfg.cup_usd or cup_usd   # --thin_cup (common/cli.py) overrides the caller's choice

        def hook(env_cfg):
            from real2sim.assets.objects.objects import tray_cfg
            # 3.25 in tall (TRAY_HEIGHT); with the real look (--real_look) the real basket's shape and weave:
            # basket_round_opaque.usda = the upturned base curving into the walls (geometry.BASKET_ROUND, 2.5 cm
            # radius, 2026-11-17) with the weave closed (no see-through holes); replay_test/look/README.md
            env_cfg.scene.tray = tray_cfg(usd="basket_round_opaque.usda" if scene_cfg.real_look else "basket.usda")
            if hollow_cup:
                from real2sim.assets.objects.objects import cup_cfg
                env_cfg.scene.obj = cup_cfg(hollow=True, usd=cup_usd)
            if cfg_hook is not None:
                cfg_hook(env_cfg)

        super().__init__(num_envs, device, scene_cfg, obj_kind="cup", cfg_hook=hook)
        self.table_z = SCANNED_TABLE_TOP + scene_cfg.table_raise + 0.001     # the collision top (+1 mm), env frame

    def _place_rot(self, obj, xy_yaw, z, base_rot):
        n = self.num_envs
        pose = torch.zeros(n, 7, device=self.device)
        pose[:, 0:2] = xy_yaw[:, 0:2] + self.origins[:, 0:2]
        pose[:, 2] = z + self.origins[:, 2]
        pose[:, 3:] = torch.tensor([rod_rot_with_yaw(base_rot, float(y)) for y in xy_yaw[:, 2]], device=self.device)
        ids = torch.arange(n, device=self.device)
        obj.write_root_pose_to_sim(pose, env_ids=ids)
        obj.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids=ids)

    def reset(self, cup_xy_yaw, tray_xy_yaw, generator=None, joint_offsets=None):
        """cup_xy_yaw, tray_xy_yaw (N, 3): x, y (env frame, m), yaw (deg). The cup upright on the table, the tray
        upside down (rim on the table), robot at the yaml start (+ joint_offsets), settle. Returns
        ((cup pos, cup quat), (tray pos, tray quat)) in world coordinates."""
        self._place_rot(self.obj, cup_xy_yaw, self.table_z, (1.0, 0.0, 0.0, 0.0))
        self._place_rot(self.tray, tray_xy_yaw, self.table_z + TRAY_HEIGHT, FLIPPED)
        n = self.num_envs
        park = torch.tensor([[*BLOCK_PARK, 0.0]] * n, device=self.device)
        # PickCubeScene.reset: robot pose, DR, cube parked, settle ticks; the cube's settled height sets table_top_z
        from real2sim.common.scene import PickCubeScene
        PickCubeScene.reset(self, park, generator, joint_offsets=joint_offsets)
        return ((self.obj.data.root_pos_w.clone(), self.obj.data.root_quat_w.clone()),
                (self.tray.data.root_pos_w.clone(), self.tray.data.root_quat_w.clone()))

    # ------------------------------------------------------------------ measurements
    def tray_top_z(self):
        """(N,) height of the tray's upturned base above the table (env frame): TRAY_HEIGHT when it rests on its rim."""
        return self.tray.data.root_pos_w[:, 2] - self.origins[:, 2] - self.table_z + 0.001

    def cup_state(self, cup_height):
        """Per env: cup bottom centre in the tray frame (N, 3), tilt (deg), bottom height above the table (m), speed (m/s)."""
        import isaaclab.utils.math as mu
        p, q = self.obj.data.root_pos_w, self.obj.data.root_quat_w
        up = mu.quat_apply(q, torch.tensor([[0.0, 0.0, 1.0]], device=p.device).expand(len(p), 3))
        tilt = torch.rad2deg(torch.acos(up[:, 2].clamp(-1, 1)))
        tp, tq = self.tray.data.root_pos_w, self.tray.data.root_quat_w
        local = mu.quat_apply(mu.quat_inv(tq), p - tp)                 # tray frame: z points DOWN once flipped
        bottom = p[:, 2] - self.origins[:, 2] - self.table_z + 0.001
        speed = self.obj.data.root_lin_vel_w.norm(dim=-1)
        return local, tilt, bottom, speed
