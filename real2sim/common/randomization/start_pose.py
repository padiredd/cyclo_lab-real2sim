"""Items 1 + 2b: per-episode start-pose offset (both arms) and gripper open/close commands (picking arm). Torch only.

sample(n) -> (offsets (N, J) rad added to the robot's default joint positions at reset, grip_open (N,), grip_close (N,));
the picking arm's four gripper joints get offset = grip_open - default, so each episode starts at its own open value.
info(i) describes env i's draw for meta.json.
"""
import math

import torch


class StartPoseSampler:
    def __init__(self, scene, side, pose_cfg, grip_cfg, grasp_cfg, device, generator=None):
        """pose_cfg: StartPoseRandConfig or None; grip_cfg: GripperCmdRandConfig or None; grasp_cfg: GraspConfig (the
        nominal open/close used when grip_cfg is None)."""
        self.pose_cfg, self.grip_cfg, self.grasp_cfg = pose_cfg, grip_cfg, grasp_cfg
        self.device, self.gen, self.side = device, generator, side
        r = scene.robot
        self.default = r.data.default_joint_pos[0].clone()
        self.arm_ids = {s: [r.find_joints(f"arm_{s}_joint{j}")[0][0] for j in (pose_cfg.joints if pose_cfg else ())]
                        for s in ("l", "r")}
        self.grip_ids = scene.grip_ids[side]
        self.last = None

    def sample(self, n):
        dev, g = self.device, self.gen
        off = torch.zeros(n, self.default.numel(), device=dev)
        pc = self.pose_cfg
        if pc is not None:
            nominal = torch.rand(n, device=dev, generator=g) < pc.p_nominal
            for s, ids in self.arm_ids.items():
                d = (2 * torch.rand(n, len(ids), device=dev, generator=g) - 1) * math.radians(pc.arm_joint_deg)
                off[:, ids] = d * (~nominal).float()[:, None]
        gc, nom = self.grip_cfg, self.grasp_cfg
        if gc is not None:
            u = torch.rand(n, 2, device=dev, generator=g)
            grip_open = gc.open[0] + u[:, 0] * (gc.open[1] - gc.open[0])
            grip_close = gc.close[0] + u[:, 1] * (gc.close[1] - gc.close[0])
        else:
            grip_open = torch.full((n,), nom.gripper_open, device=dev)
            grip_close = torch.full((n,), nom.gripper_close, device=dev)
        off[:, self.grip_ids] = grip_open[:, None] - self.default[self.grip_ids]
        self.last = (off, grip_open, grip_close)
        return self.last

    def info(self, i):
        off, go, gc = self.last
        arms = {s: [round(math.degrees(float(off[i, j])), 2) for j in ids] for s, ids in self.arm_ids.items()}
        return {"arm_offset_deg": arms, "joints": list(self.pose_cfg.joints) if self.pose_cfg else [],
                "gripper_open": round(float(go[i]), 4), "gripper_close": round(float(gc[i]), 4)}
