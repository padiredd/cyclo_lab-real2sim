"""Gripper action that keeps the two RH-P12-RN fingers symmetric, like the real gripper's linkage."""

from __future__ import annotations

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass


class SymmetricGripperAction(JointPositionAction):
    """Joint position action for the four finger joints of one gripper, with a software linkage.

    The policy's one gripper value goes to all four joints, as in :class:`JointPositionAction`. On top of that, each
    joint's target is pulled toward the four joints' average: ``target_i = cmd + k * (mean(q) - q_i)``. The real
    gripper's linkage moves both fingers, base and tip, together; in sim the joints are separate drives, and contact
    with an object can push them apart (one finger closes through the object while the other lags, or the tips close
    while the bases stay open).
    """

    cfg: SymmetricGripperActionCfg

    def apply_actions(self):
        q = self._asset.data.joint_pos[:, self._joint_ids]
        targets = self.processed_actions + self.cfg.coupling_gain * (q.mean(dim=1, keepdim=True) - q)
        self._asset.set_joint_position_target(targets, joint_ids=self._joint_ids)


@configclass
class SymmetricGripperActionCfg(JointPositionActionCfg):
    """Configuration for :class:`SymmetricGripperAction`."""

    class_type: type = SymmetricGripperAction

    coupling_gain: float = 3.0
    """Target offset per radian a joint is away from the four joints' average."""


def symmetric_gripper_action_cfg(side: str) -> SymmetricGripperActionCfg:
    """Symmetric action for gripper_<side>_joint1-4 (joint1/2: right finger base/tip, joint3/4: left finger)."""
    return SymmetricGripperActionCfg(
        asset_name="robot", joint_names=[f"gripper_{side}_joint[1-4]"], scale=1.0, use_default_offset=False)
