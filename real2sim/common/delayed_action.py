"""Joint-position action applied late, like the real robot's arms and grippers (real2sim/replay_test/README.md).

Replaying real episodes showed the real arm joints follow their commands ~160 ms late and the real grippers ~80 ms late,
while the sim joints (implicit PD drives) lag ~50 ms; the remaining delay (arms ~110 ms, grippers ~30 ms) is added
here. DelayedJointPositionAction keeps the targets of the last delay_s seconds, one per physics step, and sends the one
from delay_s ago (the env keeps a 15 Hz action constant over its physics steps, so this is an exact delay of the
zero-order-held command, rounded to whole physics steps). Import only after the Isaac Sim app is launched.
"""
from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass


class DelayedJointPositionAction(JointPositionAction):
    cfg: "DelayedJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._steps = max(0, int(round(cfg.delay_s / env.physics_dt)))
        self._queue = None   # (steps + 1, num_envs, joints): oldest first
        self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        # The real robot's deployment (2026-11-17 reply from the robot system): the 15 Hz policy actions are linearly
        # interpolated to 100 Hz. Set interp_next (num_envs, joints, processed units) before env.step(): the physics
        # steps of that control step then move from this step's action toward interp_next. None = held (the default).
        self.interp_next = None
        self._decimation = max(1, int(env.cfg.decimation))
        self._substep = 0
        self._smooth = max(0, int(round(cfg.smooth_s / env.physics_dt)))
        self._hist = None    # (smooth, num_envs, joints): the last targets for the moving average

    def process_actions(self, actions):
        super().process_actions(actions)
        self._substep = 0

    def _target_now(self):
        cur = self.processed_actions
        if self.interp_next is not None:
            cur = cur + (self.interp_next - cur) * (self._substep / self._decimation)
        self._substep += 1
        return cur

    def apply_actions(self):
        cur = self._target_now()
        if self._smooth > 1:
            if self._hist is None:
                self._hist = cur.unsqueeze(0).repeat(self._smooth, 1, 1)
            else:
                self._hist = torch.cat([self._hist[1:], cur.unsqueeze(0)])
            if self._fresh.any():
                self._hist[:, self._fresh] = cur[self._fresh].unsqueeze(0)
            cur = self._hist.mean(0)
        if self._steps == 0:
            self._asset.set_joint_position_target(cur, joint_ids=self._joint_ids)
            return
        if self._queue is None:
            self._queue = cur.unsqueeze(0).repeat(self._steps + 1, 1, 1)
        else:
            self._queue = torch.cat([self._queue[1:], cur.unsqueeze(0)])
        if self._fresh.any():                # after a reset: no old episode's targets in the queue
            self._queue[:, self._fresh] = cur[self._fresh].unsqueeze(0)
            self._fresh[:] = False
        self._asset.set_joint_position_target(self._queue[0], joint_ids=self._joint_ids)

    def flush(self, env_ids: Sequence[int] | None = None):
        """Forget the queued targets of these envs (all if None): call after writing a new robot state outside
        env.reset() (PickCubeScene.reset), so the next targets apply at once instead of after delay_s of old ones."""
        if env_ids is None:
            self._fresh[:] = True
        else:
            self._fresh[env_ids] = True

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self.flush(env_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_s: float = 0.0
    """Seconds between an action and the joint targets it sets."""
    smooth_s: float = 0.0
    """Moving-average window (s) on the targets before the delay: the real Dynamixel arm servos' time-based profile
    (300 ms in the robot's _smooth config; physics_state_of_the_art.md section 2.3: 300 ms + 10 ms fits the real arm best)."""
