"""Scripted grasp for one cube, batched over envs: where to grab it and the hand path to get there.

Grasp pose (per env, from the cube's simulated pose):
  approach axis  a: tilted from vertical by a sampled angle, its horizontal part pointing along a sampled azimuth
                    (forward and toward the robot's centre, like the real demos)
  closing axis   c: the cube face axis closest to the robot's left-right direction, made orthogonal to a
  grasp point:      the finger-pad TIPS end pad_tip_below_centre below the cube centre (the pads extend PAD_REACH past
                    the fingertip frame along a), so the fingertip frame sits PAD_REACH back along a from there
Phases: REACH (start -> pre-grasp point, pregrasp_dist back along a, orientation blends in), APPROACH (-> grasp point),
CLOSE (gripper closes), HOLD, LIFT (straight up lift_height), FINAL (hold), DONE. Positions follow a smooth
ease-in/ease-out curve over each phase's duration; a motion phase waits (up to extra_s) until the hand has converged.
Import only after the Isaac Sim app is launched.
"""
import math

import torch

import isaaclab.utils.math as mu

from arm_ik import ArmIK, PAD_REACH
from collect_config import GraspConfig

PHASES = ("reach", "approach", "close", "hold", "lift", "final", "done")
REACH, APPROACH, CLOSE, HOLD, LIFT, FINAL, DONE = range(7)
MOTION_PHASES = (REACH, APPROACH, LIFT)


def smoothstep(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3 - 2 * x)


def quat_slerp(q0, q1, s):
    """(N, 4) wxyz quaternions, s (N,) in [0, 1]; shortest-arc interpolation."""
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    sin_t = torch.sin(theta).clamp(min=1e-8)
    s = s[:, None]
    lin = dot > 0.9995
    w0 = torch.where(lin, 1 - s, torch.sin((1 - s) * theta) / sin_t)
    w1 = torch.where(lin, s, torch.sin(s * theta) / sin_t)
    return mu.normalize(w0 * q0 + w1 * q1)


class GraspPlanner:
    def __init__(self, ik: ArmIK, cfg: GraspConfig, fps: int, device, generator=None):
        self.ik, self.cfg, self.device, self.gen = ik, cfg, device, generator
        n = self.n = ik.n
        self.durations = torch.tensor([max(round(d * fps), 1) for d in cfg.durations_s] + [1], device=device)
        self.extra = round(cfg.extra_s * fps)
        self.ang_tol = math.radians(cfg.ang_tol_deg)
        self.phase = torch.full((n,), DONE, dtype=torch.long, device=device)
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.goal_pos = torch.zeros(n, len(PHASES), 3, device=device)
        self.goal_quat = torch.zeros(n, 4, device=device)
        self.start_pos = torch.zeros(n, 3, device=device)
        self.start_quat = torch.zeros(n, 4, device=device)
        self.tilt_deg = torch.zeros(n, device=device)
        self.azimuth_deg = torch.zeros(n, device=device)

    # ------------------------------------------------------------------ planning
    def plan(self, cube_pos_w, cube_quat_w, table_top_w=None):
        """Sample a grasp for every env from the cube poses (N, 3) world / (N, 4) wxyz, and start the state machine.
        table_top_w (N,): table height in world coordinates, for the pad clearance rule (None = no rule)."""
        n, cfg, dev = self.n, self.cfg, self.device
        u = torch.rand(n, 2, device=dev, generator=self.gen)
        self.tilt_deg = cfg.tilt_deg[0] + u[:, 0] * (cfg.tilt_deg[1] - cfg.tilt_deg[0])
        self.azimuth_deg = cfg.azimuth_deg[0] + u[:, 1] * (cfg.azimuth_deg[1] - cfg.azimuth_deg[0])
        tilt, az = torch.deg2rad(self.tilt_deg), torch.deg2rad(self.azimuth_deg)
        a = torch.stack([tilt.sin() * az.cos(), tilt.sin() * az.sin(), -tilt.cos()], -1)   # approach axis
        m = mu.matrix_from_quat(cube_quat_w)                                              # columns = cube axes
        cands = torch.stack([m[:, :, 0], -m[:, :, 0], m[:, :, 1], -m[:, :, 1]], 1)       # (N, 4, 3)
        cands = cands - (cands * a[:, None]).sum(-1, keepdim=True) * a[:, None]
        cands = cands / cands.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ref = torch.tensor(cfg.closing_axis_world, device=dev)
        best = (cands @ ref).argmax(1)
        c = cands[torch.arange(n, device=dev), best]                                      # closing axis
        b = torch.cross(a, c, dim=-1)
        self.goal_quat = mu.quat_from_matrix(torch.stack([c, b, a], dim=-1))
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        tip = cube_pos_w - up * cfg.pad_tip_below_centre            # where the pad tips end (midpoint of the two)
        if table_top_w is not None:
            # the pads sit half the finger gap to each side along c; with a tilted approach c has a vertical part, so
            # one pad tip is (gap/2)*|c_z| lower than the midpoint. Keep that lower tip table_clearance above the table.
            pad_drop = 0.5 * self.ik.tip_gap * c[:, 2].abs()
            min_tip_z = table_top_w + cfg.table_clearance + pad_drop
            tip[:, 2] = torch.maximum(tip[:, 2], min_tip_z)
        grasp = tip - PAD_REACH * a
        self.goal_pos[:, REACH] = grasp - cfg.pregrasp_dist * a
        self.goal_pos[:, APPROACH] = grasp
        self.goal_pos[:, CLOSE] = grasp
        self.goal_pos[:, HOLD] = grasp
        self.goal_pos[:, LIFT] = grasp + up * cfg.lift_height
        self.goal_pos[:, FINAL] = self.goal_pos[:, LIFT]
        self.goal_pos[:, DONE] = self.goal_pos[:, LIFT]
        self.phase[:] = REACH
        self.t[:] = 0
        self.start_pos, self.start_quat = (x.clone() for x in self.ik.tcp_pose_w())

    # ------------------------------------------------------------------ per tick
    def targets(self):
        """TCP position (N, 3), orientation (N, 4) and gripper command (N,) to track this tick."""
        s = smoothstep(self.t.float() / self.durations[self.phase].float())
        goal = self.goal_pos[torch.arange(self.n, device=self.device), self.phase]
        pos = self.start_pos + s[:, None] * (goal - self.start_pos)
        quat = quat_slerp(self.start_quat, self.goal_quat, s)
        gripper = torch.where(self.phase >= CLOSE, torch.full((self.n,), self.cfg.gripper_close, device=self.device),
                              torch.full((self.n,), self.cfg.gripper_open, device=self.device))
        return pos, quat, gripper

    def advance(self):
        """Call after the sim step: update timers, move envs to their next phase when due."""
        self.t += 1
        pos, quat = self.ik.tcp_pose_w()
        goal = self.goal_pos[torch.arange(self.n, device=self.device), self.phase]
        converged = ((pos - goal).norm(dim=-1) < self.cfg.pos_tol) & (mu.quat_error_magnitude(quat, self.goal_quat) < self.ang_tol)
        dur = self.durations[self.phase]
        motion = torch.zeros_like(converged)
        for p in MOTION_PHASES:
            motion |= self.phase == p
        move_on = (self.phase < DONE) & (self.t >= dur) & (~motion | converged | (self.t >= dur + self.extra))
        if move_on.any():
            self.phase = torch.where(move_on, self.phase + 1, self.phase)
            self.t = torch.where(move_on, torch.zeros_like(self.t), self.t)
            self.start_pos = torch.where(move_on[:, None], pos, self.start_pos)
            self.start_quat = torch.where(move_on[:, None], quat, self.start_quat)
        return move_on
