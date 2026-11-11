"""Scripted object-in-tray motion for the left arm (cup or can), batched over envs: the block's grasp, carry, release.

Grasp (per env, as the block planner): approach axis a tilted from vertical by a sampled angle toward a sampled azimuth;
closing axis c horizontal and across a (the object is round, so any c around it works; the one pointing toward the
robot's left keeps the wrist as for the block); the finger-pad tips end pad_tip_height above the object's bottom.
The hand keeps that orientation until the object is lifted, then turns just enough to stand it upright. Phases:
  REACH    start -> pre-grasp (pregrasp_dist back along a), orientation blends in
  APPROACH -> grasp point;  CLOSE gripper closes;  HOLD
  LIFT     straight up until the object's bottom is lift_height above the table (clear of the 5 cm rim)
  CARRY    to above the drop point, turning the hand so the object stands upright again (straighten(): closing the
           fingers rocks a can 5-25 deg about the line between the pads, and a can released at > ~24 deg falls over)
  LOWER    down until the object's bottom is release_height above the table;  RELEASE gripper opens, it drops in
  RETREAT  straight up retreat_height;  HOME back to the start hand pose;  DONE
Positions follow a smooth ease-in/ease-out curve over each phase; motion phases wait (up to extra_s) for the hand to
converge, as in ../grasp_planner.py. Import only after the Isaac Sim app is launched.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import math
import sys

import torch

import isaaclab.utils.math as mu

from real2sim.common.arm_ik import ArmIK, PAD_REACH                     # noqa: E402
from real2sim.common.grasp_planner import quat_slerp, smoothstep        # noqa: E402

PHASES = ("reach", "approach", "close", "hold", "lift", "carry", "lower", "release", "retreat", "home", "done")
REACH, APPROACH, CLOSE, HOLD, LIFT, CARRY, LOWER, RELEASE, RETREAT, HOME, DONE = range(len(PHASES))
MOTION_PHASES = (REACH, APPROACH, LIFT, CARRY, LOWER)
GRIPPING = (CLOSE, HOLD, LIFT, CARRY, LOWER)


class CanPlacePlanner:
    def __init__(self, ik: ArmIK, cfg, obj, fps, device, generator=None):
        """cfg: can_tray_config.GraspConfig; obj: can_tray_config.ObjectConfig."""
        self.ik, self.cfg, self.obj, self.fps, self.device, self.gen = ik, cfg, obj, fps, device, generator
        n = self.n = ik.n
        self.durations = torch.tensor([round(d * fps) for d in cfg.durations_s] + [1], device=device).clamp(min=1)
        self.extra = round(cfg.extra_s * fps)
        self.ang_tol = math.radians(cfg.ang_tol_deg)
        self.phase = torch.full((n,), DONE, dtype=torch.long, device=device)
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.goal_pos = torch.zeros(n, len(PHASES), 3, device=device)
        self.goal_quat = torch.zeros(n, len(PHASES), 4, device=device)
        self.start_pos = torch.zeros(n, 3, device=device)
        self.start_quat = torch.zeros(n, 4, device=device)
        self.tilt_deg = torch.zeros(n, device=device)
        self.azimuth_deg = torch.zeros(n, device=device)
        self.grip_tilt_deg = torch.zeros(n, device=device)   # how far the object leaned in the grip (straighten())

    def plan(self, obj_pos_w, drop_xy_w):
        """obj_pos_w (N, 3): the object's bottom centre (world); drop_xy_w (N, 2): where it goes down (world)."""
        n, cfg, obj, dev = self.n, self.cfg, self.obj, self.device
        u = torch.rand(n, 2, device=dev, generator=self.gen)
        self.tilt_deg = cfg.tilt_deg[0] + u[:, 0] * (cfg.tilt_deg[1] - cfg.tilt_deg[0])
        self.azimuth_deg = cfg.azimuth_deg[0] + u[:, 1] * (cfg.azimuth_deg[1] - cfg.azimuth_deg[0])
        tilt, az = torch.deg2rad(self.tilt_deg), torch.deg2rad(self.azimuth_deg)
        a = torch.stack([tilt.sin() * az.cos(), tilt.sin() * az.sin(), -tilt.cos()], -1)       # approach axis
        c = torch.stack([-az.sin(), az.cos(), torch.zeros_like(az)], -1)                        # closing axis (+y side)
        grasp_quat = mu.quat_from_matrix(torch.stack([c, torch.cross(a, c, dim=-1), a], dim=-1))
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        tip = obj_pos_w + up * obj.pad_tip_height                                             # pad-tip midpoint
        grasp = tip - PAD_REACH * a
        shift = torch.cat([drop_xy_w - obj_pos_w[:, :2], torch.zeros(n, 1, device=dev)], -1)  # start spot -> drop point
        g = self.goal_pos
        g[:, REACH] = grasp - cfg.pregrasp_dist * a
        g[:, APPROACH] = g[:, CLOSE] = g[:, HOLD] = grasp
        g[:, LIFT] = grasp + up * obj.lift_height
        g[:, CARRY] = g[:, LIFT] + shift                       # until straighten() replans CARRY..RETREAT
        g[:, LOWER] = g[:, RELEASE] = grasp + shift + up * obj.release_height
        g[:, RETREAT] = g[:, LOWER] + up * cfg.retreat_height
        self.start_pos, self.start_quat = (x.clone() for x in self.ik.tcp_pose_w())
        g[:, HOME] = g[:, DONE] = self.start_pos
        self.goal_quat[:] = grasp_quat[:, None]
        self.goal_quat[:, HOME] = self.goal_quat[:, DONE] = self.start_quat
        self.phase[:] = REACH
        self.t[:] = 0

    def straighten(self, mask, obj_pos_w, obj_quat_w, drop_xy_w, table_top_w, apply=True):
        """For the envs in mask, just as they start LIFT (the object is in the hand): replan CARRY..RETREAT so the hand
        turns the object upright about its centre, brings its bottom centre over drop_xy_w (N, 2) lift_height above the
        table, lowers it to release_height and backs off. obj_pos_w/quat_w: the object's root (bottom centre) pose now.
        apply=False only records how far the object leans (grip_tilt_deg) and keeps the planned orientation."""
        cfg, obj, dev = self.cfg, self.obj, self.device
        z = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(self.n, 3)
        u = mu.quat_apply(obj_quat_w, z)                                     # object axis now
        axis = torch.cross(u, z, dim=-1)
        sin, cos = axis.norm(dim=-1), (u * z).sum(-1)
        angle = torch.atan2(sin, cos)
        self.grip_tilt_deg = torch.where(mask, torch.rad2deg(angle), self.grip_tilt_deg)
        if not apply:
            return
        axis = torch.where(sin[:, None] > 1e-6, axis / sin.clamp(min=1e-6)[:, None], torch.tensor([1.0, 0, 0], device=dev))
        turn = mu.quat_from_angle_axis(angle, axis)                          # takes the object axis to vertical
        tcp_pos, tcp_quat = self.ik.tcp_pose_w()
        centre = obj_pos_w + u * obj.height / 2                              # the turn pivots about the object centre
        rel = mu.quat_apply(turn, tcp_pos - centre)                          # TCP from the upright object's centre
        quat = mu.quat_mul(turn, tcp_quat)
        level = lambda h: torch.cat([drop_xy_w, (table_top_w + h + obj.height / 2)[:, None]], -1) + rel
        g = self.goal_pos
        upd = {CARRY: level(torch.full_like(table_top_w, obj.lift_height)),
               LOWER: level(torch.full_like(table_top_w, obj.release_height))}
        upd[RELEASE] = upd[LOWER]
        upd[RETREAT] = upd[LOWER] + z * cfg.retreat_height
        for p, v in upd.items():
            g[:, p] = torch.where(mask[:, None], v, g[:, p])
            self.goal_quat[:, p] = torch.where(mask[:, None], quat, self.goal_quat[:, p])

    def targets(self):
        """TCP position (N, 3), orientation (N, 4) and gripper command (N,) to track this tick."""
        rows = torch.arange(self.n, device=self.device)
        s = smoothstep(self.t.float() / self.durations[self.phase].float())
        pos = self.start_pos + s[:, None] * (self.goal_pos[rows, self.phase] - self.start_pos)
        quat = quat_slerp(self.start_quat, self.goal_quat[rows, self.phase], s)
        gripping = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        for p in GRIPPING:
            gripping |= self.phase == p
        grip = torch.where(gripping, torch.full((self.n,), self.cfg.gripper_close, device=self.device),
                           torch.full((self.n,), self.obj.gripper_open, device=self.device))
        return pos, quat, grip

    def advance(self):
        """Call after the sim step: update timers, move envs to their next phase when due."""
        rows = torch.arange(self.n, device=self.device)
        self.t += 1
        pos, quat = self.ik.tcp_pose_w()
        converged = (((pos - self.goal_pos[rows, self.phase]).norm(dim=-1) < self.cfg.pos_tol)
                     & (mu.quat_error_magnitude(quat, self.goal_quat[rows, self.phase]) < self.ang_tol))
        motion = torch.zeros_like(converged)
        for p in MOTION_PHASES:
            motion |= self.phase == p
        dur = self.durations[self.phase]
        move_on = (self.phase < DONE) & (self.t >= dur) & (~motion | converged | (self.t >= dur + self.extra))
        if move_on.any():
            self.phase = torch.where(move_on, self.phase + 1, self.phase)
            self.t = torch.where(move_on, torch.zeros_like(self.t), self.t)
            self.start_pos = torch.where(move_on[:, None], pos, self.start_pos)
            self.start_quat = torch.where(move_on[:, None], quat, self.start_quat)
