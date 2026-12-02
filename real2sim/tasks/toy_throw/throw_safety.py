"""Safety gate for scripted throws: nothing is executed or kept unless it stays inside the real robot's limits.

Limits (left arm, joints 1-7):
  position  the real robot's URDF (data_local/real_gripper_ref/armx2/0/robot.urdf, recorded with a real ROBOTIS episode)
            intersected with the sim's joint limits;
  speed     4.8 rad/s per joint (that URDF);
  torque    the actuator effort limits of our robot config (source/.../FFW_SG2.py: DY_80 61.4 N m on joints 1-2,
            DY_70 31.7 N m on joints 3-6, DP-42 5.1 N m on joint 7). The URDF's effort values are placeholders (1000).
Checks:
  check_plan(plan)  before a throw: every 15 Hz command inside the position limits minus pos_plan, and every step between
                    commands slower than vel_cmd x 4.8 rad/s. A throw that fails is not executed.
  step()            every physics step: measured positions inside the limits minus pos_meas, measured speeds below
                    vel_meas x 4.8 rad/s, torque below torque x the effort limit, and clearances: every left-arm and gripper
                    body at least `table` above the table top, the forearm / wrist / gripper bodies clear of the torso
                    (y >= torso_y wherever x <= torso_x), the two arms (links 3-7 + gripper) at least `arms` apart AND
                    never more than arms_shrink closer than at the start pose, the moving arm on its own side of the
                    robot's centre line (|y| >= midline_y), the held toy at least toy_table above the table once the
                    throw motion starts.
Torque: the sim robot has gravity switched off and its PD drives say nothing about the real servos, so the torque is
inverse dynamics on the measured motion: M(q) qdd + Coriolis/centrifugal (if PhysX provides it) + gravity on every arm
link (at its centre of mass) + the toy's weight and inertia at the wrist while it is held.
Import only after the Isaac Sim app is launched.
"""
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import torch

import isaaclab.utils.math as mu

REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
URDF = os.path.join(REPO, "data_local", "real_gripper_ref", "armx2", "0", "robot.urdf")
EFFORT = (61.4, 61.4, 31.7, 31.7, 31.7, 31.7, 5.1)   # N m, joints 1-7
VEL = 4.8                                            # rad/s
G = 9.81


@dataclass
class Margins:
    pos_plan: float = 0.05     # rad inside the limits, every planned command
    pos_meas: float = 0.02     # rad inside the limits, every measured position
    vel_cmd: float = 0.80      # x 4.8 rad/s, commanded (between 15 Hz commands)
    vel_meas: float = 0.90     # x 4.8 rad/s, measured
    torque: float = 0.70       # x effort limit, inverse dynamics
    table: float = 0.04        # m, arm / gripper body origins above the table top
    torso_x: float = 0.20      # m: forearm / wrist / gripper bodies with x <= torso_x ...
    torso_y: float = 0.08      # m: ... must stay at y >= torso_y (left arm; the torso is around y = 0)
    arms: float = 0.25         # m, the two arms (links 3-7 + gripper, upper arm down) never closer than this ...
    arms_shrink: float = 0.01  # m, ... and never more than this closer than they are at the episode's start pose
    arms_cap: float = 9.0      # m: the start-pose gap used above is at most this (right arm parked away: the home gap)
    midline_y: float = 0.05    # m, the moving arm's links 3-7 + gripper stay on its own side: |y| >= this, sign kept
    toy_table: float = 0.05    # m, the held toy's centre of mass above the table once the throw motion starts
    acc_cmd: float = 40.0      # rad/s^2, commanded joint acceleration (second difference of the 15 Hz commands)


def urdf_limits(side="l", path=URDF):
    root = ET.parse(path).getroot()
    lim = {j.get("name"): j.find("limit") for j in root.findall("joint")}
    return [(float(lim[f"arm_{side}_joint{i}"].get("lower")), float(lim[f"arm_{side}_joint{i}"].get("upper")))
            for i in range(1, 8)]


def _call(view, *names):
    for n in names:
        f = getattr(view, n, None)
        if f is not None:
            try:
                return f()
            except Exception:  # noqa: BLE001  (a getter the PhysX version does not support)
                continue
    return None


class SafetyMonitor:
    def __init__(self, robot, origins, table_z, device, side="l", margins=Margins(), toy_mass=0.08, fps=15):
        self.r, self.org, self.table, self.dev, self.m = robot, origins, table_z, device, margins
        self.fps = fps
        self.n = robot.num_instances
        self.side, other = side, ("r" if side == "l" else "l")
        self.ids = robot.find_joints([f"arm_{side}_joint{i}" for i in range(1, 8)], preserve_order=True)[0]
        sim_lim = robot.data.soft_joint_pos_limits[0, self.ids].to(device)                      # (7, 2)
        u = torch.tensor(urdf_limits(side), device=device)
        self.lo = torch.maximum(u[:, 0], sim_lim[:, 0])
        self.hi = torch.minimum(u[:, 1], sim_lim[:, 1])
        self.effort = torch.tensor(EFFORT, device=device)
        names = robot.body_names
        self.arm_bodies = [i for i, b in enumerate(names) if b.startswith(f"arm_{side}_") or b.startswith(f"gripper_{side}_")]
        distal = lambda s: [i for i, b in enumerate(names) if b.startswith(f"gripper_{s}_") or
                            any(b == f"arm_{s}_link{k}" for k in (4, 5, 6, 7))]
        self.distal = distal(side)
        limb = lambda s: [i for i, b in enumerate(names) if b.startswith(f"gripper_{s}_") or
                          any(b == f"arm_{s}_link{k}" for k in (3, 4, 5, 6, 7))]      # upper arm down: links 1-2 sit at
        self.limb, self.other = limb(side), limb(other)                                 # the shoulder, fixed to the torso
        self.wrist = robot.find_bodies(f"arm_{side}_link7")[0][0]
        self.fixed = robot.is_fixed_base
        self.jcols = list(self.ids) if self.fixed else [j + 6 for j in self.ids]
        self.mass = robot.root_physx_view.get_masses().to(device)                                # (N, B)
        coms = _call(robot.root_physx_view, "get_coms")
        self.com_local = coms[..., :3].to(device) if coms is not None else None                  # (N, B, 3) body frame
        self.toy_mass = toy_mass
        self.notes = []
        if self.com_local is None:
            self.notes.append("link centres of mass unknown: gravity at the link origins")
        print(f"[SAFETY] joint limits (URDF and sim, rad): " +
              " ".join(f"j{i + 1} {float(self.lo[i]):+.2f}..{float(self.hi[i]):+.2f}" for i in range(7)), flush=True)
        self.reset()

    # ------------------------------------------------------------------ per episode
    def reset(self):
        n, dev = self.n, self.dev
        self.qmin = torch.full((n, 7), float("inf"), device=dev)
        self.qmax = torch.full((n, 7), -float("inf"), device=dev)
        self.qd_max = torch.zeros(n, 7, device=dev)
        self.tau_ratio = torch.zeros(n, 7, device=dev)
        self.tau_max = torch.zeros(n, 7, device=dev)
        self.table_min = torch.full((n,), float("inf"), device=dev)
        self.torso_min = torch.full((n,), float("inf"), device=dev)
        self.arms_min = torch.full((n,), float("inf"), device=dev)
        self.arms_start = None                              # the arms' gap at the first step (the start pose)
        self.mid_min = torch.full((n,), float("inf"), device=dev)
        self.toy_min = torch.full((n,), float("inf"), device=dev)
        self.qd_hist, self.v_hist = [], []
        self.toy_held, self.toy_check = None, False
        self.plan_ok = torch.ones(n, dtype=torch.bool, device=dev)
        self.plan_why = [""] * n
        self.cmds = []                                      # the arm's 15 Hz commands over the whole episode

    def check_plan(self, plan, fps):
        """plan: list of (N, 7) commands at fps. Returns (N,) bool; reasons in plan_why."""
        P = torch.stack(plan)                                                  # (K, N, 7)
        m = self.m
        pos_bad = ((P < self.lo + m.pos_plan) | (P > self.hi - m.pos_plan)).any(0)            # (N, 7)
        speed = ((P[1:] - P[:-1]).abs() * fps).amax(0) if len(plan) > 1 else torch.zeros_like(P[0])
        vel_bad = speed > m.vel_cmd * VEL
        ok = ~(pos_bad.any(-1) | vel_bad.any(-1))
        for i in range(self.n):
            why = []
            if pos_bad[i].any():
                why.append("position j" + "".join(str(j + 1) for j in range(7) if pos_bad[i, j]))
            if vel_bad[i].any():
                why.append(f"speed j" + "".join(str(j + 1) for j in range(7) if vel_bad[i, j]) +
                           f" {float(speed[i].max()):.1f} rad/s")
            self.plan_why[i] = ", ".join(why)
        self.plan_ok &= ok
        return ok, speed.amax(-1)

    def log_cmd(self, q7):
        """One 15 Hz command (N, 7) of the arm, for the whole-episode speed / smoothness check."""
        self.cmds.append(q7.detach().clone())

    # ------------------------------------------------------------------ every physics step
    def _gravity_torque(self, J):
        """(N, 7) torque holding every arm link against gravity; J (N, B', 6, D) PhysX Jacobians."""
        d = self.r.data
        tau = torch.zeros(self.n, 7, device=self.dev)
        up = torch.tensor([0.0, 0.0, G], device=self.dev)
        for b in self.arm_bodies:
            jb = J[:, b - 1 if self.fixed else b][:, :, self.jcols]                            # (N, 6, 7)
            jv = jb[:, :3]
            if self.com_local is not None:
                r = mu.quat_apply(d.body_quat_w[:, b], self.com_local[:, b])                    # origin -> COM, world
                jv = jv - torch.bmm(mu.skew_symmetric_matrix(r), jb[:, 3:])
            tau += torch.bmm(jv.transpose(1, 2), (self.mass[:, b, None] * up)[..., None])[..., 0]
        return tau

    def step(self, dt, toy_com_env=None):
        d, m, dev = self.r.data, self.m, self.dev
        q, qd = d.joint_pos[:, self.ids], d.joint_vel[:, self.ids]
        self.qmin, self.qmax = torch.minimum(self.qmin, q), torch.maximum(self.qmax, q)
        self.qd_max = torch.maximum(self.qd_max, qd.abs())
        v_w = d.body_lin_vel_w[:, self.wrist]
        self.qd_hist = (self.qd_hist + [qd.clone()])[-3:]
        self.v_hist = (self.v_hist + [v_w.clone()])[-3:]
        if len(self.qd_hist) == 3:                       # central difference over two steps: less noise
            qdd = (self.qd_hist[2] - self.qd_hist[0]) / (2 * dt)
            a_w = (self.v_hist[2] - self.v_hist[0]) / (2 * dt)
            view = self.r.root_physx_view
            J = view.get_jacobians()
            tau = self._gravity_torque(J)
            M = _call(view, "get_generalized_mass_matrices", "get_mass_matrices")
            if M is not None:
                M7 = M[:, self.jcols][:, :, self.jcols]
                tau = tau + torch.bmm(M7, qdd[..., None])[..., 0]
            elif "no mass matrix" not in self.notes:
                self.notes.append("no mass matrix")
            C = _call(view, "get_coriolis_and_centrifugal_compensation_forces", "get_coriolis_and_centrifugal_forces")
            if C is not None:
                tau = tau + C[:, self.jcols]
            elif "no Coriolis terms" not in self.notes:
                self.notes.append("no Coriolis terms")
            if self.toy_held is not None and self.toy_held.any():
                jw = J[:, self.wrist - 1 if self.fixed else self.wrist][:, :3][:, :, self.jcols]
                f = self.toy_mass * (a_w + torch.tensor([0.0, 0.0, G], device=dev))
                tau = tau + torch.bmm(jw.transpose(1, 2), f[..., None])[..., 0] * self.toy_held[:, None].float()
            self.tau_max = torch.maximum(self.tau_max, tau.abs())
            self.tau_ratio = torch.maximum(self.tau_ratio, tau.abs() / self.effort)
        pos = d.body_pos_w - self.org[:, None]
        self.table_min = torch.minimum(self.table_min, pos[:, self.arm_bodies, 2].amin(-1) - self.table)
        dist = pos[:, self.distal]
        near = dist[..., 0] <= m.torso_x
        y = torch.where(near, dist[..., 1] if self.side == "l" else -dist[..., 1], torch.full_like(dist[..., 1], 9.0))
        self.torso_min = torch.minimum(self.torso_min, y.amin(-1))
        limb = pos[:, self.limb]
        gap = torch.cdist(limb, pos[:, self.other]).amin((-1, -2))
        if self.arms_start is None:
            self.arms_start = gap.clone()
        self.arms_min = torch.minimum(self.arms_min, gap)
        ly = limb[..., 1] if self.side == "l" else -limb[..., 1]
        self.mid_min = torch.minimum(self.mid_min, ly.amin(-1))
        if self.toy_check and toy_com_env is not None and self.toy_held is not None:
            z = torch.where(self.toy_held, toy_com_env[:, 2] - self.table, torch.full_like(toy_com_env[:, 2], 9.0))
            self.toy_min = torch.minimum(self.toy_min, z)

    # ------------------------------------------------------------------ verdict
    def report(self):
        """Per env: ok (bool) and the reasons; numbers for results.json."""
        m = self.m
        pos_bad = (self.qmin < self.lo + m.pos_meas) | (self.qmax > self.hi - m.pos_meas)
        vel_bad = self.qd_max > m.vel_meas * VEL
        tau_bad = self.tau_ratio > m.torque
        if len(self.cmds) >= 3:     # whole episode (pick, aim, wind-up, swing, follow-through): speed, acceleration
            C = torch.stack(self.cmds)
            cmd_v = ((C[1:] - C[:-1]).abs() * self.fps).amax((0, 2))
            cmd_a = ((C[2:] - 2 * C[1:-1] + C[:-2]).abs() * self.fps ** 2).amax((0, 2))
            cmd_lim = torch.minimum(C - self.lo, self.hi - C).amin((0, 2))
        else:
            cmd_v = cmd_a = cmd_lim = torch.full((self.n,), float('nan'), device=self.dev)
        out = []
        for i in range(self.n):
            why = []
            if float(cmd_a[i]) > m.acc_cmd:
                why.append(f"jerky: commanded acceleration {float(cmd_a[i]):.0f} rad/s^2")
            if float(cmd_lim[i]) < m.pos_meas:
                why.append(f"a command {float(cmd_lim[i]):.3f} rad from a joint limit")
            if not bool(self.plan_ok[i]):
                why.append("plan: " + self.plan_why[i])
            if pos_bad[i].any():
                why.append("position j" + "".join(str(j + 1) for j in range(7) if pos_bad[i, j]))
            if vel_bad[i].any():
                why.append(f"speed {float(self.qd_max[i].max()):.2f} rad/s")
            if tau_bad[i].any():
                j = int(self.tau_ratio[i].argmax())
                why.append(f"torque j{j + 1} {float(self.tau_max[i, j]):.1f} N m ({100 * float(self.tau_ratio[i, j]):.0f} %)")
            if float(self.table_min[i]) < m.table:
                why.append(f"arm {100 * float(self.table_min[i]):.1f} cm above the table")
            if float(self.torso_min[i]) < m.torso_y:
                why.append(f"arm at y {float(self.torso_min[i]):.2f} near the torso")
            start = min(float(self.arms_start[i]) if self.arms_start is not None else float("inf"), m.arms_cap)
            if float(self.arms_min[i]) < m.arms or float(self.arms_min[i]) < start - m.arms_shrink:
                why.append(f"arms {100 * float(self.arms_min[i]):.1f} cm apart (start pose {100 * start:.1f} cm)")
            if float(self.mid_min[i]) < m.midline_y:
                why.append(f"arm {100 * float(self.mid_min[i]):.1f} cm from the robot's centre line")
            if float(self.toy_min[i]) < m.toy_table:
                why.append(f"toy {100 * float(self.toy_min[i]):.1f} cm above the table while held")
            j = int(self.tau_ratio[i].argmax())
            out.append(dict(ok=not why, why=why, cmd_speed_all=float(cmd_v[i]), cmd_acc_all=float(cmd_a[i]),
                            cmd_limit_all=float(cmd_lim[i]),
                            qd_max=float(self.qd_max[i].max()),
                            pos_margin=float(torch.minimum(self.qmin[i] - self.lo, self.hi - self.qmax[i]).min()),
                            tau_peak_joint=j + 1, tau_peak=float(self.tau_max[i, j]),
                            tau_peak_pct=100 * float(self.tau_ratio[i, j]),
                            tau_pct_per_joint=[round(100 * float(x), 1) for x in self.tau_ratio[i]],
                            table_clear=float(self.table_min[i]), torso_y=float(self.torso_min[i]),
                            arms_apart=float(self.arms_min[i]),
                            arms_start=float(self.arms_start[i]) if self.arms_start is not None else float("nan"),
                            midline=float(self.mid_min[i]), toy_clear=float(self.toy_min[i])))
        return out
