"""Differential inverse kinematics for one FFW arm, batched over envs.

The planner thinks in hand space: where the fingertips should be. The robot is driven by joint position targets.
ArmIK is the bridge. Every control tick it takes the desired fingertip (TCP) pose and returns joint targets that move
the arm one bounded step toward it, using the Jacobian the physics engine provides for the wrist link.

Frames
  TCP (tool centre point): the midpoint between the two fingertip links (gripper_<side>_rh_p12_rn_l2 / _r2), measured
  once at the start pose and kept as a fixed offset in the wrist link (arm_<side>_link7) frame. Axes: x = closing axis
  (left pad -> right pad), z = approach axis (wrist -> fingertips), y = z cross x. Note: the finger pads extend
  PAD_REACH m past this point along z, so a grasp target must leave room for them.

Solver (per tick)
  1. desired TCP pose -> desired wrist-link pose (fixed offset), both expressed in the robot base frame
  2. pose error e (6) = position error, orientation error as axis-angle
  3. damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 e, over the ACTIVE joints only (joint3 is locked,
     as it never moves in the real demonstrations)
  4. null-space posture term: dq += (I - J^+ J) k (q_rest - q), a gentle pull toward the start posture in the
     directions that do not move the hand; keeps the elbow from wandering and away from joint limits
  5. per-joint step limit, then joint limits: a joint that would cross its limit is pinned at the limit and the
     residual error is re-solved with the remaining joints (one pass). Without this the arm stalls against
     arm_l_joint2's 0 rad limit and drifts sideways.
Import only after the Isaac Sim app is launched.
"""
import os

import torch

import isaaclab.utils.math as mu

PAD_REACH = 0.040  # m, finger pad extent past the fingertip-link origins along the approach axis (measured in sim)
PAD_SPAN = (-0.015, 0.040)  # m, pad extent along the approach axis relative to the TCP (measured in sim)


class ArmIK:
    def __init__(self, robot, side, device, locked_joints=("joint3",), max_joint_step=0.05, damping=0.05,
                 posture_gain=0.1, rest_q=None):
        """robot: Isaac Lab Articulation; side: "l" or "r"; max_joint_step: rad per tick (0.05 at 15 Hz = 0.75 rad/s);
        damping: DLS lambda; posture_gain: null-space pull per tick; rest_q: (7,) posture to pull toward (default:
        the robot's default joint positions, i.e. the yaml start)."""
        self.robot, self.side, self.device = robot, side, device
        self.n = robot.num_instances
        self.joint_names = [f"arm_{side}_joint{i + 1}" for i in range(7)]
        self.joint_ids = robot.find_joints(self.joint_names, preserve_order=True)[0]
        self.body_id = robot.find_bodies(f"arm_{side}_link7")[0][0]
        # FFW_SG2's USD names the two fingers the other way round from FFW_BG2's (same geometry, mirrored). Keep BG2's
        # physical order so the TCP frame (closing axis = first -> second finger), and with it every grasp orientation
        # and wrist joint motion, is the same on both robots; with the names taken literally the SG2 TCP frame is turned
        # 180 deg about the approach axis and the IK rolls arm joint5 by ~pi to grasp.
        tips = ("r2", "l2") if "SG2" in os.path.basename(robot.cfg.spawn.usd_path) else ("l2", "r2")
        self.tip_ids = robot.find_bodies([f"gripper_{side}_rh_p12_rn_{t}" for t in tips], preserve_order=True)[0]
        # PhysX Jacobian indexing: a fixed-base articulation has no root entry (body index shifts by one) and no
        # 6 base DoFs in the joint columns.
        fixed = robot.is_fixed_base
        self.jac_body = self.body_id - 1 if fixed else self.body_id
        self.jac_joints = list(self.joint_ids) if fixed else [j + 6 for j in self.joint_ids]
        self.active = torch.tensor([not any(n.endswith(l) for l in locked_joints) for n in self.joint_names],
                                   device=device)
        self.limits = robot.data.soft_joint_pos_limits[:, self.joint_ids]  # (N, 7, 2)
        self.max_joint_step, self.damping, self.posture_gain = max_joint_step, damping, posture_gain
        self.rest_q = robot.data.default_joint_pos[:, self.joint_ids].clone() if rest_q is None else rest_q.expand(self.n, 7)
        self.offset_pos, self.offset_quat, self.tip_gap = self._calibrate_tcp()

    # ------------------------------------------------------------------ TCP frame
    def _calibrate_tcp(self):
        """TCP offset (pos, quat wxyz) in the wrist-link frame, from env 0 at the current gripper opening."""
        d = self.robot.data
        p7, q7 = d.body_pos_w[0:1, self.body_id], d.body_quat_w[0:1, self.body_id]
        tips = d.body_pos_w[0, self.tip_ids]  # (2, 3) world: left pad link, right pad link
        p_l, _ = mu.subtract_frame_transforms(p7, q7, tips[0:1])
        p_r, _ = mu.subtract_frame_transforms(p7, q7, tips[1:2])
        p_l, p_r = p_l[0], p_r[0]
        x = mu.normalize(p_r - p_l)                      # closing axis
        mid = 0.5 * (p_l + p_r)
        z = mu.normalize(mid - (mid @ x) * x)            # approach axis: wrist -> fingertips, orthogonal to x
        y = torch.cross(z, x, dim=0)
        quat = mu.quat_from_matrix(torch.stack([x, y, z], dim=1)[None])[0]
        return mid, quat, float(torch.linalg.norm(p_r - p_l))

    def tcp_pose_w(self):
        """(N, 3) position and (N, 4) orientation of the TCP in the world frame."""
        d = self.robot.data
        return mu.combine_frame_transforms(d.body_pos_w[:, self.body_id], d.body_quat_w[:, self.body_id],
                                           self.offset_pos.expand(self.n, 3), self.offset_quat.expand(self.n, 4))

    def wrist_from_tcp(self, tcp_pos, tcp_quat):
        """Wrist-link pose that puts the TCP at the given world pose."""
        q7 = mu.quat_mul(tcp_quat, mu.quat_inv(self.offset_quat.expand(self.n, 4)))
        p7 = tcp_pos - mu.quat_apply(q7, self.offset_pos.expand(self.n, 3))
        return p7, q7

    def q(self):
        """(N, 7) current arm joint positions."""
        return self.robot.data.joint_pos[:, self.joint_ids]

    # ------------------------------------------------------------------ solver
    def _jacobian_b(self):
        """(N, 6, 7) wrist-link geometric Jacobian in the robot base frame."""
        d = self.robot.data
        jac = self.robot.root_physx_view.get_jacobians()[:, self.jac_body][:, :, self.jac_joints]
        base_rot = mu.matrix_from_quat(mu.quat_inv(d.root_quat_w))
        return torch.cat([torch.bmm(base_rot, jac[:, :3]), torch.bmm(base_rot, jac[:, 3:])], 1)

    def _dls(self, jac, err):
        """Damped least squares: (N, k) joint step for the (N, 6, k) Jacobian and (N, 6) error."""
        k = jac.shape[-1]
        jjt = torch.bmm(jac, jac.transpose(1, 2)) + (self.damping ** 2) * torch.eye(6, device=self.device)
        return torch.bmm(jac.transpose(1, 2), torch.linalg.solve(jjt, err[..., None]))[..., 0], k

    def step(self, tcp_pos_des, tcp_quat_des):
        """(N, 7) joint targets that move one bounded step toward the desired TCP pose (world frame)."""
        d = self.robot.data
        q = self.q()
        # 1. desired and current wrist pose in the base frame
        p7_des, q7_des = self.wrist_from_tcp(tcp_pos_des, tcp_quat_des)
        p7_des_b, q7_des_b = mu.subtract_frame_transforms(d.root_pos_w, d.root_quat_w, p7_des, q7_des)
        p7_b, q7_b = mu.subtract_frame_transforms(d.root_pos_w, d.root_quat_w, d.body_pos_w[:, self.body_id],
                                                  d.body_quat_w[:, self.body_id])
        # 2. pose error
        pos_err, rot_err = mu.compute_pose_error(p7_b, q7_b, p7_des_b, q7_des_b, rot_error_type="axis_angle")
        err = torch.cat([pos_err, rot_err], -1)
        # 3. DLS over the active joints
        jac_full = self._jacobian_b()
        active = self.active.clone()
        dq = torch.zeros_like(q)
        jac = jac_full[:, :, active]
        dq_a, _ = self._dls(jac, err)
        # 4. null-space posture pull
        jjt = torch.bmm(jac, jac.transpose(1, 2)) + (self.damping ** 2) * torch.eye(6, device=self.device)
        pinv = torch.bmm(jac.transpose(1, 2), torch.linalg.inv(jjt))                      # (N, k, 6)
        null = torch.eye(int(active.sum()), device=self.device) - torch.bmm(pinv, jac)     # (N, k, k)
        posture = self.posture_gain * (self.rest_q - q)[:, active]
        dq_a = dq_a + torch.bmm(null, posture[..., None])[..., 0]
        dq[:, active] = dq_a
        # 5. step limit, then joint limits with one re-solve for pinned joints
        dq = dq.clamp(-self.max_joint_step, self.max_joint_step)
        lo, hi = self.limits[..., 0], self.limits[..., 1]
        q_new = (q + dq).clamp(lo, hi)
        pinned = ((q_new <= lo) | (q_new >= hi)) & active
        if pinned.any():
            dq_pinned = q_new - q                                   # what the pinned joints actually move
            residual = err - torch.bmm(jac_full, (dq_pinned * pinned)[..., None])[..., 0]
            for i in range(self.n):                                 # per env: different joints may be pinned
                free = active & ~pinned[i]
                if not pinned[i].any() or free.sum() == 0:
                    continue
                dq_f, _ = self._dls(jac_full[i:i + 1][:, :, free], residual[i:i + 1])
                dq_f = dq_f[0].clamp(-self.max_joint_step, self.max_joint_step)
                q_new[i, free] = (q[i, free] + dq_f).clamp(lo[i, free], hi[i, free])
        return q_new
