"""The real gripper's hold: once the closing finger stalls on an object it cannot be pushed open again.

The real gripper (ROBOTIS RH-P12-RN(A)) is a current-limited Dynamixel behind a 1181:1 gear. In the real recordings the
current sits at its 661 mA limit during every hold and the finger joint stays within one encoder tick (1.5 mrad)
through lift and carry in 21 of 23 block / cup holds; on the soft rod it only creeps further closed
(research_notes/Real to sim policy evaluation alignment/physics_state_of_the_art.md, section 2.3). The sim gripper is a
PD drive with an effort limit: any load larger than that limit opens it.

GripperLock models the gear: when a finger joint 1 has been commanded further closed than it is, and has not moved for
stall_s, its opening-side joint limit is moved to where it stands (less a backlash of one encoder tick), so the finger
can still close further under the drive's effort limit but no load can open it. When the command opens the gripper
past the lock, the original limit comes back. The other finger joints follow joint 1 through the USD's mimic joints.

    lock = GripperLock(robot, physics_dt)      # after the scene is built
    ... each physics step, after the joint targets are set:  lock.update()
    ... after a reset / a state write:                        lock.reset(env_ids)

Import only after the Isaac Sim app is launched.
"""
import torch


class GripperLock:
    def __init__(self, robot, physics_dt, joint_names=("gripper_l_joint1", "gripper_r_joint1"), stall_s=0.03,
                 v_stall=0.05, push=0.05, release=0.03, backlash=0.0015, q_min=0.05):
        """stall_s: how long the finger must stand still while commanded closed; v_stall (rad/s): "still";
        push (rad): how far beyond the finger the command must be; release (rad): how far the command must open past
        the lock to free it; backlash (rad): the opening allowed once locked; q_min: never lock a (nearly) open gripper."""
        self.robot = robot
        self.ids = robot.find_joints(list(joint_names), preserve_order=True)[0]
        self.n_stall = max(1, int(round(stall_s / physics_dt)))
        self.v_stall, self.push, self.release, self.backlash, self.q_min = v_stall, push, release, backlash, q_min
        self.limits0 = robot.data.joint_pos_limits[:, self.ids].clone()          # (N, J, 2)
        n, j = self.limits0.shape[:2]
        dev = self.limits0.device
        self.locked = torch.zeros(n, j, dtype=torch.bool, device=dev)
        self.lock_q = torch.zeros(n, j, device=dev)
        self.still = torch.zeros(n, j, dtype=torch.long, device=dev)
        self.events = 0                                                          # lock + release count (diagnostics)

    def _write(self):
        lim = self.limits0.clone()
        lim[..., 0] = torch.where(self.locked, self.lock_q, self.limits0[..., 0])
        default = self.robot.data.default_joint_pos[:, self.ids].clone()       # the write clamps the defaults: keep them
        self.robot.write_joint_position_limit_to_sim(lim, joint_ids=self.ids, warn_limit_violation=False)
        self.robot.data.default_joint_pos[:, self.ids] = default

    def update(self):
        d = self.robot.data
        q, v, tgt = d.joint_pos[:, self.ids], d.joint_vel[:, self.ids], d.joint_pos_target[:, self.ids]
        pushing = (tgt - q > self.push) & (v.abs() < self.v_stall) & (q > self.q_min)
        self.still = torch.where(pushing & ~self.locked, self.still + 1, torch.zeros_like(self.still))
        new = self.still >= self.n_stall
        free = self.locked & (tgt < self.lock_q - self.release)
        if new.any() or free.any():
            self.lock_q = torch.where(new, q - self.backlash, self.lock_q)
            self.locked = (self.locked | new) & ~free
            self.still[new] = 0
            self.events += int(new.sum() + free.sum())
            self._write()

    def reset(self, env_ids=None):
        """Release every lock of these envs (all if None)."""
        idx = slice(None) if env_ids is None else env_ids
        if self.locked[idx].any():
            self.locked[idx] = False
            self._write()
        self.still[idx] = 0
