"""The 38 mm 3-start thread as a reduced model on the bottle_cap_screw articulation (assets/lyte_assets.bottle_cap_cfg).

Why not contact threads: the can_tray SDF thread (2026-10-30) held and re-capped, but unscrewing was erratic (rise
0.4-1.5 mm/rad instead of 1.91) and slow; a policy would learn that wrong motion. Here the thread is two joint drives:

  cap_twist  stiff hold spring toward `hold`, its torque CAPPED at the turning torque T (the drive's effort limit, so
             PhysX itself clamps it every solver step: a Coulomb-like stick-slip). After every physics step `hold`
             follows the cap to within T / K (1.1 deg at 0.4 N m), so a cap the gripper lets go of stays where it was
             turned (spring-back <= T / K). Turning it either way takes T; it cannot go below 0 (seated, joint limit).
  cap_lift   the thread's axial stiffness: target = lead * angle / 2 pi (12 mm per turn, 1.91 mm per rad), so the cap
             rises exactly as a real 3-start cap does, and pulling it straight up meets 20 kN/m.
  release    once the cap has turned `release_deg` (195 deg = 6.5 mm rise: the threads let go, can_tray probe), the lift
             drive goes limp (stiffness 0) and the twist torque drops to free_torque: the cap lifts off along the axis
             (up to 60 mm, the joint's limit) and spins freely; set down, it rests on the mouth.

Use: model = ScrewModel(scene["bottle_cap"]); model.attach(env.unwrapped.scene) runs update() before every physics
substep (InteractiveScene.write_data_to_sim is called once per substep by the env); model.reset(env_ids) after the
asset is reset. model.state() -> (turn deg, rise m, released bool), all (N,).
"""
import math

import torch


class ScrewModel:
    def __init__(self, art, lead=0.012, release_deg=195.0, torque=0.40, free_torque=0.005, twist_k=20.0,
                 lift_k=2.0e4, lift_d=90.0):
        self.art, self.lead, self.release = art, lead, math.radians(release_deg)
        self.torque, self.free_torque, self.twist_k, self.lift_k, self.lift_d = torque, free_torque, twist_k, lift_k, lift_d
        self.lift_id = art.find_joints("cap_lift")[0][0]
        self.twist_id = art.find_joints("cap_twist")[0][0]
        n, dev = art.num_instances, art.device
        self.hold = torch.zeros(n, device=dev)
        self.released = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fallen = torch.zeros(n, dtype=torch.bool, device=dev)     # cap swapped for a free body: the link is retracted into the bottle
        self.retract_m = -0.09                                          # lift target of a retracted (hidden) cap link; widen the joint limit first
        self.T = torch.full((n,), torque, device=dev)
        self._ids = torch.tensor([self.lift_id, self.twist_id], device=dev)
        self.forced = None          # tests only: (N,) twist angle (rad) imposed like a hand turning the cap (see force_turn)

    # ------------------------------------------------------------------ per-episode
    def reset(self, env_ids=None, torque=None):
        """Seat the cap (lift 0, twist 0), re-engage the thread. torque: per-env turning torque (N m) or None."""
        a = self.art
        ids = torch.arange(a.num_instances, device=a.device) if env_ids is None else torch.as_tensor(env_ids, device=a.device)
        if torque is not None:
            self.T[ids] = torch.as_tensor(torque, dtype=torch.float32, device=a.device).expand(len(ids))
        else:
            self.T[ids] = self.torque
        z = torch.zeros(len(ids), 2, device=a.device)
        a.write_joint_state_to_sim(z, z, joint_ids=self._ids, env_ids=ids)
        a.set_joint_position_target(z, joint_ids=self._ids, env_ids=ids)
        self.hold[ids] = 0.0
        self.released[ids] = False
        self.fallen[ids] = False
        self._write_gains(ids, threaded=True)

    def _write_gains(self, ids, threaded):
        a, k = self.art, len(ids)
        one = lambda v: torch.full((k, 1), float(v), device=a.device)
        a.write_joint_stiffness_to_sim(one(self.lift_k if threaded else 0.0), joint_ids=[self.lift_id], env_ids=ids)
        a.write_joint_damping_to_sim(one(self.lift_d if threaded else 0.5), joint_ids=[self.lift_id], env_ids=ids)
        lim = self.T[ids, None] if threaded else one(self.free_torque)
        a.write_joint_effort_limit_to_sim(lim, joint_ids=[self.twist_id], env_ids=ids)

    # ------------------------------------------------------------------ every physics substep
    def update(self):
        a = self.art
        th = a.data.joint_pos[:, self.twist_id]
        lim = torch.where(self.released, torch.full_like(self.T, self.free_torque), self.T) / self.twist_k
        self.hold = th - (th - self.hold).clamp(min=-lim, max=lim) if self.forced is None else self.forced
        newly = (~self.released) & (th >= self.release)
        if bool(newly.any()):
            ids = newly.nonzero().squeeze(-1)
            self.released |= newly
            self._write_gains(ids, threaded=False)
        lift = torch.where(self.released, a.data.joint_pos[:, self.lift_id], (self.lead / (2 * math.pi)) * th.clamp(min=0.0))
        lift = torch.where(self.fallen, torch.full_like(lift, self.retract_m), lift)
        a.set_joint_position_target(torch.stack([lift, self.hold], -1), joint_ids=self._ids)

    def retract(self, env_ids):
        """v4 cap fall: the cap link is replaced by a free rigid body; pull the (hidden) link down into the bottle with the stiff
        lift drive so it is out of the way (the articulation has self-collision off; widen the lift limit to retract_m first)."""
        a = self.art
        ids = torch.as_tensor(env_ids, device=a.device)
        self.fallen[ids] = True
        self._write_gains(ids, threaded=True)
        one = lambda v: torch.full((len(ids), 1), float(v), device=a.device)
        a.write_joint_effort_limit_to_sim(one(self.free_torque), joint_ids=[self.twist_id], env_ids=ids)

    def attach(self, interactive_scene):
        """Run update() before every physics substep (wraps InteractiveScene.write_data_to_sim)."""
        orig = interactive_scene.write_data_to_sim

        def write_data_to_sim():
            self.update()
            orig()
        interactive_scene.write_data_to_sim = write_data_to_sim

    def force_turn(self, angle=None, torque=5.0):
        """Tests only: impose the twist angle (rad, (N,)) through the twist drive with a high torque cap (a hand turning the
        cap at a set speed); None hands the cap back to the thread model (its torque cap restored)."""
        a = self.art
        ids = torch.arange(a.num_instances, device=a.device)
        self.forced = None if angle is None else torch.as_tensor(angle, dtype=torch.float32, device=a.device).expand(a.num_instances)
        lim = torch.full((len(ids), 1), torque, device=a.device) if angle is not None else \
            torch.where(self.released, torch.full_like(self.T, self.free_torque), self.T)[:, None]
        a.write_joint_effort_limit_to_sim(lim, joint_ids=[self.twist_id], env_ids=ids)

    # ------------------------------------------------------------------ readout
    def state(self):
        a = self.art
        return (torch.rad2deg(a.data.joint_pos[:, self.twist_id]), a.data.joint_pos[:, self.lift_id].clone(),
                self.released.clone())
