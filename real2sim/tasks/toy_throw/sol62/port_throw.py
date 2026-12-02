"""Port the toy-throw collector and its dependencies (Sol copy) from Isaac Lab 2.3 to 3.0. Run once on Sol:
    python3 port_throw.py /scratch/padiredd/isaacsim62/cyclo_lab_up
Each replacement must match exactly the stated number of times, so a second run fails loudly instead of double-patching."""
import pathlib, re, sys
ROOT = pathlib.Path(sys.argv[1])

def sub(path, pairs):
    p = ROOT / path; s = p.read_text()
    for old, new, *n in pairs:
        n = n[0] if n else 1
        assert s.count(old) == n, (path, old[:70], s.count(old), n)
        s = s.replace(old, new)
    p.write_text(s)

def resub(path, pattern, repl, min_n=1):
    p = ROOT / path; s = p.read_text()
    s2, k = re.subn(pattern, repl, s)
    assert k >= min_n, (path, pattern, k)
    p.write_text(s2); return k

# ---- object configs: rotations stay (w, x, y, z) for the callers, converted where they enter an Isaac Lab 3.0 config
sub("real2sim/assets/objects/objects.py", [
    ("from isaaclab.assets import RigidObjectCfg\n", "from isaaclab.assets import RigidObjectCfg\n\nfrom real2sim.common.cameras import to_xyzw   # yaw_quat arguments are (w, x, y, z); Isaac Lab 3.0 configs take (x, y, z, w)\n"),
    ("rot=yaw_quat))", "rot=to_xyzw(yaw_quat)))", 5),
])
sub("real2sim/assets/softtoy/softtoy_assets.py", [
    ("from isaaclab.assets import DeformableObjectCfg, RigidObjectCfg\n", "from isaaclab.assets import DeformableObjectCfg, RigidObjectCfg\n\nfrom real2sim.common.cameras import to_xyzw   # yaw_quat() is (w, x, y, z); Isaac Lab 3.0 configs take (x, y, z, w)\n"),
    ("rot=yaw_quat(yaw_deg)))", "rot=to_xyzw(yaw_quat(yaw_deg))))", 2),
])
# ---- delayed joint action
sub("real2sim/common/delayed_action.py", [
    ("self._asset.set_joint_position_target(cur, joint_ids=self._joint_ids)", "self._asset.set_joint_position_target_index(target=cur, joint_ids=self._joint_ids)"),
    ("self._asset.set_joint_position_target(self._queue[0], joint_ids=self._joint_ids)", "self._asset.set_joint_position_target_index(target=self._queue[0], joint_ids=self._joint_ids)"),
])
# ---- safety monitor: PhysX view getters -> Isaac Lab 3.0 data fields (same quantities, public joint / body order)
sub("real2sim/tasks/toy_throw/throw_safety.py", [
    ("sim_lim = robot.data.soft_joint_pos_limits[0, self.ids].to(device)", "sim_lim = robot.data.soft_joint_pos_limits.torch[0, self.ids].to(device)"),
    ("self.mass = robot.root_physx_view.get_masses().to(device)", "self.mass = robot.data.body_mass.torch.to(device)"),
    ('coms = _call(robot.root_physx_view, "get_coms")', "coms = robot.data.body_com_pos_b.torch"),
    ("r = mu.quat_apply(d.body_quat_w[:, b], self.com_local[:, b])", "r = mu.quat_apply(d.body_quat_w.torch[:, b], self.com_local[:, b])"),
    ("q, qd = d.joint_pos[:, self.ids], d.joint_vel[:, self.ids]", "q, qd = d.joint_pos.torch[:, self.ids], d.joint_vel.torch[:, self.ids]"),
    ("v_w = d.body_lin_vel_w[:, self.wrist]", "v_w = d.body_lin_vel_w.torch[:, self.wrist]"),
    ("            view = self.r.root_physx_view\n            J = view.get_jacobians()\n",
     "            view = self.r.root_view\n            J = d.body_com_jacobian_w.torch    # what the PhysX view returned under Isaac Lab 2.x\n"),
    ('M = _call(view, "get_generalized_mass_matrices", "get_mass_matrices")', "M = d.mass_matrix.torch"),
    ("pos = d.body_pos_w - self.org[:, None]", "pos = d.body_pos_w.torch - self.org[:, None]"),
    ("            try:\n                return f()\n", "            try:\n                out = f()\n                return wp.to_torch(out) if isinstance(out, wp.array) else out   # Isaac Lab 3.0 views return Warp arrays\n"),
    ("import isaaclab.utils.math as mu\n", "import warp as wp\n\nimport isaaclab.utils.math as mu\n"),
])
# ---- real look: semantics helper moved into Isaac Lab
sub("real2sim/common/look_apply.py", [
    ("                        from isaacsim.core.utils.semantics import add_labels\n", "                        from isaaclab.sim.utils.semantics import add_labels\n"),
])
# ---- the collector
F = "real2sim/tasks/toy_throw/collect_throw.py"
sub(F, [
    ("            v = act.velocity_limit_sim\n            acts[name] = act.replace(velocity_limit_sim=URDF_ARM_VEL if v is None else min(v, URDF_ARM_VEL))\n"
     '            print(f"[THROW] actuator {name}: velocity limit {v} -> {acts[name].velocity_limit_sim} rad/s", flush=True)',
     "            v = act.joint_velocity_limit\n            acts[name] = act.replace(joint_velocity_limit=URDF_ARM_VEL if v is None else min(v, URDF_ARM_VEL))\n"
     '            print(f"[THROW] actuator {name}: velocity limit {v} -> {acts[name].joint_velocity_limit} rad/s", flush=True)'),
    ("    robot.set_joint_position_target(out)\n", "    robot.set_joint_position_target_index(target=out)\n"),
    ("    return torch.tensor([YAW180], device=dev).expand(N, 4) if a.deformable else toy.data.root_quat_w",
     "    return torch.tensor([to_xyzw(YAW180)], device=dev).expand(N, 4) if a.deformable else toy.data.root_quat_w"),
    ("def place(obj, xy, z, quat):\n", 'def place(obj, xy, z, quat):\n    """quat (w, x, y, z), like every hand-written rotation in this file; written to the sim as (x, y, z, w)."""\n'),
    ("    pose[:, 3:] = torch.tensor([quat], device=dev)\n", "    pose[:, 3:] = torch.tensor([to_xyzw(quat)], device=dev)\n"),
    ("    obj.write_root_pose_to_sim(pose, env_ids=ids)\n    obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=ids)",
     "    obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)\n    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids)"),
    # --trace: quaternion components are (x, y, z, w) now
    ("        dq = dq * torch.sign(dq[:, :1] + 1e-12)\n        ang = 2 * torch.acos(dq[:, 0].clamp(-1.0, 1.0))\n        axis = dq[:, 1:] / torch.sin(ang / 2).clamp(min=1e-6)[:, None]",
     "        dq = dq * torch.sign(dq[:, 3:] + 1e-12)\n        ang = 2 * torch.acos(dq[:, 3].clamp(-1.0, 1.0))\n        axis = dq[:, :3] / torch.sin(ang / 2).clamp(min=1e-6)[:, None]"),
    ("from real2sim.common.arm_ik import ArmIK                                          # noqa: E402\n",
     "from real2sim.common.arm_ik import ArmIK                                          # noqa: E402\nfrom real2sim.common.cameras import to_xyzw                                       # noqa: E402\n"),
])
k1 = resub(F, r'\.data\.output\["rgb"\](?!\.torch)', '.data.output["rgb"].torch', 4)
k2 = resub(F, r'\b(robot|toy|cube|basket)\.data\.(\w+)(?!\w)(?!\.torch)', r'\1.data.\2.torch', 20)
print("collector: camera reads", k1, "asset data reads", k2)
print("port applied")
