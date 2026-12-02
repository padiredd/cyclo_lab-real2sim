"""Make the Isaac Sim 5.1 / Isaac Lab 2.3 yellow-block collector on the lab server: run the Sol generator
(throw_objects/make_collect_throw_yb.py, written for the Isaac Lab 3.0 port) on the LOCAL collect_throw.py, with its
new code translated back to the 2.3 API:
  - Isaac Lab 3.0 data accessors `.torch` -> plain tensors (a sub() falls back to the text without `.torch`);
  - write_root_pose_to_sim_index / write_root_velocity_to_sim_index -> write_root_pose_to_sim / write_root_velocity_to_sim;
  - yaw quaternions (x, y, z, w) -> (w, x, y, z);
  - the common/scene.py patch is skipped (it only matters for --no_right_cam, which the local evals do not use).
Writes real2sim/tasks/toy_throw/collect_throw_yb.py in the local repo (a new file; collect_throw.py is not touched).

    python3 make_collect_throw_yb51.py /mount/scratch4/prabhath/cyclo_lab
"""
import pathlib
import sys

ROOT = sys.argv[1]
gen = (pathlib.Path(__file__).resolve().parents[1] / "throw_objects" / "make_collect_throw_yb.py").read_text()
gen = gen.split("# ---- scene.py:")[0] + 'print("ok (5.1)")\n'


def rep(old, new):
    global gen
    assert gen.count(old) == 1, old[:80]
    gen = gen.replace(old, new)


rep('''def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:90], s.count(old), n)
    s = s.replace(old, new)''',
    '''def sub(old, new, n=1):
    global s
    if s.count(old) != n and s.count(old.replace(".torch", "")) == n:     # the 2.3 text has no .torch accessors
        old, new = old.replace(".torch", ""), new.replace(".torch", "")
    assert s.count(old) == n, (old[:90], s.count(old), n)
    s = s.replace(old, new)''')
rep('''    """(N,) yaw in deg -> (N, 4) quaternions (x, y, z, w) about world z."""
    h = torch.deg2rad(deg.to(dev).float()) / 2
    return torch.stack([torch.zeros_like(h), torch.zeros_like(h), torch.sin(h), torch.cos(h)], -1)''',
    '''    """(N,) yaw in deg -> (N, 4) quaternions (w, x, y, z) about world z (Isaac Lab 2.3 order)."""
    h = torch.deg2rad(deg.to(dev).float()) / 2
    return torch.stack([torch.cos(h), torch.zeros_like(h), torch.zeros_like(h), torch.sin(h)], -1)''')
rep('''    obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids)''',
    '''    obj.write_root_pose_to_sim(pose, env_ids=ids)
    obj.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=ids)''')
sys.argv = ["make_collect_throw_yb.py", ROOT]
exec(compile(gen, "make_collect_throw_yb51", "exec"), {"__name__": "__main__"})
