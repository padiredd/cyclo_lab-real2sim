"""Per-phase trace of an object-in-tray episode: object tilt, bottom height, offset from the hand, gripper joint.
Container: /isaac-sim/python.sh data_collection/can_tray/analysis/trace_episode.py data_local/sim_demos/<set> <episode>..."""
import sys, numpy as np
PHASES = ("reach", "approach", "close", "hold", "lift", "carry", "lower", "release", "retreat", "home", "done")
for ep in sys.argv[2:]:
    d = np.load(f"{sys.argv[1]}/episode_{int(ep):04d}/obs.npz")
    pose = d["obj_pose"] if "obj_pose" in d else d["can_pose"]
    q = pose[:, 3:]; w, x, y, z = q.T
    up_z = 1 - 2 * (x * x + y * y); tilt = np.degrees(np.arccos(np.clip(up_z, -1, 1)))
    bottom = pose[:, 2] - 0.7256
    rel = np.linalg.norm(pose[:, :3] - d["tcp_pose"][:, :3], axis=1)
    grip = d["state"][:, 7]
    print(f"episode {ep}: phase  first_tick  tilt(deg) start->end  bottom(m) start->end  obj-TCP dist  gripper")
    for p in np.unique(d["phase"]):
        idx = np.where(d["phase"] == p)[0]; a, b = idx[0], idx[-1]
        print(f"   {PHASES[p]:8s} {a:4d}   {tilt[a]:6.1f} -> {tilt[b]:6.1f}   {bottom[a]:+.3f} -> {bottom[b]:+.3f}   {rel[a]:.3f} -> {rel[b]:.3f}   {grip[a]:.2f} -> {grip[b]:.2f}")
