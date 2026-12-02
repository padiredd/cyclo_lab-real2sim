"""Real replay vs sim: the hand's state (toy centre position / velocity) through the release, from the measured joints.

For each real run of toy_throw_natural_timing5 folder 0 (data_local/real_replays/toy_throw_natural_20261120, CSVs from
the robot capture page), and for the sim episode it came from, print every 50 ms from the gripper open command: hand
(toy centre) speed, elevation, and where a toy released then would come down (ballistic, toy centre to table + 5 cm).
Run in the container: /isaac-sim/python.sh real2sim/tasks/toy_throw/real_check/release_ballistics.py
"""
import os, sys, numpy as np
sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import throw_opt as T

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
REAL = os.path.join(ROOT, "data_local", "real_replays", "toy_throw_natural_20261120")
SIM = os.path.join(ROOT, "data_local", "sim_demos", "toy_throw_natural", "episode_0000", "obs.npz")
arm = T.Arm()
G = 9.81


def land(p, v, h=0.05):
    """ballistic: where the toy centre comes down to table + h."""
    z0 = p[2] - (T.TABLE + h)
    a, b, c = 0.5 * G, -v[2], -z0
    tf = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return p[0] + v[0] * tf, p[1] + v[1] * tf, tf


def hand(q, qd):
    st = arm.state(q, qd)
    z = st["R"][:, 2]
    com = st["tcp"] + T.COM_OFF * z
    v = st["v_tcp"] + np.cross(st["w"], T.COM_OFF * z)
    return com, v


def report(name, t, Q, t_open, marks=()):
    Qd = np.gradient(Q, t, axis=0)
    spd = []
    for k in range(len(t)):
        if t_open - 0.3 <= t[k] <= t_open + 0.7:
            com, v = hand(Q[k], Qd[k])
            spd.append((t[k], com, v))
    tt = np.array([s[0] for s in spd]); sp = np.array([np.linalg.norm(s[2]) for s in spd])
    print(f"== {name}: hand top speed {sp.max():.2f} m/s at {1000 * (tt[sp.argmax()] - t_open):+.0f} ms from the open command")
    for dt_ms in list(range(0, 551, 50)) + list(marks):
        k = int(np.argmin(np.abs(tt - (t_open + dt_ms / 1000))))
        _, com, v = spd[k]
        lx, ly, tf = land(com, v)
        el = np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2])))
        tag = " <- seen leaving (wrist cam + 30 ms)" if dt_ms in marks else ""
        print(f"   {dt_ms:+4d} ms: toy centre ({com[0]:.2f}, {com[1]:+.2f}, {com[2] - T.TABLE:.2f} up), "
              f"{np.linalg.norm(v):.2f} m/s, {el:+4.0f} deg, heading {np.degrees(np.arctan2(v[1], v[0])):+5.0f} deg "
              f"-> ballistic landing ({lx:.2f}, {ly:+.2f}){tag}")


# real runs: open command = first command sample below the hold; release seen in the wrist camera, +30 ms to the
# /joint_states clock (the wrist images lead /joint_states by 10-45 ms)
SEEN = {1: 400, 2: 355, 3: 285}
for run in (1, 2, 3):
    c = np.genfromtxt(os.path.join(REAL, f"run{run}_command.csv"), delimiter=",", names=True)
    m = np.genfromtxt(os.path.join(REAL, f"run{run}_measured.csv"), delimiter=",", names=True)
    g = c["gripper_l_joint1"]
    t_open = c["t_s"][np.where(np.diff(g) < -0.05)[0][0] + 1]
    Q = np.stack([m[f"arm_l_joint{j}_pos"] for j in range(1, 8)], 1)
    report(f"real run {run} (measured joints)", m["t_s"], Q, t_open, marks=(SEEN[run] + 30,))
    if run == 1:
        Qc = np.stack([c[f"arm_l_joint{j}"] for j in range(1, 8)], 1)
        report("commands (run 1)", c["t_s"], Qc, t_open)
s = np.load(SIM)
ts = s["timestamp"].astype(float) - float(s["timestamp"][0])
t100 = np.arange(0, ts[-1], 0.01)
Qs = np.stack([np.interp(t100, ts, s["state"][:, j]) for j in range(7)], 1)
ga = s["action"][:, 7]
k = np.where(np.diff(ga) < -0.05)[0][0] + 1
report("sim episode (delay model, state 15 Hz -> 100 Hz)", t100, Qs, ts[k - 1])
