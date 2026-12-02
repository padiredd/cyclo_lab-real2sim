"""How fast can the left hand move, and how far could the toy fly? Offline, no simulator (Pinocchio + the real URDF).

For many arm poses inside the joint limits that pass the throw gate's geometric checks (the same body origins as
throw_safety.py: links 3-7 + gripper on the robot's left side, away from the torso, above the table, the arms never
closer than at the start pose), it computes the fastest fingertip (TCP) velocity the joints can give in a set
direction with every joint at most 3.84 rad/s (0.8 x the URDF 4.8 rad/s): v_max(d) = 3.84 * sum_i |d . J_i|.
That is an upper bound for one instant: it ignores the room for the wind-up and the stop and the torque.

    docker exec cyclo_lab /isaac-sim/python.sh /workspace/cyclo_lab/real2sim/tasks/toy_throw/throw_reach.py
"""
import math
import os

import numpy as np
import pinocchio as pin

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
URDF = os.path.join(ROOT, "data_local", "real_gripper_ref", "armx2", "0", "robot.urdf")
DEMO = os.path.join(ROOT, "data_local", "sim_demos", "toy_throw_sideways", "episode_0000", "obs.npz")
SIM_STATE = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"] + [f"arm_r_joint{i + 1}" for i in range(7)]
             + ["gripper_r_joint1", "head_joint1", "head_joint2", "lift_joint", "linear_x", "linear_y", "angular_z"])
TABLE = 0.7429           # table top in the robot base frame (measured real table, toy_throw --real_sim)
TABLE_X = (0.131, 0.93)
TABLE_Y = (-0.741, 0.821)
VCAP = 0.8 * 4.8
G = 9.81
HANG = 0.06              # the toy's centre hangs this far below the fingertips' midpoint (held by the head)


def load():
    model = pin.buildModelFromUrdf(URDF)
    data = model.createData()
    q0 = pin.neutral(model)
    st = np.load(DEMO)["state"][0]
    for n, v in zip(SIM_STATE, st):
        if model.existJointName(n):
            j = model.joints[model.getJointId(n)]
            q0[j.idx_q] = v
    return model, data, q0


def main():
    model, data, q0 = load()
    arm = [model.joints[model.getJointId(f"arm_l_joint{i + 1}")].idx_q for i in range(7)]
    armv = [model.joints[model.getJointId(f"arm_l_joint{i + 1}")].idx_v for i in range(7)]
    lo = np.array([model.lowerPositionLimit[i] for i in arm]) + 0.05
    hi = np.array([model.upperPositionLimit[i] for i in arm]) - 0.05
    fid = lambda n: model.getFrameId(n)
    tips = [fid("gripper_l_rh_p12_rn_l2"), fid("gripper_l_rh_p12_rn_r2")]
    limb_l = [fid(f"arm_l_link{k}") for k in (3, 4, 5, 6, 7)] + [fid(n) for n in
              ("gripper_l_rh_p12_rn_base", "gripper_l_rh_p12_rn_r1", "gripper_l_rh_p12_rn_r2", "gripper_l_rh_p12_rn_l1",
               "gripper_l_rh_p12_rn_l2")]
    limb_r = [fid(f"arm_r_link{k}") for k in (3, 4, 5, 6, 7)] + [fid(n.replace("_l_", "_r_")) for n in
              ("gripper_l_rh_p12_rn_base", "gripper_l_rh_p12_rn_r1", "gripper_l_rh_p12_rn_r2", "gripper_l_rh_p12_rn_l1",
               "gripper_l_rh_p12_rn_l2")]
    distal = limb_l[1:]

    def fk(q):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        P = lambda ids: np.array([data.oMf[i].translation for i in ids])
        return P(tips).mean(0), P(limb_l), P(limb_r), P(distal)

    tcp0, L0, R0, _ = fk(q0)
    gap0 = np.linalg.norm(L0[:, None] - R0[None], axis=-1).min()
    print(f"start pose: TCP (fingertip midpoint) {np.round(tcp0, 3)}, arms {100 * gap0:.1f} cm apart "
          f"(sim gate: 33.1 cm; sim fingertips (0.506, 0.174, 1.03))")
    print(f"start arm joints {np.round(q0[arm], 3)}")

    def tcp_jac(q):
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        Js = [pin.getFrameJacobian(model, data, f, pin.LOCAL_WORLD_ALIGNED)[:3][:, armv] for f in tips]
        return 0.5 * (Js[0] + Js[1])

    def ok(q):
        tcp, L, R, D = fk(q)
        if tcp[2] - HANG - 0.05 < TABLE:                                   # held toy >= 5 cm above the table
            return None
        if L[:, 2].min() < TABLE + 0.04 or L[:, 1].min() < 0.05:           # above the table, own side
            return None
        if (D[:, 1][D[:, 0] <= 0.20] < 0.08).any():                         # clear of the torso
            return None
        gap = np.linalg.norm(L[:, None] - R0[None], axis=-1).min()
        if gap < max(0.25, gap0 - 0.01):                                    # arms never closer than at the start
            return None
        return tcp

    def flight(p, v):
        """Landing (x, y) of the toy's centre on the table top, from the release point p (TCP) at velocity v."""
        z0 = p[2] - HANG - (TABLE + 0.04)
        t = (v[2] + math.sqrt(v[2] ** 2 + 2 * G * z0)) / G
        return p[0] + v[0] * t, p[1] + v[1] * t

    rng = np.random.default_rng(0)
    n = 40000
    Q = lo + (hi - lo) * rng.random((n, 7))
    dirs = {}
    for az in (-45, -65, -90, -110, -135):
        for el in (20, 35, 45):
            a, e = math.radians(az), math.radians(el)
            dirs[(az, el)] = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    best = {k: (0.0, None) for k in dirs}
    far = (-9.0, None)
    kept = 0
    for q7 in Q:
        q = q0.copy()
        q[arm] = q7
        p = ok(q)
        if p is None:
            continue
        kept += 1
        J = tcp_jac(q)
        for k, d in dirs.items():
            vmax = VCAP * np.abs(d @ J).sum()
            if vmax > best[k][0]:
                best[k] = (vmax, (p, q7))
            lx, ly = flight(p, vmax * d)
            if TABLE_X[0] <= lx <= TABLE_X[1] and -ly > far[0]:
                far = (-ly, (k, vmax, p, lx, ly))
    print(f"{kept} of {n} random arm poses pass the gate's geometric checks")
    print("fastest fingertip speed per direction (azimuth: 0 = straight ahead, -90 = straight right; elevation above "
          "the table), with the landing point if thrown from that pose:")
    for (az, el), (v, pq) in best.items():
        p, q7 = pq
        lx, ly = flight(p, v * dirs[(az, el)])
        print(f"  az {az:+4d} el {el:2d}: {v:4.2f} m/s at TCP ({p[0]:.2f}, {p[1]:.2f}, {p[2] - TABLE:.2f} above the table) "
              f"-> lands ({lx:.2f}, {ly:.2f})")
    (az, el), v, p, lx, ly = far[1]
    print(f"farthest to the right while landing on the table (upper bound): y {ly:.2f} at x {lx:.2f}, "
          f"az {az} el {el}, {v:.2f} m/s from ({p[0]:.2f}, {p[1]:.2f}, {p[2] - TABLE:.2f} up)")


if __name__ == "__main__":
    main()
