"""Cup-to-basket handover as a scripted MOTION PLANNER (2026-11-02; user: "write it directly using a motion planner, let the
CaP code be there too": programs/cup_handover_v2.py stays as the code-as-policy version of the same task).

An explicit phase table, batched over envs like grasp_planner.GraspPlanner: every env walks the same sequence of phases;
on ENTERING a phase the planner computes that phase's goal TCP poses and gripper commands for both arms from the
measured state (cup, basket, hands); during the phase each moving TCP follows an ease-in/ease-out path (orientation
slerped) to its goal and the phase waits up to extra_s for convergence; a phase may hold still after the motion; a few
phases end with a check that branches (retry the pinch once, repeat the closed-loop centring / lowering, or fail).
Geometry (rim pinch, side grasp, upright/place orientation, hand<-cup transform) = cap.skills, so both versions put the
hands in the same places. Lessons built in (README change log): fingers pre-closed for the rim pinch; firm close executed
(collector --grip_exec_l) but 1.14 recorded; right close 0.60 near the cup bottom; every check = "does the cup move with
the hand" (finger joints cannot tell); the cup placed with the right hand BEHIND it pointing forward (the real release;
otherwise out of reach); closed-loop lowering; the open hand slides back out of the cup before lifting.

Interface = cap.scheduler.CapScheduler's (start / targets / advance / done / active / tags / info / grip_open), so
collect_cup_basket.py --planner swaps it in. Import after the Isaac app is launched (torch).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import math

import numpy as np
import torch

from real2sim.common.cap.skills import TAGS, CapAPI, GraspRules, pad_advance, quat_from_axis_angle, quat_mul, quat_slerp, smoothstep

TAG_IDX = {t: i for i, t in enumerate(TAGS)}

# ---------------------------------------------------------------------------------------------------- task numbers
CUP_H, RIM_R, WALL = 0.1397, 0.0445, 0.012
PINCH_SIDE_DEG = 180.0
HAND_L, HAND_L_APPROACH = (0.50, 0.09, 0.33), (0.07, -0.86, -0.51)        # real handover (analysis/real_key_poses.json)
R_PRE, R_PRE_APPROACH = (0.52, -0.22, 0.30), (0.0, 1.0, -0.3)
R_APPROACH = (0.20, 0.76, -0.62)
L_AWAY, L_HOME, R_HOME = (0.40, 0.30, 0.30), (0.42, 0.33, 0.22), (0.42, -0.33, 0.22)
PREGRASP, LIFT, R_PREGRASP, ABOVE, RETREAT_BACK = 0.08, 0.04, 0.06, 0.10, 0.09
PINCH_RAMP_S, R_RAMP_S, SETTLE_S = 0.5, 0.8, 0.6
REACH_S, APPROACH_S, CARRY_S, LOWER_S = 3.0, 1.5, 3.0, 1.5
PLACE_TOL, PLACE_MAX_OFF = 0.010, 0.065
GRIP_CLOSE_R = 0.45
# per-env draws (uniform lo, hi): the same bands as the CaP program
BANDS = {"PINCH_TILT": (8.0, 22.0), "PINCH_AZ": (-98.0, -82.0), "PINCH_DEPTH": (0.016, 0.026), "PRESHAPE": (0.74, 0.84),
         "BODY_H": (0.031, 0.041), "PLACE_H": (0.008, 0.018), "RATE": (0.9, 1.2), "PLACE_DX": (-0.045, -0.015),
         "PLACE_DY": (0.035, 0.06), "PLACE_YAW": (-15.0, 15.0), "CLOSE_PAUSE": (0.1, 0.3)}

# ---------------------------------------------------------------------------------------------------- phase table
# name, left tag, right tag (recorded as phase / phase_r)
PHASES = [("L_REACH", "reach", "idle"), ("L_PRESHAPE", "reach", "idle"), ("L_DESCEND", "approach", "idle"),
          ("L_CLOSE", "close", "idle"), ("L_LIFT", "lift", "idle"), ("L_RETRY_OPEN", "open", "idle"),
          ("L_RETRY_UP", "retreat", "idle"), ("CARRY", "move", "reach"), ("SETTLE", "hold", "hold"),
          ("R_PRE", "hold", "approach"), ("R_APPROACH", "hold", "approach"), ("R_CLOSE", "hold", "close"),
          ("L_OPEN", "open", "hold"), ("L_UP", "retreat", "hold"), ("L_AWAY", "retreat", "hold"),
          ("R_LIFT", "idle", "lift"), ("R_CARRY", "idle", "move"), ("R_LOWER", "idle", "move"),
          ("R_RELEASE", "idle", "open"), ("R_BACK", "idle", "retreat"), ("R_UP", "idle", "retreat"),
          ("HOME", "final", "final"), ("DONE", "done", "done")]
PH = {name: k for k, (name, _, _) in enumerate(PHASES)}


def _qz(deg):
    return quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(deg))


class _Arm:
    """One arm of one env: commanded path (start -> goal over `move` ticks), gripper ramp, optional pad-advance compensation."""
    __slots__ = ("p0", "q0", "p1", "q1", "g0", "g1", "g_delay", "g_ramp", "moving", "comp_a", "cmd_p", "cmd_q", "cmd_g")

    def __init__(self):
        self.p0 = self.p1 = self.cmd_p = None
        self.q0 = self.q1 = self.cmd_q = None
        self.g0 = self.g1 = self.cmd_g = 0.0
        self.g_delay = 0; self.g_ramp = 1; self.moving = False; self.comp_a = None


class CupHandoverPlanner:
    def __init__(self, arms, scene, grasp_cfg, success_cfg, fps, device, gen, obj, tray, grip_close):
        self.iks, self.scene, self.fps, self.device, self.gen = arms, scene, fps, device, gen
        self.obj, self.tray_obj = obj, tray
        self.n = arms["l"].n
        self.rules = GraspRules(closing_axis_world=tuple(grasp_cfg.closing_axis_world),
                                pad_tip_below_centre=grasp_cfg.pad_tip_below_centre,
                                table_clearance=grasp_cfg.table_clearance, tip_gap=arms["l"].tip_gap,
                                pos_tol=grasp_cfg.pos_tol, ang_tol_deg=grasp_cfg.ang_tol_deg, extra_s=grasp_cfg.extra_s,
                                close_s=grasp_cfg.durations_s[2], closed_margin=success_cfg.closed_margin)
        self.open_s = 0.5
        self.extra = round(grasp_cfg.extra_s * fps)
        self.grip_open = {s: torch.full((self.n,), grasp_cfg.gripper_open, device=device) for s in ("l", "r")}
        self.grip_close = {"l": float(grip_close["l"]), "r": float(grip_close.get("r", GRIP_CLOSE_R))}
        self.done = np.ones(self.n, dtype=bool)

    # ------------------------------------------------------------------ batch
    def start(self, table_top_env, obj_z0=None):
        n = self.n
        self.tt = float(table_top_env)
        u = torch.rand(n, len(BANDS), generator=self.gen, device=self.gen.device).cpu().numpy()
        self.P = [{k: lo + u[i, j] * (hi - lo) for j, (k, (lo, hi)) in enumerate(BANDS.items())} for i in range(n)]
        go = self.grip_open["l"].cpu().numpy(), self.grip_open["r"].cpu().numpy()
        self.g_open = [{"l": float(go[0][i]), "r": float(go[1][i])} for i in range(n)]
        self.geo = [{s: CapAPI(self.fps, self.rules, self.g_open[i][s], self.grip_close[s], self.P[i]) for s in ("l", "r")} for i in range(n)]
        self.arm = [{"l": _Arm(), "r": _Arm()} for _ in range(n)]
        self.phase = np.zeros(n, dtype=int); self.t = np.zeros(n, dtype=int)
        self.move = np.ones(n, dtype=int); self.hold = np.zeros(n, dtype=int)
        self.done = np.zeros(n, dtype=bool); self.results = [None] * n
        self.mem = [{"attempt": 0, "k": 0, "off": None, "skills": []} for _ in range(n)]
        self.tick = 0
        self._snapshot()
        for i in range(n):
            self.mem[i]["start"] = {s: self.geo[i][s].tcp() for s in ("l", "r")}
            for s in ("l", "r"):
                a, g = self.arm[i][s], self.geo[i][s]
                a.cmd_p, a.cmd_q, a.cmd_g = g.snap.tcp_pos.copy(), g.snap.tcp_quat.copy(), self.g_open[i][s]
                a.p0, a.q0, a.p1, a.q1, a.g0, a.g1 = a.cmd_p, a.cmd_q, a.cmd_p, a.cmd_q, a.cmd_g, a.cmd_g
            self._enter(i, PH["L_REACH"])

    def _snapshot(self):
        parts = []
        for s in ("l", "r"):
            p, q = self.iks[s].tcp_pose_w()
            parts += [p - self.scene.origins, q, self.scene.gripper_joint1(s)[:, None]]
        parts += [self.obj.data.root_pos_w - self.scene.origins, self.obj.data.root_quat_w,
                  self.tray_obj.data.root_pos_w - self.scene.origins, self.tray_obj.data.root_quat_w]
        blob = torch.cat(parts, -1).cpu().numpy()
        for i in range(self.n):
            for j, s in enumerate(("l", "r")):
                sn = self.geo[i][s].snap if hasattr(self, "geo") else None
                if sn is None:
                    continue
                o = 8 * j
                sn.tcp_pos, sn.tcp_quat, sn.grip_q = blob[i, o:o + 3], blob[i, o + 3:o + 7], float(blob[i, o + 7])
                sn.cube_pos, sn.cube_quat = blob[i, 16:19], blob[i, 19:23]
                sn.tray_pos, sn.tray_quat = blob[i, 23:26], blob[i, 26:30]
                sn.table_top, sn.tick = self.tt, self.tick

    # ------------------------------------------------------------------ helpers (env i)
    def _cup(self, i):
        return self.geo[i]["l"].cube()

    def _tilt(self, cup):
        return math.degrees(math.acos(max(-1.0, min(1.0, float(cup.up()[2])))))

    def _with(self, i, s, point_h, max_d, min_z):
        c, t = self._cup(i), self.geo[i][s].tcp()
        return bool(c.pos[2] > min_z and np.linalg.norm(c.pos + c.up() * point_h - t.pos) < max_d)

    def _up(self, p):
        return np.array([p[0], p[1], self.tt + p[2]], float)

    def _go(self, i, s, pose, dur_s):
        a = self.arm[i][s]
        a.p0, a.q0 = a.cmd_p.copy(), a.cmd_q.copy()
        a.p1, a.q1 = np.asarray(pose.pos, float).copy(), np.asarray(pose.quat, float).copy()
        a.moving = True
        return max(1, round(dur_s * self.P[i]["RATE"] * self.fps))

    def _stay(self, i, s):
        a = self.arm[i][s]
        a.p0, a.q0, a.p1, a.q1, a.moving, a.comp_a = a.cmd_p, a.cmd_q, a.cmd_p, a.cmd_q, False, None

    def _grip(self, i, s, value, delay_s=0.0, ramp_s=0.0):
        a = self.arm[i][s]
        a.g0, a.g1 = a.cmd_g, float(value)
        a.g_delay, a.g_ramp = round(delay_s * self.fps), max(1, round(ramp_s * self.fps))
        return a.g_delay + a.g_ramp

    def _place_quat(self, i, cup):
        R = self.geo[i]["r"]
        q0 = R.upright_quat(cup)
        a = R.axes(R.hand_pose_for_object(cup.pos, q0))[0]
        return quat_mul(_qz(self.P[i]["PLACE_YAW"] - math.degrees(math.atan2(a[1], a[0]))), q0)

    def _fail(self, i, status, **kw):
        self.results[i] = {"success": False, "status": status, "ticks": self.tick, "phase": PHASES[self.phase[i]][0], **kw}
        self.done[i] = True

    # ------------------------------------------------------------------ phase entry: goals for both arms
    def _enter(self, i, ph):
        P, m, L, R = self.P[i], self.mem[i], self.geo[i]["l"], self.geo[i]["r"]
        self.phase[i], self.t[i] = ph, 0
        name = PHASES[ph][0]
        for s in ("l", "r"):
            self._stay(i, s)
            a = self.arm[i][s]; a.g0 = a.g1 = a.cmd_g; a.g_delay = 0; a.g_ramp = 1
        mv, hold = 1, 0
        if name == "L_REACH":
            cup = self._cup(i)
            if self._tilt(cup) > 20.0:
                return self._fail(i, "CUP_TIPPED")
            m["pinch"] = L.pinch_rim_pose(cup, CUP_H, RIM_R, side_deg=PINCH_SIDE_DEG, tilt_deg=P["PINCH_TILT"],
                                          azimuth_deg=P["PINCH_AZ"], depth=P["PINCH_DEPTH"], pregrasp_dist=PREGRASP,
                                          wall_thickness=WALL)
            mv = self._go(i, "l", m["pinch"].pregrasp, REACH_S if m["attempt"] == 0 else 1.2)
        elif name == "L_PRESHAPE":
            mv = self._grip(i, "l", P["PRESHAPE"], ramp_s=0.5)
        elif name == "L_DESCEND":
            mv = self._go(i, "l", m["pinch"].grasp, APPROACH_S)
        elif name == "L_CLOSE":
            mv = self._grip(i, "l", self.grip_close["l"], delay_s=P["CLOSE_PAUSE"], ramp_s=PINCH_RAMP_S)
            self.arm[i]["l"].comp_a = L.axes(m["pinch"].grasp)[0]
            hold = round(0.3 * self.fps)
        elif name == "L_LIFT":
            t = L.tcp(); t.pos = self.arm[i]["l"].cmd_p + np.array([0.0, 0.0, LIFT])
            mv = self._go(i, "l", t, 0.8)
        elif name == "L_RETRY_OPEN":
            mv = self._grip(i, "l", self.g_open[i]["l"], delay_s=0.1, ramp_s=self.open_s)
        elif name == "L_RETRY_UP":
            t = L.tcp(); t.pos = self.arm[i]["l"].cmd_p + np.array([0.0, 0.0, 0.08])
            mv = self._go(i, "l", t, 0.8); hold = round(0.4 * self.fps)
        elif name == "CARRY":
            mv = max(self._go(i, "l", L.pose_from_axes(self._up(HAND_L), HAND_L_APPROACH), CARRY_S),
                     self._go(i, "r", R.pose_from_axes(self._up(R_PRE), R_PRE_APPROACH), CARRY_S))
        elif name == "SETTLE":
            hold = round(SETTLE_S * self.fps)
        elif name == "R_PRE":
            cup = self._cup(i); u = cup.up()
            a = np.asarray(R_APPROACH, float); a = a - np.dot(a, u) * u; a = a / np.linalg.norm(a)
            m["side"] = R.side_grasp_pose(cup, P["BODY_H"], approach=a, pregrasp_dist=R_PREGRASP)
            mv = self._go(i, "r", m["side"].pregrasp, APPROACH_S)
        elif name == "R_APPROACH":
            mv = self._go(i, "r", m["side"].grasp, APPROACH_S)
        elif name == "R_CLOSE":
            mv = self._grip(i, "r", self.grip_close["r"], delay_s=0.2, ramp_s=R_RAMP_S)
            self.arm[i]["r"].comp_a = R.axes(m["side"].grasp)[0]
            hold = round(0.3 * self.fps)
        elif name == "L_OPEN":
            mv = self._grip(i, "l", self.g_open[i]["l"], delay_s=0.2, ramp_s=self.open_s)
        elif name == "L_UP":
            t = L.tcp(); t.pos = self.arm[i]["l"].cmd_p + np.array([0.0, 0.0, 0.05])
            mv = self._go(i, "l", t, 0.6)
        elif name == "L_AWAY":
            mv = self._go(i, "l", L.pose_from_axes(self._up(L_AWAY), [0.0, 0.0, -1.0]), 1.2)
        elif name == "R_LIFT":
            t = R.tcp(); t.pos = self.arm[i]["r"].cmd_p + np.array([0.0, 0.0, 0.03])
            mv = self._go(i, "r", t, 0.8); hold = round(0.3 * self.fps)
        elif name == "R_CARRY":
            if m["off"] is None:
                m["top"], m["off"], m["k"] = self.geo[i]["r"].tray().pos.copy(), np.array([P["PLACE_DX"], P["PLACE_DY"]]), 0
            top = m["top"]
            m["above"] = np.array([top[0] + m["off"][0], top[1] + m["off"][1], top[2] + P["PLACE_H"] + ABOVE])
            R.grab_transform()
            mv = self._go(i, "r", R.hand_pose_for_object(m["above"], self._place_quat(i, self._cup(i))), CARRY_S if m["k"] == 0 else 1.0)
            hold = round(0.3 * self.fps)
        elif name == "R_LOWER":
            top = m["top"]
            R.grab_transform()
            tgt = np.array([m["above"][0], m["above"][1], top[2] + P["PLACE_H"]])
            mv = self._go(i, "r", R.hand_pose_for_object(tgt, self._place_quat(i, self._cup(i))), LOWER_S if m["k"] == 0 else 0.8)
        elif name == "R_RELEASE":
            mv = self._grip(i, "r", self.g_open[i]["r"], delay_s=0.3, ramp_s=self.open_s)
        elif name == "R_BACK":
            t = R.tcp(); a = R.axes(t)[0]
            mv = self._go(i, "r", R.pose_from_axes(self.arm[i]["r"].cmd_p - RETREAT_BACK * a, a), 1.0)
        elif name == "R_UP":
            t = R.tcp(); t.pos = self.arm[i]["r"].cmd_p + np.array([0.0, 0.0, 0.08])
            mv = self._go(i, "r", t, 0.8)
        elif name == "HOME":
            # home = each arm's START pose (a fixed R_HOME at table + 0.22 m is the rim height of the placed cup)
            mv = max(self._go(i, "l", m["start"]["l"], 2.0), self._go(i, "r", m["start"]["r"], 2.0))
        elif name == "DONE":
            self.results[i] = {"success": True, "status": "OK", "ticks": self.tick}
            self.done[i] = True
        self.move[i], self.hold[i] = mv, hold

    # ------------------------------------------------------------------ phase exit: checks and branches
    def _exit(self, i):
        name, m, P = PHASES[self.phase[i]][0], self.mem[i], self.P[i]
        nxt = self.phase[i] + 1
        if name == "L_LIFT":
            if self._with(i, "l", CUP_H, 0.06, self.tt + 0.02):
                nxt = PH["CARRY"]
            elif m["attempt"] == 0:
                nxt = PH["L_RETRY_OPEN"]
            else:
                return self._fail(i, "PINCH_FAILED")
        elif name == "L_RETRY_UP":
            m["attempt"] += 1; nxt = PH["L_REACH"]
        elif name == "SETTLE" and not self._with(i, "l", CUP_H, 0.06, self.tt + 0.10):
            return self._fail(i, "GRASP_LOST", arm="l")
        elif name == "L_AWAY" and not self._with(i, "r", P["BODY_H"], 0.08, self.tt + 0.10):
            return self._fail(i, "HANDOVER_FAILED")
        elif name == "R_CARRY":
            cup, conv = self._cup(i), self._converged(i, "r")
            if np.linalg.norm(cup.pos[:2] - m["above"][:2]) < PLACE_TOL or m["k"] >= 3:
                m["k"] = 0; nxt = PH["R_LOWER"]
            else:
                if not conv:                                    # unreachable: pull the place point toward the robot
                    off = m["off"] + np.array([-0.015, 0.02])
                    m["off"] = off * min(1.0, PLACE_MAX_OFF / max(np.linalg.norm(off), 1e-6))
                m["k"] += 1; nxt = PH["R_CARRY"]
        elif name == "R_LOWER":
            above_top = self._cup(i).pos[2] - m["top"][2]
            if above_top < P["PLACE_H"] + 0.012:
                nxt = PH["R_RELEASE"]
            elif m["k"] < 2:
                m["k"] += 1; nxt = PH["R_LOWER"]
            elif above_top > 0.035:
                return self._fail(i, "PLACE_UNREACHABLE", cup_above_basket_m=round(float(above_top), 3))
            else:
                nxt = PH["R_RELEASE"]
        self._enter(i, nxt)

    def _converged(self, i, s):
        a, g = self.arm[i][s], self.geo[i][s]
        err_p = np.linalg.norm(g.snap.tcp_pos - a.p1)
        d = abs(float(np.dot(g.snap.tcp_quat, a.q1)))
        return err_p < self.rules.pos_tol and 2 * math.acos(min(1.0, d)) < math.radians(self.rules.ang_tol_deg)

    # ------------------------------------------------------------------ per tick
    def targets(self):
        out = {}
        for s in ("l", "r"):
            pos, quat, grip, tag = [], [], [], []
            for i in range(self.n):
                a = self.arm[i][s]
                if not self.done[i]:
                    k = self.t[i]
                    sm = smoothstep(min(1.0, k / self.move[i]))
                    p = a.p0 + sm * (a.p1 - a.p0)
                    q = quat_slerp(a.q0, a.q1, sm)
                    gk = min(1.0, max(0, k - a.g_delay) / a.g_ramp) if k >= a.g_delay else 0.0
                    g = a.g0 + (a.g1 - a.g0) * gk
                    if a.comp_a is not None:                      # keep the pads on the object while the fingers advance
                        p = a.p1 - a.comp_a * (pad_advance(g) - pad_advance(a.g0))
                    a.cmd_p, a.cmd_q, a.cmd_g = p, q, g
                pos.append(a.cmd_p); quat.append(a.cmd_q); grip.append(a.cmd_g)
                tag.append(TAG_IDX[PHASES[self.phase[i]][1 if s == "l" else 2]] if not self.done[i] else TAG_IDX["done"])
            out[s] = (torch.as_tensor(np.stack(pos), dtype=torch.float32, device=self.device) + self.scene.origins,
                      torch.as_tensor(np.stack(quat), dtype=torch.float32, device=self.device),
                      torch.as_tensor(np.array(grip), dtype=torch.float32, device=self.device),
                      torch.as_tensor(np.array(tag), dtype=torch.long, device=self.device))
        return out

    def advance(self):
        self.tick += 1
        self._snapshot()
        for i in range(self.n):
            if self.done[i]:
                continue
            self.t[i] += 1
            k, mv, hold = self.t[i], self.move[i], self.hold[i]
            if k < mv + hold:
                continue
            moving = [s for s in ("l", "r") if self.arm[i][s].moving]
            conv = all(self._converged(i, s) for s in moving)
            if conv or k >= mv + hold + self.extra:
                if moving and not conv:
                    self.mem[i]["skills"].append({"phase": PHASES[self.phase[i]][0], "status": "NOT_CONVERGED"})
                self._exit(i)

    @property
    def active(self):
        return torch.as_tensor(~self.done, device=self.device)

    def tags(self, side="l"):
        return [PHASES[self.phase[i]][1 if side == "l" else 2] if not self.done[i] else "done" for i in range(self.n)]

    def info(self, i):
        r = self.results[i] or {"success": False, "status": "TIMEOUT", "ticks": self.tick, "phase": PHASES[self.phase[i]][0]}
        return {"program_result": r, "params": {k: round(float(v), 5) for k, v in self.P[i].items()},
                "skills": self.mem[i]["skills"], "planner": "cup_planner.CupHandoverPlanner"}
