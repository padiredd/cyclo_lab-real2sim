"""Run one code-as-policy program per env, batched: snapshot once per tick, step every program, one IK solve per arm.

Per tick (replaces GraspPlanner.targets()/advance() in the collector):
    1. one GPU->CPU copy of each arm's TCP pose and finger joint, the object pose (and tray pose) -> each env's api.snap
    2. next(program_i) for every live env: the program's current skill writes cmd_pos/cmd_quat/cmd_grip/tag on its arm's
       api (a finished program raises StopIteration with its result dict; an exception marks the env PROGRAM_ERROR)
    3. per arm: stack the commands -> (N, 3) pos world, (N, 4) quat, (N,) gripper, (N,) tag index
Finished envs keep their last command (the idle row). One arm (`arms={"l": ik}`): the program gets a CapAPI, as the
pick-cube collector does. Two arms (`arms={"l": ik_l, "r": ik_r}`): the program gets a BiAPI (api.l / api.r / api.cup()
/ api.both()). The executed-vs-recorded split for noise and induced misses lives in noise.py.
Import after the Isaac app is launched (torch).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import traceback

import numpy as np
import torch

from real2sim.common.cap.program import draw_params, instantiate
from real2sim.common.cap.skills import TAGS, BiAPI, CapAPI, GraspRules, RNG

TAG_IDX = {t: i for i, t in enumerate(TAGS)}


class CapScheduler:
    def __init__(self, arms, scene, grasp_cfg, success_cfg, fps, device, src, params, consts, gen, seed, obj=None,
                 tray=None, grip_close=None, extra_state=None):
        """arms: {"l": ArmIK, ...}; obj: the task object (default scene.cube); tray: optional RigidObject;
        grip_close: {side: value} overriding grasp_cfg.gripper_close per arm; extra_state: optional callable -> {name:
        (N, k) tensor (env frame)}, copied into every api.snap.extra each tick (api.part(name) / api.value(name))."""
        self.extra_state = extra_state
        self.arms, self.scene, self.fps, self.device = dict(arms), scene, fps, device
        self.src, self.params, self.consts, self.gen, self.seed = src, params, consts, gen, seed
        self.sides = list(self.arms)
        ik0 = self.arms[self.sides[0]]
        self.n = ik0.n
        self.obj = scene.cube if obj is None else obj
        self.tray_obj = tray
        self.rules = GraspRules(closing_axis_world=tuple(grasp_cfg.closing_axis_world),
                                pad_tip_below_centre=grasp_cfg.pad_tip_below_centre,
                                table_clearance=grasp_cfg.table_clearance, tip_gap=ik0.tip_gap,
                                pos_tol=grasp_cfg.pos_tol, ang_tol_deg=grasp_cfg.ang_tol_deg, extra_s=grasp_cfg.extra_s,
                                close_s=grasp_cfg.durations_s[2], closed_margin=success_cfg.closed_margin)
        self.grip_open = {s: torch.full((self.n,), grasp_cfg.gripper_open, device=device) for s in self.sides}
        gc = grip_close or {}
        self.grip_close = {s: torch.full((self.n,), float(gc.get(s, grasp_cfg.gripper_close)), device=device) for s in self.sides}
        self.batch = 0
        self.obj_z0 = None

    # ------------------------------------------------------------------ batch
    def start(self, table_top_env, obj_z0=None):
        """Draw the per-env parameters, build one API + program generator per env. Call after scene.reset().
        obj_z0 (N,) world z of the object at rest (default scene.cube_z0)."""
        self.batch += 1
        n = self.n
        self.draws = draw_params(self.params, self.consts, n, self.gen)
        self.apis, self.gens, self.results, self.done = [], [], [None] * n, np.zeros(n, dtype=bool)
        self.table_top = float(table_top_env)
        self.obj_z0 = self.scene.cube_z0 if obj_z0 is None else obj_z0
        go = {s: v.cpu().numpy() for s, v in self.grip_open.items()}; gc = {s: v.cpu().numpy() for s, v in self.grip_close.items()}
        for i in range(n):
            params = {k: v[i] for k, v in self.draws.items()}
            arm_apis = {}
            for s in self.sides:
                a = CapAPI(self.fps, self.rules, go[s][i], gc[s][i], params)
                a.snap.table_top = self.table_top
                arm_apis[s] = a
            api = arm_apis[self.sides[0]] if len(self.sides) == 1 else BiAPI(arm_apis["l"], arm_apis["r"])
            play_once = instantiate(self.src, self.draws, i)
            self.apis.append(api)
            self.gens.append(play_once(api, RNG(self.seed * 1_000_003 + self.batch * 4099 + i)))
        self.tick = 0
        self._snapshot()
        self._refresh()

    def _arm_apis(self, i):
        api = self.apis[i]
        return api.arms if isinstance(api, BiAPI) else {self.sides[0]: api}

    def _snapshot(self):
        """One batched copy of the measured state into every env's api.snap (per arm)."""
        parts = []
        for s in self.sides:
            p, q = self.arms[s].tcp_pose_w()
            parts += [p - self.scene.origins, q, self.scene.gripper_joint1(s)[:, None], self.arms[s].q()]
        parts += [self.obj.data.root_pos_w - self.scene.origins, self.obj.data.root_quat_w,
                  (self.obj_z0 - self.scene.origins[:, 2])[:, None]]
        if self.tray_obj is not None:
            parts += [self.tray_obj.data.root_pos_w - self.scene.origins, self.tray_obj.data.root_quat_w]
        ex = self.extra_state() if self.extra_state is not None else {}
        ex_slices, o = {}, sum(int(p.shape[-1]) for p in parts)
        for name, v in ex.items():
            ex_slices[name] = (o, o + int(v.shape[-1])); o += int(v.shape[-1]); parts.append(v.float())
        blob = torch.cat(parts, -1).cpu().numpy()
        B = 15                                    # per arm: tcp pos 3, quat 4, finger joint 1, arm joints 7
        k = B * len(self.sides)
        for i in range(self.n):
            for j, s in enumerate(self.sides):
                snap = self._arm_apis(i)[s].snap
                o = B * j
                snap.tcp_pos, snap.tcp_quat, snap.grip_q = blob[i, o:o + 3], blob[i, o + 3:o + 7], float(blob[i, o + 7])
                snap.arm_q = blob[i, o + 8:o + 15]
                snap.extra = {name: blob[i, a:b] for name, (a, b) in ex_slices.items()}
                snap.cube_pos, snap.cube_quat, snap.cube_z0 = blob[i, k:k + 3], blob[i, k + 3:k + 7], float(blob[i, k + 7])
                if self.tray_obj is not None:
                    snap.tray_pos, snap.tray_quat = blob[i, k + 8:k + 11], blob[i, k + 11:k + 15]
                snap.tick = self.tick

    def _refresh(self):
        for i in range(self.n):
            for a in self._arm_apis(i).values():
                a._refresh()

    # ------------------------------------------------------------------ per tick
    def targets(self):
        """Advance every live program one tick; -> {side: (pos (N, 3) world, quat (N, 4), gripper (N,), tag index (N,))}."""
        for i, g in enumerate(self.gens):
            if self.done[i]:
                continue
            try:
                next(g)
            except StopIteration as e:
                self.done[i] = True
                res = e.value if isinstance(e.value, dict) else {"success": bool(e.value), "status": "OK"}
                self.results[i] = {**res, "ticks": self.tick}
                for a in self._arm_apis(i).values():
                    a.tag = "done"
            except Exception:
                self.done[i] = True
                self.results[i] = {"success": False, "status": "PROGRAM_ERROR", "ticks": self.tick,
                                   "traceback": traceback.format_exc(limit=3)}
                for a in self._arm_apis(i).values():
                    a.tag = "done"
        out = {}
        for s in self.sides:
            apis = [self._arm_apis(i)[s] for i in range(self.n)]
            pos = np.stack([a.cmd_pos for a in apis]); quat = np.stack([a.cmd_quat for a in apis])
            grip = np.array([a.cmd_grip for a in apis]); tag = np.array([TAG_IDX.get(a.tag, TAG_IDX["move"]) for a in apis])
            out[s] = (torch.as_tensor(pos, dtype=torch.float32, device=self.device) + self.scene.origins,
                      torch.as_tensor(quat, dtype=torch.float32, device=self.device),
                      torch.as_tensor(grip, dtype=torch.float32, device=self.device),
                      torch.as_tensor(tag, dtype=torch.long, device=self.device))
        return out

    def joint_targets(self, side):
        """-> (q (N, 7) joint targets, mask (N,) bool): envs whose `side` arm is under a JOINT-space skill (move_joints /
        roll) take q instead of the IK solution for that tick; the others keep the IK."""
        apis = [self._arm_apis(i)[side] for i in range(self.n)]
        mask = np.array([a.cmd_q is not None for a in apis])
        q = np.stack([a.cmd_q if a.cmd_q is not None else a.snap.arm_q for a in apis])
        return (torch.as_tensor(q, dtype=torch.float32, device=self.device), torch.as_tensor(mask, device=self.device))

    def advance(self):
        """Call after scene.step(): refresh the snapshots for the next tick."""
        self.tick += 1
        self._snapshot()
        self._refresh()

    @property
    def active(self):
        return torch.as_tensor(~self.done, device=self.device)

    def tags(self, side=None):
        side = side or self.sides[0]
        return [self._arm_apis(i)[side].tag for i in range(self.n)]

    def subtasks(self):
        """The label each env's program set with api.step() ("" = none yet, "done" = the program has returned)."""
        return ["done" if self.done[i] else self.apis[i].subtask for i in range(self.n)]

    # ------------------------------------------------------------------ meta
    def info(self, i):
        r = self.results[i] or {"success": False, "status": "TIMEOUT", "ticks": self.tick}
        skills = {s: a.log for s, a in self._arm_apis(i).items()}
        return {"program_result": r, "params": {k: v[i] for k, v in self.draws.items()},
                "skills": skills[self.sides[0]] if len(self.sides) == 1 else skills}
