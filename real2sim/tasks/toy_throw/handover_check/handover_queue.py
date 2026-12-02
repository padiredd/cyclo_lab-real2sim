"""RobotChunkQueue with every chunk hand-over logged and the parts of the hand-over switchable, for the question
"why does the arm go back mid-swing in the async loop" (README.md). With the defaults it is the robot's queue
(common/policy/deploy_queue.py) action for action; check_equivalence.py tests that.

Time convention (15 Hz ticks): queue entry k is the target at the start of tick k. A chunk predicted from the
observation of tick t_obs has its index i at tick t_obs + i, so the queue's last entry (index qlen - 1) lines up with
chunk index e - 1, where e = (t - t_obs) + remaining is the robot's "chunk index of the queue's end".

What can be switched (robot's value first):
  match     "pos"   j = the chunk index nearest the last queued action (all action dims) within e +- window
            "seg"   same search, but on the last `seg_len` queued actions against chunk[j - seg_len + 1 .. j] and only on
                    `match_dims` (arm joints, no gripper): position and direction of motion
            "time"  no search: j = e - 1 (the chunk is appended by time index, as Diffusion Policy / UMI / LeRobot do)
  blend     True    the appended actions are blended from the last queued action over 0.2 s (held anchor)
            False   appended as predicted
  per_env   False   one request for all envs when the env with the least queue left needs one (the sim shortcut)
            True    each env requests when its own queue is low, as one robot does
  latency_s 0.6     0 = the chunk arrives in the tick it was requested in (no stale observation, same hand-over)
  commit    False   the robot's rule: 32 steps kept, a request whenever the queue is low
            True    no hand-over inside a fast move (the swing). If the arriving chunk has a fast run (an arm joint
                    above `v_fast` rad/s) that the 32 kept steps would reach, the chunk is kept through that run plus
                    `commit_post` steps (up to all 64), and no request goes out until the run has been executed and
                    `obs_delay` more ticks have passed, so the next chunk is planned from an observation after it.
                    Needs per_env and the full 64-step prediction.
  from_start False  (with commit) True: if the arriving chunk's fast run begins at or before the index the search
                    chose, and the queue's last action is nearer the pose before that run than the pose after it, the
                    run has not been executed: the chunk is taken from the run's start (j = its first index - 1), so
                    the swing is run whole and not entered half-way with a jump. The pause before it gets longer.

The kept part of a chunk is chunk[j + 1 : keep] minus its last point in every mode, as on the robot (commit: a later end).

Log (`log=True`, read with records()): per env one row per chunk: t_obs, t_arrive, remaining, e, lo, hi, j, q0 (queue
index of its first appended action = the tick that action is the target of), n (actions appended), end (the chunk
index the kept part stops before; 32 unless commit extended it), plus the last queued action and the full prediction
(all `horizon` steps if predict returns them).
"""
import math

import numpy as np
import torch

from real2sim.common.policy.deploy_queue import RobotChunkQueue

META = ("t_obs", "t_arrive", "remaining", "e", "lo", "hi", "j", "q0", "n", "end")


class HandoverQueue(RobotChunkQueue):
    def __init__(self, n, device, action_dim, predict, max_steps, latency_s=0.6, refill_margin_s=0.2, horizon=64, keep=32,
                 window=5, match="pos", match_dims=None, seg_len=3, blend=True, per_env=False, log=False,
                 commit=False, v_fast=1.0, commit_post=14, obs_delay=2,
                 from_start=False):
        assert match in ("pos", "seg", "time")
        assert per_env or not commit, "commit needs per_env"
        assert commit or not from_start, "from_start needs commit"
        self.from_start = from_start
        self._full = None

        def predict_full(ids):                     # predict may return more than `keep` steps; the queue uses [:keep]
            self._full = predict(ids)
            return self._full[:, :keep]

        self.rec = [[] for _ in range(n)] if log else None
        super().__init__(n, device, action_dim, predict_full, max_steps, latency_s=latency_s,
                         refill_margin_s=refill_margin_s, keep_mode="robot", horizon=horizon, keep=keep, window=window)
        self.L = round(latency_s * 15)             # the robot's queue has at least one tick; 0 allowed here
        self.match, self.blend, self.per_env, self.seg_len = match, blend, per_env, seg_len
        self.dims = list(range(action_dim)) if match_dims is None else list(match_dims)
        self.p_c = torch.zeros(n, self._full.shape[1], action_dim, device=device)   # pending prediction per env
        self.p_t = torch.full((n,), -1, dtype=torch.long, device=device)            # its observation tick (-1 = none)
        self.commit, self.v_fast, self.post, self.obs_delay = commit, v_fast, commit_post, obs_delay
        self.hold_req = torch.zeros(n, dtype=torch.long, device=device)             # no request before this queue index
        self.blend_w = torch.clamp((torch.arange(self._full.shape[1], device=device, dtype=torch.float32) * 100 / 15 + 1) / 21,
                                   max=1.0)[:, None]                                # as the robot's, for longer kept parts
        if log:
            for i in range(n):
                self.rec[i].append(dict(meta=(0, 0, 0, 0, 0, 0, -1, 0, keep - 1, keep), a_last=self._full[i, 0].cpu().numpy(),
                                        chunk=self._full[i].cpu().numpy()))

    def _pick(self, c, i, e):
        """(lo, hi, j): the search range and the chunk index taken as 'where the queue ends'."""
        C = c.shape[0]
        if self.match == "time":
            j = min(max(e - 1, 0), C - 1)
            return j, j, j
        lo, hi = (0, 4) if e >= C else (max(0, e - self.W), min(C - 1, e + self.W))
        end = int(self.qlen[i])
        if self.match == "pos":
            d = torch.linalg.norm(c[lo:hi + 1] - self.Q[i, end - 1], dim=-1)
        else:                                      # "seg": the last seg_len queued actions against chunk[k - m] (m = 0..)
            d = torch.zeros(hi - lo + 1, device=c.device)
            cnt = torch.zeros_like(d)
            ks = torch.arange(lo, hi + 1, device=c.device)
            for m in range(min(self.seg_len, end)):
                ok = ks - m >= 0
                dm = torch.linalg.norm(c[(ks - m).clamp(min=0)][:, self.dims] - self.Q[i, end - 1 - m, self.dims], dim=-1)
                d, cnt = d + dm * ok, cnt + ok
            d = d / cnt.clamp(min=1)
        return lo, hi, lo + int(torch.argmin(d))

    def _run_start(self, full, j, a_last):
        """from_start: the index to take the chunk from when its first fast run begins at or before j and has not been
        executed (the queue's end is nearer the pose before the run than the pose after it); else j."""
        v = (full[1:, :7] - full[:-1, :7]).abs().amax(-1) * 15
        fast = (v[:j + 1] > self.v_fast).nonzero().squeeze(-1)
        if not len(fast):
            return j
        f = g = int(fast[0])
        for k in (v[f:] > self.v_fast).nonzero().squeeze(-1).tolist():
            if f + k - g > 3:
                break
            g = f + k
        before = torch.linalg.norm(full[f, :7] - a_last[:7])
        after = torch.linalg.norm(full[min(g + 1, full.shape[0] - 1), :7] - a_last[:7])
        return f - 1 if before < after else j

    def _kept_end(self, full, j):
        """(end, g): the kept part is full[j + 1 : end]; g = the last chunk index of the fast run committed to (None =
        the robot's 32 steps). A fast run = steps where an arm joint moves faster than v_fast, gaps of <= 2 steps bridged."""
        if not self.commit:
            return self.keep, None
        v = (full[1:, :7] - full[:-1, :7]).abs().amax(-1) * 15         # v[k]: speed leaving chunk index k
        fast = (v[j + 1:] > self.v_fast).nonzero().squeeze(-1) + j + 1
        if not len(fast) or int(fast[0]) > self.keep + 1:              # no fast run that the kept part would reach
            return self.keep, None
        g = int(fast[0])
        for k in fast.tolist():
            if k - g > 3:
                break
            g = k
        return max(self.keep, min(full.shape[0], g + 2 + self.post)), g + 1

    def actions(self, t, alive=None):
        if alive is None:
            alive = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        remaining = self.qlen - self.qpos
        low = alive & (remaining.float() * 100 / 15 < self.trig)
        if self.per_env:
            need = low & (self.p_t < 0) & (self.qpos >= self.hold_req)
        else:                                      # the robot queue's sim shortcut: one request, all envs
            need = alive if (not bool((self.p_t >= 0).any()) and bool(low.any())) else torch.zeros_like(alive)
        if bool(need.any()):
            ids = need.nonzero().squeeze(-1)
            self.predict(ids)
            self.p_c[ids], self.p_t[ids] = self._full, t
        due = (self.p_t >= 0) & (t >= self.p_t + self.L)
        for i in (due & alive).nonzero().squeeze(-1).tolist():
            c, t_obs = self.p_c[i, :self.keep], int(self.p_t[i])
            a_last = self.Q[i, self.qlen[i] - 1].clone()
            e = (t - t_obs) + int(remaining[i])
            lo, hi, j = self._pick(c, i, e)
            if self.from_start:
                j = self._run_start(self.p_c[i], j, a_last)
            end, g = self._kept_end(self.p_c[i], j)
            seg = self.p_c[i, j + 1: end].clone()
            n_app = 0
            if len(seg) >= 2:
                seg = seg[:-1]                     # the last point is not emitted
                if self.blend:
                    seg = a_last + (seg - a_last) * self.blend_w[:len(seg)]
                n_app = len(seg)
            if self.rec is not None:
                self.rec[i].append(dict(meta=(t_obs, t, int(remaining[i]), e, lo, hi, j, int(self.qlen[i]), n_app, end),
                                        a_last=a_last.cpu().numpy(), chunk=self.p_c[i].cpu().numpy()))
            if n_app:
                if g is not None:                  # requests wait until the fast run is done: its last index in the queue
                    self.hold_req[i] = int(self.qlen[i]) + (g - j - 1) + self.obs_delay
                self.Q[i, self.qlen[i]: self.qlen[i] + n_app] = seg
                self.qlen[i] += n_app
                self.chunks[i] += 1
        self.p_t[due] = -1
        cur = torch.minimum(self.qpos, self.qlen - 1)
        return self.Q[self.ar, cur], self.Q[self.ar, torch.minimum(cur + 1, self.qlen - 1)]

    def records(self, i):
        """{meta (K, 10) int [META], a_last (K, A), chunk (K, H, A), queue (qlen, A)} of env i."""
        r = self.rec[i]
        return dict(meta=np.array([x["meta"] for x in r], dtype=np.int64), a_last=np.stack([x["a_last"] for x in r]),
                    chunk=np.stack([x["chunk"] for x in r]), queue=self.Q[i, :int(self.qlen[i])].cpu().numpy())
