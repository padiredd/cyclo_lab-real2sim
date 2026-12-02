"""The real robot's way of running a diffusion policy, for the sim evals' --deploy mode (robot reply 2026-11-18:
control_loop.py, action_chunk_processor.py, _patch_dp2.py; experiments/policy_obs_check/README.md).

Same logic as tasks/block_pick/eval/rollout_policy.py run_batch_deploy (validated there: the four block DR-ablation DPs
0/25, 22/25, 0/20, 19/25 in the aligned sim vs 1, 25, 2, 21 on the robot), factored out for the cup eval:
  - a chunk is the first 32 of the 64 predicted steps; the first one is waited for and kept whole (last point not emitted);
  - a request starts when < (refill margin 0.2 s + latency) of actions remain; it arrives `latency` later (15 Hz ticks);
  - join: e = (t - t_obs) + remaining; best = argmin_i ||chunk[i] - last queued action|| over all dims for i in
    [e-5, e+5] clipped to [0, 31] ([0, 5) if e >= 32); kept = chunk[best+1 : 32] minus its last point, blended from the
    last queued action with a = (i+1)/21 per 100 Hz point (0.2 s), appended to the queue;
  - every env shares one 15 Hz clock; the physics steps interpolate toward the next queued action (scene.set_next_targets);
  - state dims whose training range is < 1e-2 are widened by the deploy patch, so they enter at the robot's home value.
"""
import math

import torch

from real2sim.common.policy.diffusion_model import OBS_STATE, normalize_state

# The robot's start / home (initial_state.json of the sim block models, robot reply 2026-11-18; = the yaml start) + zero
# odometry, in the 22-dim state layout (left arm 7 + grip, right arm 7 + grip, head 2, lift, odometry x / y / yaw).
ROBOT_HOME = (-1.5994, 0.4105, -2.3, -1.0982, 2.0193, 0.7225, 0.1107, 0.2577,
              -1.5994, -0.4105, 2.3, -1.0982, -2.0193, 0.7225, -0.1107, 0.2577,
              0.7563, 0.0077, -0.0852, 0.0, 0.0, 0.0)


def widened_dims(sampler):
    """The state dims the robot's deploy patch widens (training range < 1e-2)."""
    lo, hi = sampler.pre[f"{OBS_STATE}.min"], sampler.pre[f"{OBS_STATE}.max"]
    return tuple(int(i) for i in ((hi - lo).abs() < 1e-2).nonzero().squeeze(-1).tolist())


def deploy_state(raw, sampler, pins, pin_value="home"):
    """Normalized policy state from the raw (k, 22) state: widened dims at the robot's home (clamped to the training
    range, as the patched normalizer does) or, as an ablation, at the range midpoint (the old sim evals)."""
    raw = raw.clone()
    lo, hi = sampler.pre[f"{OBS_STATE}.min"], sampler.pre[f"{OBS_STATE}.max"]
    if pins:
        p = list(pins)
        home = torch.tensor(ROBOT_HOME, device=raw.device, dtype=lo.dtype)
        raw[:, p] = (torch.minimum(torch.maximum(home[p], lo[p]), hi[p]) if pin_value == "home" else ((lo + hi) / 2)[p])
    return normalize_state(raw, sampler.pre, pinned=())


class RobotChunkQueue:
    """Per-env action queues filled the robot's way. predict(ids) -> (k, C, action_dim) raw joint targets for those envs
    (C = 32, or the whole prediction with keep_mode "after"). Per tick: targets, nxt = q.actions(t, alive); step; q.advance(running)."""

    def __init__(self, n, device, action_dim, predict, max_steps, latency_s=0.6, refill_margin_s=0.2, keep_mode="robot",
                 horizon=64, keep=32, window=5):
        self.n, self.dev, self.predict = n, device, predict
        self.keep, self.W, self.mode = keep, window, keep_mode
        self.L = max(1, round(latency_s * 15))
        self.trig = math.ceil((refill_margin_s + latency_s) * 100)        # robot: len(buffer @ 100 Hz) < this
        self.C = horizon if keep_mode == "after" else keep
        self.A = action_dim
        cap = max_steps + 8 * keep
        self.Q = torch.zeros(n, cap, action_dim, device=device)
        self.qlen = torch.zeros(n, dtype=torch.long, device=device)
        self.qpos = torch.zeros_like(self.qlen)
        self.chunks = torch.zeros_like(self.qlen)
        self.ar = torch.arange(n, device=device)
        self.blend_w = torch.clamp((torch.arange(keep, device=device, dtype=torch.float32) * 100 / 15 + 1) / 21, max=1.0)[:, None]
        self.pend = None
        first = self.predict(self.ar)[:, :keep]                            # waited for, kept whole (last point not emitted)
        self.Q[:, :keep - 1] = first[:, :keep - 1]
        self.qlen[:] = keep - 1
        self.chunks += 1

    def actions(self, t, alive=None):
        """(targets, next targets) (n, action_dim) for tick t, after requesting / splicing chunks as the robot does."""
        if alive is None:
            alive = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        remaining = self.qlen - self.qpos
        if self.pend is None and bool(alive.any()) and float(remaining[alive].min()) * 100 / 15 < self.trig:
            c = torch.zeros(self.n, self.C, self.A, device=self.dev)
            c[alive] = self.predict(alive.nonzero().squeeze(-1))
            self.pend = (c, t, t + self.L)
        if self.pend is not None and t >= self.pend[2]:
            c, t_obs, _ = self.pend
            for i in alive.nonzero().squeeze(-1).tolist():
                a_last = self.Q[i, self.qlen[i] - 1]
                e = (t - t_obs) + int(remaining[i])                        # chunk index of the queue's end
                C = c.shape[1]
                lo_i, hi_i = (0, 4) if e >= C else (max(0, e - self.W), min(C - 1, e + self.W))
                j = lo_i + int(torch.argmin(torch.linalg.norm(c[i, lo_i:hi_i + 1] - a_last, dim=-1)))
                seg = c[i, j + 1: (j + 1 + self.keep if self.mode == "after" else self.keep)].clone()
                if len(seg) < 2:
                    continue
                seg = seg[:-1]                                             # the last point is not emitted
                seg = a_last + (seg - a_last) * self.blend_w[:len(seg)]
                self.Q[i, self.qlen[i]: self.qlen[i] + len(seg)] = seg
                self.qlen[i] += len(seg)
                self.chunks[i] += 1
            self.pend = None
        cur = torch.minimum(self.qpos, self.qlen - 1)
        return self.Q[self.ar, cur], self.Q[self.ar, torch.minimum(cur + 1, self.qlen - 1)]

    def advance(self, running=None):
        if running is None:
            running = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.qpos = torch.minimum(self.qpos + running.long(), self.qlen)   # an empty queue holds its last action


class SyncChunkQueue:
    """Synchronous chunk execution, same interface as RobotChunkQueue: a new chunk from the current observation when
    the previous one is used up; no splice, no blend. Defaults = LeRobot's select_action loop (every action run, no
    latency). hold_ticks / drop_last = the robot runtime's sync request mode: the arm holds the last target for the
    inference latency, and a chunk's last waypoint is not emitted (its interpolation stops one tick short)."""

    def __init__(self, n, device, predict, keep, hold_ticks=0, drop_last=False):
        self.predict, self.ar = predict, torch.arange(n, device=device)
        self.keep, self.run, self.hold = keep, keep - (1 if drop_last else 0), int(hold_ticks)
        self.buf, self.pos, self.wait = None, None, 0
        self.chunks = torch.zeros(n, dtype=torch.long, device=device)

    def actions(self, t, alive=None):
        if self.buf is None or (self.pos >= self.run and self.wait >= self.hold):
            self.buf, self.pos, self.wait = self.predict(self.ar)[:, :self.keep], 0, 0
            self.chunks += 1
        if self.pos >= self.run:                    # waiting for the next chunk: the last target is held
            last = self.buf[:, self.run - 1]
            return last, last
        return self.buf[:, self.pos], self.buf[:, min(self.pos + 1, self.run - 1)]

    def advance(self, running=None):
        if self.pos >= self.run:
            self.wait += 1
        else:
            self.pos += 1
