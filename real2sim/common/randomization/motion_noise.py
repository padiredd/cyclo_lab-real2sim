"""Item 2c: pushes on the executed arm command during reach/approach (MotionNoiseConfig). Torch only.

Use per batch:   noise.plan(planner)            after planner.plan(): draws each env's nudges
per tick:        off = noise.offset(planner)     (N, 7) rad to ADD to the executed arm targets (not to the recorded action)
                 noise.advance(planner)          after planner.advance()
The clock is "ticks spent in REACH + APPROACH", so nudges land inside the motion even when a phase runs long.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import math

import torch

from real2sim.common.grasp_planner import APPROACH, REACH


class MotionNoise:
    MAX_NUDGES = 4

    def __init__(self, cfg, active, fps, device, generator=None):
        """cfg: MotionNoiseConfig; active: (7,) bool, the joints the IK moves (joint3 locked = False)."""
        self.cfg, self.active, self.fps, self.device, self.gen = cfg, active.float(), fps, device, generator
        self.n = None

    def plan(self, planner):
        cfg, dev, n, fps = self.cfg, self.device, planner.n, self.fps
        self.n = n
        g = lambda *s: torch.rand(*s, device=dev, generator=self.gen)
        k = self.MAX_NUDGES
        motion = (planner.durations[:, REACH] + planner.durations[:, APPROACH]).float()     # planned ticks
        lo, hi = cfg.nudges
        assert hi <= k, f"at most {k} nudges per episode"
        count = (lo + (g(n) * (hi - lo + 1)).floor().long()).clamp(max=hi)
        self.length = (fps * (cfg.nudge_s[0] + g(n, k) * (cfg.nudge_s[1] - cfg.nudge_s[0]))).round().clamp(min=2)
        latest = (motion[:, None] - self.length - cfg.end_margin_s * fps).clamp(min=0)
        self.start = (g(n, k) * latest).round()
        self.used = torch.arange(k, device=dev)[None] < count[:, None]                    # (N, k)
        direction = torch.randn(n, k, 7, device=dev, generator=self.gen) * self.active
        direction = direction / direction.abs().amax(-1, keepdim=True).clamp(min=1e-6)    # largest joint = 1
        peak = torch.deg2rad(cfg.nudge_deg[0] + g(n, k) * (cfg.nudge_deg[1] - cfg.nudge_deg[0]))
        self.amp = direction * peak[..., None] * self.used[..., None]                     # (N, k, 7)
        self.t = torch.zeros(n, device=dev)                                               # motion ticks so far

    def _in_motion(self, planner):
        return (planner.phase == REACH) | (planner.phase == APPROACH)

    def offset(self, planner):
        """(N, 7) push for this tick: jitter + the nudges' bumps; zero outside REACH/APPROACH."""
        x = ((self.t[:, None] - self.start) / self.length).clamp(0, 1)                   # (N, k) progress in each bump
        bump = 0.5 * (1 - torch.cos(2 * math.pi * x))                                     # 0 -> 1 -> 0
        off = (bump[..., None] * self.amp).sum(1)
        if self.cfg.jitter_deg > 0:
            off = off + torch.randn(self.n, 7, device=self.device, generator=self.gen) * math.radians(self.cfg.jitter_deg) * self.active
        return off * self._in_motion(planner).float()[:, None]

    def advance(self, planner):
        self.t += self._in_motion(planner).float()

    def info(self, i):
        """This env's nudges (for meta.json)."""
        out = []
        for j in range(self.MAX_NUDGES):
            if self.used[i, j]:
                out.append({"start_s": round(float(self.start[i, j]) / self.fps, 2), "length_s": round(float(self.length[i, j]) / self.fps, 2),
                            "peak_deg": [round(math.degrees(float(a)), 2) for a in self.amp[i, j]]})
        return {"jitter_deg": self.cfg.jitter_deg, "nudges": out}
