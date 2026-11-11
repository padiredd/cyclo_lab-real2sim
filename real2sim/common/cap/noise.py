"""Executed-vs-recorded perturbations for the cap collector. The recorded action is always the IK step toward the
program's clean target; only what the robot executes is perturbed (DART-style, as dr2 MotionNoise does).

TagNoise   joint-space pushes while the program is in one of `tags` (default reach/lift: free motion, never approach/
           close): raised-cosine bumps of nudge_s along a random joint direction, peak nudge_deg on the most-moved joint,
           a new bump starting with probability p_start per tick when none is running. Scaled by `scale` (0 = off).
InducedMiss  on a share p_miss of the envs the executed target is moved dz_m higher (+ a small lateral offset) during the
           FIRST "close" skill, so the arm rises while the fingers close and they close above the block: the close reports
           GRASP_NOT_ESTABLISHED and the program's own retry branch is the recovery that gets recorded (ARSTAG's "target
           perturbation before the gripper closes"). The approach itself converges normally. The recorded tcp_target and
           action stay the program's clean ones; meta records induced_miss_tick.
"""
import math

import torch


class TagNoise:
    def __init__(self, active, fps, device, generator, tags=("reach", "lift"), nudge_deg=(2.0, 3.0), nudge_s=(1.0, 2.0),
                 p_start=0.03, scale=1.0):
        self.active, self.fps, self.device, self.gen = active.float(), fps, device, generator
        self.tags, self.nudge_deg, self.nudge_s, self.p_start, self.scale = set(tags), nudge_deg, nudge_s, p_start, scale
        self.n = None

    def start(self, n):
        self.n = n
        dev = self.device
        self.left = torch.zeros(n, device=dev)           # ticks left in the running bump
        self.length = torch.ones(n, device=dev)
        self.amp = torch.zeros(n, 7, device=dev)
        self.count = torch.zeros(n, dtype=torch.long, device=dev)
        self.ticks_on = torch.zeros(n, dtype=torch.long, device=dev)

    def offset(self, tags):
        """(N, 7) rad to add to the executed arm targets this tick; tags: list of the envs' current skill tags."""
        if self.scale == 0.0 or self.n is None:
            return None
        dev, n = self.device, self.n
        allowed = torch.tensor([t in self.tags for t in tags], device=dev)
        g = lambda *s: torch.rand(*s, device=dev, generator=self.gen)
        start = allowed & (self.left <= 0) & (g(n) < self.p_start)
        if start.any():
            length = (self.fps * (self.nudge_s[0] + g(n) * (self.nudge_s[1] - self.nudge_s[0]))).round().clamp(min=2)
            direction = torch.randn(n, 7, device=dev, generator=self.gen) * self.active
            direction = direction / direction.abs().amax(-1, keepdim=True).clamp(min=1e-6)
            peak = torch.deg2rad(self.nudge_deg[0] + g(n) * (self.nudge_deg[1] - self.nudge_deg[0]))
            self.length = torch.where(start, length, self.length)
            self.left = torch.where(start, length, self.left)
            self.amp = torch.where(start[:, None], direction * peak[:, None], self.amp)
            self.count += start.long()
        running = (self.left > 0) & allowed
        x = 1 - (self.left / self.length).clamp(0, 1)
        bump = 0.5 * (1 - torch.cos(2 * math.pi * x))
        off = bump[:, None] * self.amp * running.float()[:, None] * self.scale
        self.left = torch.where(running, self.left - 1, self.left)
        self.ticks_on += running.long()
        return off

    def info(self, i):
        return {"bumps": int(self.count[i]), "ticks_perturbed": int(self.ticks_on[i]), "scale": self.scale,
                "tags": sorted(self.tags)}


class InducedMiss:
    def __init__(self, n, device, generator, p_miss=0.0, dz_m=(0.025, 0.035), lateral_m=0.01):
        self.n, self.device, self.gen = n, device, generator
        self.p_miss, self.dz_m, self.lateral_m = p_miss, dz_m, lateral_m

    def start(self):
        dev, n = self.device, self.n
        g = lambda *s: torch.rand(*s, device=dev, generator=self.gen)
        self.chosen = g(n) < self.p_miss
        ang = g(n) * 2 * math.pi
        self.offset = torch.stack([self.lateral_m * ang.cos(), self.lateral_m * ang.sin(),
                                   self.dz_m[0] + g(n) * (self.dz_m[1] - self.dz_m[0])], -1) * self.chosen[:, None]
        self.armed = self.chosen.clone()          # only the first close of the episode is perturbed
        self.in_close = torch.zeros(n, dtype=torch.bool, device=dev)
        self.tick_first = torch.full((n,), -1, dtype=torch.long, device=dev)

    def perturbed_target(self, pos, tags, tick):
        """pos (N, 3) world clean target -> executed target; None if nothing is perturbed this tick."""
        if self.p_miss == 0.0:
            return None
        close = torch.tensor([t == "close" for t in tags], device=self.device)
        # armed until the first close ends; afterwards never again
        ended = self.in_close & ~close
        self.armed &= ~ended
        self.in_close = close
        act = self.armed & close
        if not act.any():
            return None
        first = act & (self.tick_first < 0)
        self.tick_first = torch.where(first, torch.full_like(self.tick_first, tick), self.tick_first)
        return pos + self.offset * act[:, None].float()

    def info(self, i):
        return {"induced_miss": bool(self.chosen[i]), "induced_miss_tick": int(self.tick_first[i]),
                "offset_m": [round(float(v), 4) for v in self.offset[i]]} if bool(self.chosen[i]) else {"induced_miss": False}
