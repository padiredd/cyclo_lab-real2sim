"""HandoverQueue with its defaults must give the same targets as the robot's queue (RobotChunkQueue), tick for tick.
Both are fed the same made-up policy (a smooth path that depends on the tick, plus noise per call) on the CPU.
Also prints what each switch does to one hand-over, as a sanity check of the variants.

    cd <repo> && <lerobot env>/bin/python real2sim/tasks/toy_throw/handover_check/check_equivalence.py
"""
import sys

import torch

sys.path.insert(0, ".")
from real2sim.common.policy.deploy_queue import RobotChunkQueue  # noqa: E402
from real2sim.tasks.toy_throw.handover_check.handover_queue import META, HandoverQueue  # noqa: E402

N, A, H, KEEP, STEPS = 5, 8, 64, 32, 300


def make_predict(seed, lag=0.0):
    """A policy whose chunk index i at tick t is path(t + i - lag) + small noise; `lag` in ticks = a chunk that is behind."""
    g = torch.Generator().manual_seed(seed)
    clock = {"t": 0}
    w = torch.linspace(0.05, 0.25, A)

    def predict(ids):
        tt = clock["t"] + torch.arange(H, dtype=torch.float32)[None, :, None] - lag + ids[:, None, None] * 3.0
        return torch.sin(w * tt) + 0.01 * torch.randn(len(ids), H, A, generator=g)
    return predict, clock


def run(cls, **kw):
    full, clock = make_predict(0)
    predict = full if cls is HandoverQueue else (lambda ids: full(ids)[:, :KEEP])   # the robot queue takes 32 steps
    q = cls(N, "cpu", A, predict, STEPS, horizon=H, keep=KEEP, **kw)
    out = []
    for t in range(STEPS):
        clock["t"] = t
        tg, nx = q.actions(t)
        out.append(torch.stack([tg, nx]))
        q.advance()
    return torch.stack(out), q


ref, q0 = run(RobotChunkQueue)
new, q1 = run(HandoverQueue, log=True)
print(f"defaults vs RobotChunkQueue: max |difference| {float((ref - new).abs().max()):.2e}, chunks {q0.chunks.tolist()} "
      f"vs {q1.chunks.tolist()}")
assert torch.equal(ref, new) and torch.equal(q0.chunks, q1.chunks)
r = q1.records(0)
assert r["chunk"].shape[1:] == (H, A) and r["meta"].shape[1] == len(META)
print("log of env 0, first hand-overs:", META)
print(r["meta"][:4])

for name, kw in [("per_env", dict(per_env=True)), ("time index", dict(match="time", per_env=True)),
                 ("time index, no blend", dict(match="time", blend=False, per_env=True)),
                 ("segment match on dims 0-6", dict(match="seg", match_dims=range(7), per_env=True)),
                 ("no latency", dict(latency_s=0.0, per_env=True))]:
    out, q = run(HandoverQueue, log=True, **kw)
    m = q.records(0)["meta"][1:]
    step = (out[1:, 0] - out[:-1, 0]).abs().max()
    print(f"{name:28s} chunks {int(q.chunks[0]):2d}, remaining at arrival {m[:, 2].min()}-{m[:, 2].max()}, j - (e - 1) "
          f"{(m[:, 6] - m[:, 3] + 1).min():+d}..{(m[:, 6] - m[:, 3] + 1).max():+d}, largest target step {float(step):.3f}")
print("ok")
