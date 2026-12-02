"""Does the robot's asynchronous chunk queue add jerk by itself? The demos' own actions are used as a PERFECT policy
(a request made at time t returns the demo's next 32 actions from t), fed through a port of the robot runtime's queue
(cyclo_intelligence action_chunk_processor.py + control_loop.py, branch tabletop-manip: refill when < 0.2 s + latency
is left, L2 splice within +-0.3 s of the expected index, linear interpolation 15 -> 100 Hz, 0.2 s blend from a CONSTANT
anchor). Any acceleration above the demo's own is then caused by the queue, not by the policy. No simulator, no GPU.
    /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python real2sim/tasks/toy_throw/eval/async_splice_check.py
"""
import argparse, glob, math

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="data_local/lerobot/toy-throw-visual-2k-3cam")
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--keep", type=int, default=32)
ap.add_argument("--policy", default=None,
                help="diffusion policy checkpoint: also run ITS chunks (DDIM 10, predicted from the demo's own frames, "
                     "so the arm is assumed to follow the demo) through the same queue, on --policy_episodes demos")
ap.add_argument("--policy_episodes", type=int, default=24)
a = ap.parse_args()
HZ, CHZ, ARMS = 15.0, 100.0, [i for i in range(16) if i not in (7, 15)]
df = pd.concat([pd.read_parquet(f, columns=["episode_index", "action"]) for f in sorted(glob.glob(f"{a.dataset}/data/*/*.parquet"))])
eps = [np.stack(g["action"].to_numpy()).astype(np.float64) for _, g in list(df.groupby("episode_index"))[:a.episodes]]


def interpolate(c):
    T = len(c)
    if T < 2:
        return c
    n = max(1, int(round((T - 1) / HZ * CHZ)))
    t = np.arange(n) / CHZ
    return np.stack([np.interp(t, np.arange(T) / HZ, c[:, d]) for d in range(c.shape[1])], 1)


def run(demo, latency, blend="constant", align=True, window_s=0.3, margin=0.2, chunk_at=None, keep=None, reserve_s=0.0,
        gate_speed=None):
    """The 100 Hz command stream the robot would publish. chunk_at(t): the policy's chunk for an observation at time t
    (default: the perfect policy = the demo's own next actions). blend: constant (the robot's) | none | moving (the
    old trajectory continued at its last velocity, cross-faded)."""
    keep = keep or a.keep       # gate_speed (rad/s) with reserve_s: the join is moved to the first point of the queue's
    if chunk_at is None:        # reserve where the arm is slower than that (a longer chunk, keep, provides the reserve)
        chunk_at = lambda tau: demo[np.clip(int(round(tau * HZ)) + np.arange(keep), 0, len(demo) - 1)]
    buf, out, joins = list(interpolate(chunk_at(0.0))), [], []
    pend, n = None, 0
    L, trig = int(round(latency * CHZ)), int(math.ceil((margin + latency + reserve_s) * CHZ))
    total = int(len(demo) / HZ * CHZ)
    while n < total:
        if pend is not None and n >= pend[1]:
            if gate_speed is not None and len(buf) > 12:
                b = np.array(buf)[:, ARMS]
                v = np.abs(np.diff(b, axis=0)).max(1) * CHZ
                j0 = max(6, len(buf) - int(reserve_s * CHZ))
                slow = [k for k in range(j0, len(buf) - 6) if v[k - 6:k + 6].max() < gate_speed]
                if slow:
                    del buf[slow[0]:]
            chunk, delay = chunk_at(pend[0] / CHZ), (n - pend[0] + len(buf)) / CHZ
            anchor = buf[-1] if buf else out[-1]
            prev = (buf[-2] if len(buf) > 1 else (out[-1] if buf else out[-2])) if (len(buf) + len(out)) > 1 else anchor
            if align:
                w = max(1, int(round(window_s * HZ)))
                e = int(round(delay * HZ))
                lo, hi = (0, min(w, len(chunk))) if e >= len(chunk) else (max(0, e - w), min(len(chunk), e + w + 1))
                best = lo + int(np.argmin(np.linalg.norm(chunk[lo:hi] - anchor, axis=1)))
                chunk = chunk[best + 1:] if best + 1 < len(chunk) else (chunk if e >= len(chunk) else chunk[:0])
            if len(chunk):
                c = interpolate(chunk)
                nb = min(20, len(c))
                for i in range(nb):
                    al = (i + 1) / (nb + 1)
                    if blend == "constant":
                        c[i] = (1 - al) * anchor + al * c[i]
                    elif blend == "moving":
                        c[i] = (1 - al) * (anchor + (anchor - prev) * (i + 1)) + al * c[i]
                joins.append(n + len(buf))
                buf += list(c)
            pend = None
        if pend is None and len(buf) < trig:
            pend = (n, n + max(1, L))
        if buf:
            out.append(buf.pop(0))
        elif out:
            out.append(out[-1])          # empty queue: nothing is published, the controller holds the last target
        n += 1
    return np.array(out), joins


def run_sync(demo, latency, chunk_fn=None, keep=None):
    """Synchronous mode: run a chunk to its end, hold while the next one is computed from the pose reached, repeat
    (the robot's sync request mode: no splice, the 0.2 s blend from the held pose). chunk_fn(k): chunk for demo frame k."""
    keep = keep or a.keep
    if chunk_fn is None:
        chunk_fn = lambda k: demo[np.clip(k + np.arange(keep), 0, len(demo) - 1)]
    out, k, anchor, stops = [], 0, None, []
    while k < len(demo) - 1:
        c = interpolate(chunk_fn(k))
        if anchor is not None:
            for i in range(min(20, len(c))):
                al = (i + 1) / 21
                c[i] = (1 - al) * anchor + al * c[i]
        out += list(c)
        stops.append(np.abs(c[-1] - c[-2])[ARMS].max() * CHZ)        # commanded speed when the chunk runs out
        anchor = c[-1]
        out += [anchor] * int(round(latency * CHZ))
        k += keep - 1
    return np.array(out), stops


def acc15(x100):          # the sim gate's measure: second difference of the commands at 15 Hz, arm joints, rad/s^2
    x = x100[np.round(np.arange(int(len(x100) / CHZ * HZ)) * CHZ / HZ).astype(int)][:, ARMS]
    return np.abs(x[2:] - 2 * x[1:-1] + x[:-2]).max() * HZ * HZ if len(x) > 2 else 0.0


vel100 = lambda x: np.abs(np.diff(x[:, ARMS], axis=0)).max() * CHZ
demo_acc = np.array([np.abs(d[2:, ARMS] - 2 * d[1:-1, ARMS] + d[:-2, ARMS]).max() * 225 for d in eps])
demo_vel = np.array([np.abs(np.diff(d[:, ARMS], axis=0)).max() * 15 for d in eps])
print(f"{len(eps)} demos: own peak acceleration median {np.median(demo_acc):.1f}, max {demo_acc.max():.1f} rad/s^2; peak speed "
      f"median {np.median(demo_vel):.2f}, max {demo_vel.max():.2f} rad/s")
print("perfect policy through the queue | peak accel median / 90 % / max (rad/s^2) | episodes over the gate's 40 | peak speed max (rad/s)")
for name, kw in (("robot queue, latency 0.6 s", dict(latency=0.6)),
                 ("robot queue, latency 0.3 s", dict(latency=0.3)),
                 ("robot queue, latency 0.1 s", dict(latency=0.1)),
                 ("latency 0.6 s, splice but NO blend", dict(latency=0.6, blend="none")),
                 ("latency 0.6 s, blend from a MOVING anchor", dict(latency=0.6, blend="moving")),
                 ("0.6 s, 64-step chunks, joins only < 0.5 rad/s", dict(latency=0.6, keep=64, reserve_s=2.13, gate_speed=0.5))):
    r = [run(d, **kw) for d in eps]
    acc = np.array([acc15(o) for o, _ in r])
    print(f"  {name:42s} | {np.median(acc):6.1f} / {np.percentile(acc, 90):6.1f} / {acc.max():6.1f} | "
          f"{int((acc > 40).sum()):3d} of {len(eps)} | {max(vel100(o) for o, _ in r):.2f}")

for lat in (0.6, 0.1):
    r = [run_sync(d, lat) for d in eps]
    acc = np.array([acc15(o) for o, _ in r])
    fast = sum(max(st[:-1], default=0) > 1.0 for _, st in r)
    print(f"  {'SYNC, latency %.1f s (hold between chunks)' % lat:42s} | {np.median(acc):6.1f} / {np.percentile(acc, 90):6.1f} / "
          f"{acc.max():6.1f} | {int((acc > 40).sum()):3d} of {len(eps)} | chunk ends while moving > 1 rad/s in {fast} episodes")

if a.policy:
    import pathlib, sys
    import torch
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from real2sim.common.policy.deploy_queue import deploy_state, widened_dims
    from real2sim.common.policy.sampler import DDIMSampler
    dev = "cuda"
    torch.manual_seed(0)
    sampler = DDIMSampler(a.policy, num_steps=10, device=dev, ddpm=False)
    pins = widened_dims(sampler)
    ids = list(range(a.policy_episodes))
    ds = LeRobotDataset("local/toy-throw-visual-2k-3cam", root=a.dataset, episodes=ids)
    ep_col = np.array(ds.hf_dataset["episode_index"])
    cache = {}

    def policy_chunk(ep, k, fresh, keep=None):
        """The DP's chunk for demo frame k (fresh noise per call, as on the robot; cached per call site)."""
        keep = keep or a.keep
        sampler.n_action_steps = keep
        key = (ep, k, fresh, keep)
        if key not in cache:
            idx = np.nonzero(ep_col == ep)[0]
            it = ds[int(idx[min(k, len(idx) - 1)])]
            st = deploy_state(it["observation.state"].to(dev)[None], sampler, pins)
            ims = [sampler.normalize_image(c, (it[c] * 255).round().to(torch.uint8).to(dev)[None].permute(0, 2, 3, 1))
                   for c in sampler.cfg.image_features]
            x = sampler.sample(sampler.encode(sampler.make_batch(st, ims)), torch.randn(1, *sampler.noise_shape, device=dev))
            cache[key] = sampler.unnormalize(x)[0, :keep].double().cpu().numpy()
        return cache[key]

    print(f"\nDIFFUSION POLICY chunks (DDIM 10, {a.policy}) on the frames of {len(ids)} demos, through the same queue")
    print("variant | peak accel median / 90 % / max (rad/s^2) | episodes over the gate's 40 | peak speed max (rad/s) | joins per episode")
    for name, kw in (("robot queue, latency 0.6 s", dict(latency=0.6)),
                     ("robot queue, latency 0.1 s", dict(latency=0.1)),
                     ("latency 0.6 s, splice but NO blend", dict(latency=0.6, blend="none")),
                     ("latency 0.6 s, blend from a MOVING anchor", dict(latency=0.6, blend="moving")),
                     ("0.6 s, 64-step chunks, joins only < 0.5 rad/s", dict(latency=0.6, keep=64, reserve_s=2.13, gate_speed=0.5)),
                     ("0.1 s, 64-step chunks, joins only < 0.5 rad/s", dict(latency=0.1, keep=64, reserve_s=2.13, gate_speed=0.5))):
        acc, vel, nj = [], [], []
        for ep in ids:
            calls = [0]

            def chunk_at(tau, ep=ep, calls=calls):
                calls[0] += 1
                return policy_chunk(ep, int(round(tau * HZ)), (name, calls[0]), kw.get("keep"))
            o, joins = run(eps[ep], chunk_at=chunk_at, **kw)
            acc.append(acc15(o)); vel.append(vel100(o)); nj.append(len(joins))
        acc = np.array(acc)
        print(f"  {name:42s} | {np.median(acc):6.1f} / {np.percentile(acc, 90):6.1f} / {acc.max():6.1f} | "
              f"{int((acc > 40).sum()):3d} of {len(ids)} | {max(vel):.2f} | {np.mean(nj):.1f}")
    for lat in (0.6, 0.1):
        acc, fast = [], 0
        for ep in ids:
            o, st = run_sync(eps[ep], lat, chunk_fn=lambda k, ep=ep: policy_chunk(ep, k, ("sync", lat)))
            acc.append(acc15(o)); fast += max(st[:-1], default=0) > 1.0
        acc = np.array(acc)
        print(f"  {'SYNC, latency %.1f s (hold between chunks)' % lat:42s} | {np.median(acc):6.1f} / {np.percentile(acc, 90):6.1f} / "
              f"{acc.max():6.1f} | {int((acc > 40).sum()):3d} of {len(ids)} | chunk ends while moving > 1 rad/s in {fast} episodes")
