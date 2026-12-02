"""Read the hand-over ablation runs (run_ablation.sh): how does the commanded swing look, and what did each chunk
hand-over inside the swing do? One row per variant, optionally one line per episode / hand-over.

Per episode (from the tick log: the commanded left arm + gripper, 15 Hz; entry k = the target at the start of tick k):
  grasp / release   first tick the gripper command is > 1.0 / the first tick after it that it is < 0.7
  swing             around the fastest commanded tick near the release: the swing joint = the arm joint that travels
                    most there; the swing = first .. last tick its speed in the swing direction is > 1 rad/s
  back (rad)        the largest backward travel of the swing joint's command inside the swing (0 for a smooth swing)
  class             rewind  back > 0.10 rad            (the arm is told to go back, then forward again)
                    stall   a tick slower than 30 % of both neighbours, which are > 1 rad/s (stop-and-go)
                    spike   peak > 4.2 rad/s (the sync loop's swings peak at 1.4-3.7): a catch-up after a hand-over
                    clean   none of these
  peak              the highest commanded swing-joint speed
  jerky             episodes the safety gate flags for commanded acceleration (summary.json "why")
Per hand-over whose first appended action falls in the swing (from handover.npz):
  rem      queue left (ticks) when the chunk arrived;  age = ticks between its observation and its first action run
  off      j - (e - 1): how far the nearest-pose search moved from the time index (0 = time-aligned)
  lag      ticks the new chunk is behind (+) or ahead (-) of the plan being executed: the shift that best lays the new
           chunk (arm joints, by time index) over the queue + the old chunk's unexecuted tail
  gap      swing-joint position of the new chunk at the time index of the queue's end minus the last queued action, in
           the swing direction (rad): < 0 = a time-indexed append would step back by this much
  c-m      commanded minus measured swing-joint position at the observation (rad, swing direction): the tracking lag
           the policy sees

    <lerobot env>/bin/python real2sim/tasks/toy_throw/handover_check/analyse.py [variant ...] [--episodes] [--json out.json]
"""
import argparse
import json
import os

import numpy as np

ROOT = "data_local/outputs/real2sim/tasks/toy_throw/handover_check"
ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="*", help="folders under " + ROOT + " (or paths); default: all found")
ap.add_argument("--episodes", action="store_true", help="one line per episode and per in-swing hand-over")
ap.add_argument("--json", default=None)
ap.add_argument("--back", type=float, default=0.10, help="rad of backward command travel that counts as a rewind")
a = ap.parse_args()
names = a.variants or sorted(d for d in os.listdir(ROOT) if os.path.exists(f"{ROOT}/{d}/summary.json"))


def swing(X):
    """X (T, 8) commanded timeline -> dict(t0, rel, pk, jd, sgn, lo, hi, back, peak, cls) or None (never grasped)."""
    arm, g = X[:, :7], X[:, 7]
    closed = np.where(g > 1.0)[0]
    if not len(closed):
        return None
    t0 = int(closed[0])
    after = np.where(g[t0:] < 0.7)[0]
    rel = t0 + int(after[0]) if len(after) else None
    sp = np.abs(np.diff(arm, axis=0)).max(1) * 15                      # sp[k]: fastest joint between entries k, k + 1
    s0, s1 = (max(t0, rel - 25), min(len(sp), rel + 10)) if rel is not None else (t0, len(sp))
    pk = s0 + int(np.argmax(sp[s0:s1]))
    wa, wb = max(1, pk - 14), min(len(arm) - 1, pk + 14)
    jd = int(np.argmax(np.ptp(arm[wa:wb + 1], axis=0)))
    x = arm[:, jd]
    sgn = 1.0 if x[wb] >= x[wa] else -1.0
    w = np.diff(x)[wa:wb] * 15 * sgn                                   # w[k]: swing-joint speed leaving entry wa + k
    fast = np.where(w > 1.0)[0]
    if not len(fast):
        return dict(t0=t0, rel=rel, pk=pk, jd=jd, sgn=sgn, lo=pk, hi=pk, back=0.0, peak=float(w.max()), cls="clean")
    lo, hi = wa + int(fast[0]), wa + int(fast[-1]) + 1                 # entries lo .. hi span the swing
    xs = x[lo:hi + 1] * sgn
    back = float((np.maximum.accumulate(xs) - xs).max())
    ws = w[fast[0]:fast[-1] + 1]
    stall = any(ws[k - 1] > 1.0 and ws[k + 1] > 1.0 and ws[k] < 0.3 * min(ws[k - 1], ws[k + 1]) for k in range(1, len(ws) - 1))
    cls = "rewind" if back > a.back else ("stall" if stall else ("spike" if ws.max() > 4.2 else "clean"))
    return dict(t0=t0, rel=rel, pk=pk, jd=jd, sgn=sgn, lo=lo, hi=hi, back=back, peak=float(ws.max()), cls=cls)


def plan_lag(c, t_obs, plan, lo, hi, span=12):
    """Shift d (ticks) that best lays chunk c (by time index: c[i] at tick t_obs + i) over `plan` (entry k = tick k) on
    the arm joints, scored over the ticks lo..hi (the swing): c[i] ~ plan[t_obs + i - d]. d > 0: the chunk is behind."""
    best = (None, 1e9)
    res0 = None
    for d in range(-span, span + 1):
        ks = np.arange(max(lo, t_obs + max(0, d)), min(hi, t_obs + len(c) - 1) + 1)     # plan ticks compared
        ks = ks[(ks - d >= 0) & (ks - d < len(plan)) & (ks - t_obs < len(c))]
        if len(ks) < 4:
            continue
        r = float(np.linalg.norm(c[ks - t_obs, :7] - plan[ks - d, :7], axis=1).mean())
        if d == 0:
            res0 = r
        if r < best[1]:
            best = (d, r)
    return best[0], best[1], res0


out = {}
CLASSES = ("clean", "spike", "stall", "rewind")
print(f"{'variant':13s} {'in':>3s} {'safe':>4s} {'jerky':>5s} | {'clean':>5s} {'spike':>5s} {'stall':>5s} {'rewind':>6s} | {'back mean/max':>13s} {'peak med':>8s} |"
      f" {'h-overs in swing':>16s} {'off':>9s} {'lag med (range)':>16s} {'gap med (min)':>14s}")
for name in names:
    D = name if os.path.exists(f"{name}/summary.json") else f"{ROOT}/{name}"
    S = json.load(open(f"{D}/summary.json"))
    rows = {r["id"]: r for r in S["rows"]}
    L = np.load(f"{D}/ticklog.npz")
    SUB = int(L["sub"])
    H = np.load(f"{D}/handover.npz") if os.path.exists(f"{D}/handover.npz") else None
    eps, hos = [], []
    for i in sorted(rows):
        cmd, q = L[f"cmd_{i:02d}"], L[f"q_{i:02d}"]
        T = cmd[SUB - 1::SUB]
        X = np.concatenate([cmd[:1], T[:-1]])          # X[k] = target at the start of tick k (X[0] ~ the first target)
        Qm = np.concatenate([q[:1], q[SUB - 1::SUB][:-1]])      # measured arm joints at the start of tick k
        sw = swing(X)
        if sw is None:
            eps.append(dict(id=i, cls="no grasp", back=0.0, peak=0.0, n_ho=0, in_basket=rows[i]["in_basket"], safe=rows[i]["safe"]))
            continue
        ep = dict(id=i, in_basket=rows[i]["in_basket"], safe=rows[i]["safe"], why=rows[i]["why"], n_ho=0,
                  **{k: sw[k] for k in ("cls", "back", "peak", "rel", "lo", "hi")}, joint=sw["jd"] + 1)
        if H is not None:
            meta, chunks, alast, queue = (H[f"{k}_{i:02d}"] for k in ("meta", "chunk", "a_last", "queue"))
            keep = int(H["keep"])
            prev = 0
            for h in range(1, len(meta)):
                t_obs, t_arr, rem, e, lo_, hi_, j, q0, n = (int(v) for v in meta[h][:9])
                if n and sw["lo"] - 1 <= q0 <= sw["hi"]:
                    p = meta[prev]                     # the plan: the queue so far + the previous chunk's unexecuted tail
                    p_end = int(p[9]) if len(p) > 9 else keep        # the previous chunk's kept part stopped before this index
                    tail = chunks[prev][p_end - 1:] if int(p[7]) + int(p[8]) == q0 else chunks[prev][:0]
                    plan = np.concatenate([queue[:q0], tail])
                    lag, res, res0 = plan_lag(chunks[h], t_obs, plan, sw["lo"] - 2, sw["hi"] + 4)
                    jd, sg = sw["jd"], sw["sgn"]
                    ie = min(max(e - 1, 0), chunks.shape[1] - 1)
                    hos.append(dict(ep=i, t_obs=t_obs, t_arrive=t_arr, q0=q0, rem=rem, age=q0 - t_obs, off=j - (e - 1), lag=lag,
                                    res=res, res0=res0, gap=float((chunks[h][ie, jd] - alast[h][jd]) * sg),
                                    cm=float((X[t_obs, jd] - Qm[t_obs, jd]) * sg), in_swing_at=q0 - sw["lo"],
                                    obs_in_swing=bool(sw["lo"] <= t_obs <= sw["hi"])))
                    ep["n_ho"] += 1
                if n:
                    prev = h
        eps.append(ep)
    n_cls = {c: sum(e_["cls"] == c for e_ in eps) for c in CLASSES}
    jerky = sum(any("jerky" in w_ for w_ in (r["why"] or [])) for r in rows.values())
    back = np.array([e_["back"] for e_ in eps])
    lags = np.array([h_["lag"] for h_ in hos if h_["lag"] is not None])
    gaps = np.array([h_["gap"] for h_ in hos])
    offs = np.array([h_["off"] for h_ in hos])
    print(f"{os.path.basename(name):13s} {S['in_basket']:3d} {S['safe']:4d} {jerky:5d} | {n_cls['clean']:5d} {n_cls['spike']:5d} {n_cls['stall']:5d} {n_cls['rewind']:6d} | "
          f"{back.mean():6.2f}/{back.max():5.2f}  {np.median([e_['peak'] for e_ in eps]):8.2f} | "
          + (f"{len(hos):3d} in {sum(e_['n_ho'] > 0 for e_ in eps):2d} eps    {offs.min():+3d}..{offs.max():+3d} "
             f"{np.median(lags):+5.1f} ({lags.min():+d}..{lags.max():+d}) {np.median(gaps):+6.2f} ({gaps.min():+.2f})"
             if len(hos) else "      (no hand-over log)"))
    if a.episodes:
        for e_ in eps:
            print(f"   ep {e_['id']:02d} {e_['cls']:7s} back {e_['back']:.2f} rad, peak {e_['peak']:.1f} rad/s, joint {e_.get('joint')}, "
                  f"swing {e_.get('lo')}-{e_.get('hi')}, release {e_.get('rel')}  {'IN ' if e_['in_basket'] else '-- '}"
                  f"{'safe' if e_['safe'] else 'UNSAFE ' + str(e_.get('why'))}")
            for h_ in (x for x in hos if x["ep"] == e_["id"]):
                print(f"        hand-over: obs {h_['t_obs']} ({'in' if h_['obs_in_swing'] else 'before'} swing), first action at "
                      f"{h_['q0']} (swing tick {h_['in_swing_at']:+d}), rem {h_['rem']}, age {h_['age']}, off {h_['off']:+d}, "
                      f"lag {h_['lag']}, gap {h_['gap']:+.2f} rad, c-m {h_['cm']:+.2f} rad")
    out[name] = dict(in_basket=S["in_basket"], safe=S["safe"], picked_up=S["picked_up"], jerky=jerky, classes=n_cls,
                     episodes=eps, handovers=hos)

# success by swing class, over all variants read
print("\nby swing class (all variants above):")
for c in CLASSES:
    es = [e_ for v in out.values() for e_ in v["episodes"] if e_["cls"] == c]
    if es:
        print(f"  {c:7s} {len(es):3d} episodes: in the bowl {sum(e_['in_basket'] for e_ in es):3d} "
              f"({100 * np.mean([e_['in_basket'] for e_ in es]):.0f} %), safe {sum(e_['safe'] for e_ in es):3d} "
              f"({100 * np.mean([e_['safe'] for e_ in es]):.0f} %)")
if a.json:
    json.dump(out, open(a.json, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("->", a.json)
