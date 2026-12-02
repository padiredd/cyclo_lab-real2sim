"""Does the arm stutter where one action chunk hands over to the next? Reads the --tick_log of a collect_throw_yb.py
policy eval (per physics step: left arm + gripper command, joint positions / velocities; per tick: chunk number).

Per episode:
  release   first tick the gripper command opens after the grasp (command < 0.7 after > 1.0)
  swing     the ticks around the speed peak next to the release where the arm's peak joint speed is > 20 % of that peak
  joins     ticks where a new chunk starts; in the sync loop with --sync_drop_last the tick before a join holds the
            last target (the robot runtime's interpolation stops one tick short)
  dips      interior speed minima in the swing: the measured peak joint speed falls >= DEPTH below the running maximum
            before it and climbs back >= DEPTH above the dip after it (a smooth swing has none)
A dip is put down to a join if it starts within the join's reach: from the hold tick to JOIN_REACH ticks after the join
(the arm follows its targets ~110 ms late in the 'delay' model).

    <lerobot env>/bin/python real2sim/tasks/toy_throw/eval/chunk_join_check.py <ticklog.npz> [--summary summary.json] [--json out.json]
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("ticklog")
ap.add_argument("--summary", default=None, help="the eval's summary.json (adds in-bowl / safe per episode)")
ap.add_argument("--json", default=None, help="write the per-episode results here")
ap.add_argument("--depth", type=float, default=0.25, help="dip depth, fraction of the speed before the dip")
ap.add_argument("--join_reach", type=int, default=4, help="ticks after a join that a dip can still be put down to it")
a = ap.parse_args()

L = np.load(a.ticklog)
SUB, FPS, DT = int(L["sub"]), int(L["fps"]), float(L["physics_dt"])
ids = sorted({int(k.split("_")[1]) for k in L.files if k.startswith("cmd_")})
summ = {r["id"]: r for r in json.load(open(a.summary))["rows"]} if a.summary else {}


def dips(s, lo, hi, depth):
    """Interior dips of speed s (per physics step) between steps lo..hi: (start, bottom, end) step indices."""
    out, k = [], lo
    while k < hi:
        peak = k
        while k < hi and s[k + 1] >= s[k]:
            k += 1
        peak = k                                            # local max
        b = peak
        while b < hi and s[b + 1] <= s[b]:
            b += 1                                          # local min after it
        r = b
        while r < hi and s[r + 1] >= s[r]:
            r += 1                                          # next local max
        if b > peak and r > b and s[b] <= (1 - depth) * s[peak] and s[r] >= s[b] / (1 - depth):
            out.append((peak, b, r))
        k = max(b, k + 1)
    return out


rows = []
for i in ids:
    cmd, qd, chunk = L[f"cmd_{i:02d}"], L[f"qd_{i:02d}"], L[f"chunk_{i:02d}"]
    T = len(chunk)
    spd = np.abs(qd).max(1)                                  # measured peak joint speed per physics step (rad/s)
    spd_t = spd.reshape(T, SUB).mean(1)                      # per tick
    grip = cmd[:, 7]
    closed = np.where(grip > 1.0)[0]
    after = closed[-1] + 1 if len(closed) else None          # the command is interpolated within a tick: look a tick on
    rel = after // SUB if after is not None and after + SUB <= len(grip) and grip[after:after + SUB].min() < 0.7 else None
    joins = [t for t in range(1, T) if chunk[t] != chunk[t - 1]]
    row = dict(id=i, release_tick=rel, joins=joins)
    if rel is None:
        row.update(swing=None, note="no release")
        rows.append(row)
        continue
    w0, w1 = max(0, rel - 15), min(T - 1, rel + 5)
    pk = w0 + int(np.argmax(spd_t[w0:w1 + 1]))
    thr = 0.2 * spd_t[pk]
    s0 = pk
    while s0 > 0 and spd_t[s0 - 1] > thr:
        s0 -= 1
    s1 = pk
    while s1 < T - 1 and spd_t[s1 + 1] > thr:
        s1 += 1
    in_swing = [t for t in joins if s0 - 1 <= t <= s1 + 1 or s0 <= t - 1 <= s1]     # join or its hold tick in the swing
    d = dips(spd, s0 * SUB, (s1 + 1) * SUB - 1, a.depth)
    dl = []
    for p_, b_, r_ in d:
        tick = p_ // SUB
        near = [t for t in joins if t - 1 <= tick <= t + a.join_reach]
        dl.append(dict(tick=int(tick), t_s=round(p_ * DT, 3), from_speed=round(float(spd[p_]), 2),
                       to_speed=round(float(spd[b_]), 2), drop_pct=round(100 * (1 - spd[b_] / spd[p_]), 0),
                       join=near[0] if near else None))
    jstat = []
    for t in in_swing:                                       # what the command does at the join
        h = t - 1
        old_step = np.abs(cmd[h * SUB - 1, :7] - cmd[(h - 1) * SUB - 1, :7]).max() if h >= 2 else np.nan
        jump = np.abs(cmd[t * SUB, :7] - cmd[t * SUB - 1, :7]).max()            # first physics step of the new chunk
        jstat.append(dict(join_tick=t, hold_tick=h, tick_step_before=round(float(old_step), 3),
                          jump_at_join=round(float(jump), 3),
                          speed_before=round(float(spd_t[h - 1]), 2), speed_hold_to_join2=[round(float(v), 2) for v in spd_t[h:t + 3]]))
    row.update(swing=[s0, s1], swing_peak_tick=pk, swing_peak_speed=round(float(spd_t[pk]), 2),
               joins_in_swing=in_swing, join_detail=jstat, dips=dl)
    if i in summ:
        row.update(in_bowl=summ[i]["in_basket"], safe=summ[i]["safe"])
    rows.append(row)

# ---- report
n = len(rows)
sw = [r for r in rows if r.get("swing")]
with_join = [r for r in sw if r["joins_in_swing"]]
with_dip = [r for r in sw if r["dips"]]
dip_at_join = [r for r in sw if any(d_["join"] is not None for d_ in r["dips"])]
dip_no_join = [r for r in sw if any(d_["join"] is None for d_ in r["dips"])]
print(f"{n} episodes, {len(sw)} with a release; chunk joins at ticks {rows[0]['joins'][:6]}...")
print(f"swing (fast part) {np.median([r['swing'][1] - r['swing'][0] + 1 for r in sw]):.0f} ticks median; "
      f"peak joint speed {np.median([r['swing_peak_speed'] for r in sw]):.2f} rad/s median")
print(f"episodes with a chunk join in the swing: {len(with_join)} ({[r['id'] for r in with_join]})")
print(f"episodes with a speed dip >= {100 * a.depth:.0f} % in the swing: {len(with_dip)}; at a join: {len(dip_at_join)} "
      f"({[r['id'] for r in dip_at_join]}); away from joins: {len(dip_no_join)} ({[r['id'] for r in dip_no_join]})")
for r in sw:
    print(f"ep {r['id']:02d}: release {r['release_tick']}, swing ticks {r['swing'][0]}-{r['swing'][1]} (peak "
          f"{r['swing_peak_speed']} rad/s), joins in swing {r['joins_in_swing']}, dips "
          + ("; ".join(f"t{d_['tick']} {d_['from_speed']}->{d_['to_speed']} (-{d_['drop_pct']:.0f} %)"
                       + (f" at join {d_['join']}" if d_['join'] is not None else "") for d_ in r["dips"]) or "none")
          + (f"  [{'in' if r['in_bowl'] else 'miss'}{'' if r['safe'] else ', unsafe'}]" if "in_bowl" in r else ""))
    for j in r["join_detail"]:
        print(f"      join {j['join_tick']}: hold tick {j['hold_tick']}, command step before {j['tick_step_before']} rad/tick, "
              f"jump at join {j['jump_at_join']} rad, speed {j['speed_before']} -> {j['speed_hold_to_join2']}")

# ---- every join, anywhere in the episode: what the command does at it and the arm's peak joint acceleration there
print("\njoins while the command moves (> 0.02 rad per tick in the tick before the hold):")
print("  m = command motion per tick (rad, largest joint); acc = measured peak joint acceleration, hold tick to join + 3")
moving, still = [], []
for i in ids:
    cmd, qd, chunk = L[f"cmd_{i:02d}"], L[f"qd_{i:02d}"], L[f"chunk_{i:02d}"]
    T = len(chunk)
    tgt = cmd[SUB - 1::SUB, :7]                                       # the target at the end of each tick
    m = np.r_[0, np.abs(np.diff(tgt, axis=0)).max(1)]                 # m[k] = command motion during tick k
    acc = np.r_[0, np.abs(np.diff(qd, axis=0)).max(1) / DT].reshape(T, SUB).max(1)
    rel = next((r["release_tick"] for r in rows if r["id"] == i), None)
    for t in [t for t in range(2, T - 4) if chunk[t] != chunk[t - 1]]:
        h = t - 1
        rec = (i, t, m[h - 1], m[h], m[t], float(acc[h:t + 4].max()), rel)
        (moving if m[h - 1] > 0.02 else still).append(rec)
for i, t, mb, mh, mj, ac, rel in moving:
    print(f"  ep {i:02d} join {t}" + (f" (release {t - rel:+d})" if rel is not None else "")
          + f": m before {mb:.3f}, hold tick {mh:.3f}, join tick {mj:.3f} | acc {ac:.0f} rad/s^2")
if still:
    sa = np.array([r[5] for r in still])
    print(f"  other {len(still)} joins (command still or slow): acc median {np.median(sa):.0f}, 95th percentile "
          f"{np.percentile(sa, 95):.0f} rad/s^2")
if a.json:
    json.dump(dict(episodes=rows, moving_joins=[dict(id=r[0], join=r[1], m_before=r[2], m_hold=r[3], m_join=r[4], acc=r[5])
                                                for r in moving]), open(a.json, "w"), indent=1, default=float)
