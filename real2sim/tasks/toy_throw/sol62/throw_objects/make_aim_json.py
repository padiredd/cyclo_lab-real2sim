"""From a collect_throw_yb.py --grid_check run, where each grid swing lands the thrown object -> aim JSON for --aim_json.

    python3 make_aim_json.py <grid_check.json> <out aim.json>

Per plan: the mean point where the object came down through the container's mid-rim height (cross); if it never did,
where it came to rest. Prints the spread of the repeats and how many were already in the container.
"""
import json
import math
import sys
from collections import defaultdict

rows = json.load(open(sys.argv[1]))
by = defaultdict(list)
for r in rows:
    by[r["plan"]].append(r)
aim, spread = {}, []
print(f"{'plan':48s} n  in  safe  landing x, y (mean)   spread cm  plan target")
for plan, rs in sorted(by.items()):
    pts = [(r["cross"][0], r["cross"][1]) if not math.isnan(r["cross"][0]) else (r["rest"][0], r["rest"][1]) for r in rs]
    mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    sp = max(math.hypot(p[0] - mx, p[1] - my) for p in pts)
    spread.append(sp)
    aim[plan] = [round(mx, 4), round(my, 4)]
    print(f"{plan.split('/')[-2]:48s} {len(rs)}  {sum(r['in_basket'] for r in rs)}   {sum(r['safe'] for r in rs)}     "
          f"({mx:.3f}, {my:+.3f})        {100 * sp:4.1f}     {rs[0]['target']}")
json.dump(aim, open(sys.argv[2], "w"), indent=1)
n = len(rows)
print(f"{n} throws: in the container at the plan target {sum(r['in_basket'] for r in rows)}, safe {sum(r['safe'] for r in rows)}; "
      f"max repeat spread {100 * max(spread):.1f} cm -> {sys.argv[2]}")
