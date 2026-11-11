"""Merge several collected sets (parts of one collection run with different seeds) into one set: episode dirs are
renumbered in order, index.json concatenated (every top-level field of the first part's index, e.g. config/args/tags;
status_counts summed; per-episode 'part' and 'part_episode' added). Works for every task's collector. Hard-links the
episode files (same filesystem), so the parts stay valid.
Usage (host): python3 real2sim/tools/merge_sets.py --out data_local/sim_demos/<name> data_local/sim_demos/<part1> <part2> ...
"""
import argparse
import json
import os
import shutil

ap = argparse.ArgumentParser()
ap.add_argument("parts", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--successful_only", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=False)
index = None
episodes = []
n = 0
for part in a.parts:
    idx = json.load(open(os.path.join(part, "index.json")))
    if index is None:
        index = {k: v for k, v in idx.items() if k not in ("episodes", "status_counts")}
        index.update(merged_from=[], episodes=episodes)
    index["merged_from"].append({"part": part, "args": idx.get("args"), "episodes": len(idx["episodes"])})
    for status, count in idx.get("status_counts", {}).items():
        index.setdefault("status_counts", {})[status] = index.get("status_counts", {}).get(status, 0) + count
    for e in idx["episodes"]:
        if a.successful_only and not e.get("success", True):
            continue
        src = os.path.join(part, f"episode_{e['episode']:04d}")
        dst = os.path.join(a.out, f"episode_{n:04d}")
        os.makedirs(dst)
        for f in os.listdir(src):
            try:
                os.link(os.path.join(src, f), os.path.join(dst, f))
            except OSError:
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        meta_path = os.path.join(dst, "meta.json")
        meta = json.load(open(meta_path))
        meta.update(part=os.path.basename(part), part_episode=e["episode"], episode=n)
        os.unlink(meta_path)
        json.dump(meta, open(meta_path, "w"), indent=1)
        episodes.append({**e, "part": os.path.basename(part), "part_episode": e["episode"], "episode": n})
        n += 1
json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
succ = sum(1 for e in episodes if e.get("success", True))
print(f"{a.out}: {n} episodes ({succ} successful) from {len(a.parts)} parts")
