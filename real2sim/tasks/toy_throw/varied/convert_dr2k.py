"""Convert the 2k visual-DR toy-throw collection (data_local/sim_demos/toy_throw_dr2k/g<GPU>_c<NN>/episode_NNNNNN, from
data_local/logs/collect_dr2k.sh) to one LeRobot set with exactly --n successes, as the earlier sets: 3 cameras (left wrist,
right wrist, head) stretched to 240 x 240, failures left out (real2sim/tools/to_lerobot.py, merge_lerobot.py).

Chunks are taken in collection order (chunk index, then GPU) and the last one is cut so the total is exactly --n.
Each chunk gets a staging folder with the index.json + episode_NNNN links that to_lerobot.py reads.
    $LEROBOT_ENV/bin/python real2sim/tasks/toy_throw/varied/convert_dr2k.py [--n 2000] [--parallel 8]
"""
import argparse, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data_local/sim_demos/toy_throw_dr2k")
ap.add_argument("--stage", default="data_local/sim_demos/toy_throw_dr2k_stage")
ap.add_argument("--parts", default="data_local/lerobot/toy_throw_dr2k_parts")
ap.add_argument("--out", default="data_local/lerobot/toy-throw-visual-2k-3cam")
ap.add_argument("--repo_id", default="padiredd/Toy_throw_visual_2k")
ap.add_argument("--task", default="pick up the panda with the left arm and throw it underhand into the basket")
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--parallel", type=int, default=8)
a = ap.parse_args()
os.chdir(REPO)
py = sys.executable


def key(name):                          # g<GPU>_c<NN> -> (NN, GPU): collection order
    g, c = re.match(r"g(\d+)_c(\d+)$", name).groups()
    return int(c), int(g)


chunks = sorted((p.name for p in Path(a.src).iterdir() if re.match(r"g\d+_c\d+$", p.name)), key=key)
plan, total = [], 0
for ch in chunks:
    eps = sorted(Path(a.src, ch).glob("episode_*"))
    rows = [{"episode": i, "success": bool(json.load(open(e / "meta.json"))["success"]), "src": str(e)} for i, e in enumerate(eps)]
    succ = sum(r["success"] for r in rows)
    take = min(succ, a.n - total)
    if take <= 0:
        break
    stage = Path(a.stage, ch)
    stage.mkdir(parents=True, exist_ok=True)
    for r in rows:
        link = stage / f"episode_{r['episode']:04d}"
        if not link.exists():
            link.symlink_to(os.path.relpath(r["src"], stage))
    json.dump({"config": {"scene": {"fps": 15}}, "episodes": rows}, open(stage / "index.json", "w"), indent=1)
    plan.append((ch, take, succ))
    total += take
print(f"[CONVERT] {len(plan)} chunks, {total} successes: " + ", ".join(f"{c} {t}/{s}" for c, t, s in plan), flush=True)
assert total == a.n, f"only {total} successes"


def convert(item):
    ch, take, succ = item
    out = Path(a.parts, ch)
    if (out / "meta/info.json").exists():
        return ch, "exists"
    cmd = [py, "real2sim/tools/to_lerobot.py", "--src", str(Path(a.stage, ch)), "--out", str(out), "--repo_id",
           f"local/toy_throw_dr2k_{ch}", "--task", a.task, "--with_head", "--resize", "240", "240", "--overwrite"]
    if take < succ:
        cmd += ["--max_episodes", str(take)]
    with open(Path(a.parts, f"{ch}.convert.log"), "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"[CONVERT] {ch}: {'ok' if rc == 0 else f'FAILED rc {rc}'} ({take} episodes)", flush=True)
    return ch, rc


Path(a.parts).mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(a.parallel) as ex:
    res = list(ex.map(convert, plan))
bad = [c for c, r in res if r not in (0, "exists")]
assert not bad, f"failed chunks: {bad}"
cmd = [py, "real2sim/tools/merge_lerobot.py", *[str(Path(a.parts, c)) for c, _, _ in plan], "--out", a.out, "--repo_id", a.repo_id]
print("[CONVERT] merging", flush=True)
rc = subprocess.run(cmd).returncode
print(f"[CONVERT] done (merge rc {rc}) -> {a.out}", flush=True)
