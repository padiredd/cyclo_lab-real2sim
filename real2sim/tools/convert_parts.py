"""Convert the parts of a collect_parts.sh run to LeRobot datasets as they finish (host, LeRobot env).

    $LEROBOT_ENV/bin/python real2sim/tools/convert_parts.py --prefix region --parts 100 \
        --task "pick up the lime green block with the left arm" [--max_parallel 4] [--watch]

Part p = data_local/sim_demos/<prefix>_pNNN, finished when data_local/logs/<prefix>_pNNN.log has "[COLLECT] done".
Each finished part becomes data_local/lerobot/<prefix>_parts/pNNN via to_lerobot.py (3 cameras stretched to 240x240,
failed episodes left out, the settings of the 3-camera policies; change with --to_lerobot_args). A part that finished
with no successes has no index.json and is skipped. With --watch it rescans every minute until all parts are converted.
Merge the parts afterwards with merge_lerobot.py.
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--prefix", required=True)
ap.add_argument("--parts", type=int, required=True, help="number of parts (1..N)")
ap.add_argument("--task", required=True, help="task string stored in the dataset")
ap.add_argument("--max_parallel", type=int, default=4)
ap.add_argument("--watch", action="store_true", help="keep rescanning until every part is converted")
ap.add_argument("--to_lerobot_args", default="--with_head --resize 240 240", help="extra to_lerobot.py arguments")
a = ap.parse_args()

src_root, log_root = REPO / "data_local/sim_demos", REPO / "data_local/logs"
out_root = REPO / f"data_local/lerobot/{a.prefix}_parts"
(out_root / "logs").mkdir(parents=True, exist_ok=True)


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with open(out_root / "convert_parts.log", "a") as f:
        f.write(line + "\n")


def convert(n):
    src, dst = src_root / f"{a.prefix}_{n}", out_root / n
    cmd = [sys.executable, str(REPO / "real2sim/tools/to_lerobot.py"), "--src", str(src), "--out", str(dst),
           "--repo_id", f"local/{a.prefix}_{n}", "--task", a.task, *a.to_lerobot_args.split()]
    with open(out_root / "logs" / f"{n}.log", "w") as f:
        ok = subprocess.run(["nice", "-n", "10", *cmd], stdout=f, stderr=subprocess.STDOUT).returncode == 0
    (out_root / "logs" / f"{n}.{'done' if ok else 'failed'}").touch()
    log(f"{'done' if ok else 'FAILED'} {n}")


def pending():
    """parts not converted yet, and the subset that is ready (collection finished)."""
    todo, ready = [], []
    for p in range(1, a.parts + 1):
        n = f"p{p:03d}"
        if (out_root / "logs" / f"{n}.done").exists() or (out_root / "logs" / f"{n}.empty").exists():
            continue
        todo.append(n)
        part_log = log_root / f"{a.prefix}_{n}.log"
        if part_log.exists() and "[COLLECT] done" in part_log.read_text(errors="replace"):
            if not (src_root / f"{a.prefix}_{n}" / "index.json").exists():
                (out_root / "logs" / f"{n}.empty").touch(); log(f"skip {n}: finished with no successes"); todo.pop()
            elif not (out_root / "logs" / f"{n}.failed").exists():
                ready.append(n)
    return todo, ready


log(f"start: {a.prefix} parts 1-{a.parts}, {a.max_parallel} in parallel")
with ThreadPoolExecutor(a.max_parallel) as pool:
    started = set()
    while True:
        todo, ready = pending()
        for n in ready:
            if n not in started:
                started.add(n); log(f"convert {n}"); pool.submit(convert, n)
        if not todo or not a.watch:
            break
        time.sleep(60)
left = pending()[0]
log("finished" if not left else f"{len(left)} parts not converted yet (rerun, or use --watch)")
