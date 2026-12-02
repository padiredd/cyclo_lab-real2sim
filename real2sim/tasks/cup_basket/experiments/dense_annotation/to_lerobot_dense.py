"""Densely annotated raw set -> LeRobot dataset with the fork's two language columns filled.

1. real2sim/tools/to_lerobot.py converts the episodes (state, action, the three camera videos) as for every other set.
2. Each episode's dense.json language rows (annotate.py) are staged in the fork's own format and written into the
   parquet files by its LanguageColumnsWriter, after its StagingValidator has checked them:
       language_persistent   task rephrasings, plan, subtask, motion     (the row stays active until the next one)
       language_events       question-answer pairs, hand path ("trace")  (attached to one frame)
   The same writer serves `lerobot-annotate`, where a vision-language model guesses these rows from the video; here
   they come from the program and the simulator.
Per-frame number arrays (boxes, holder, progress) stay in each raw episode's dense_frames.npz.

Run with the LeRobot environment, from the repo root:
    /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python real2sim/tasks/cup_basket/experiments/dense_annotation/to_lerobot_dense.py \
        --src data_local/sim_demos/<name> --out data_local/lerobot/<dataset name>
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

from lerobot.annotations.steerable_pipeline.reader import iter_episodes
from lerobot.annotations.steerable_pipeline.staging import EpisodeStaging
from lerobot.annotations.steerable_pipeline.validator import StagingValidator
from lerobot.annotations.steerable_pipeline.writer import LanguageColumnsWriter

REPO = Path(__file__).resolve().parents[5]
TASK = "pick up the blue cup with the left hand, hand it to the right hand, and place it on the basket"
EVENT_STYLES = ("vqa", "trace")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include_failed", action="store_true")
    args = ap.parse_args()
    cmd = [sys.executable, str(REPO / "real2sim/tools/to_lerobot.py"), "--src", args.src, "--out", args.out, "--task", TASK,
           "--with_head", "--overwrite", "--repo_id", "local/" + os.path.basename(args.out)]
    subprocess.run(cmd + (["--include_failed"] if args.include_failed else []), check=True)

    index = json.load(open(os.path.join(args.src, "index.json")))
    source = [e["episode"] for e in index["episodes"] if e["success"] or args.include_failed]   # to_lerobot.py's order
    root = Path(args.out)
    records = list(iter_episodes(root))
    assert len(records) == len(source), f"{len(records)} dataset episodes for {len(source)} source episodes"
    staging_dir = root / ".annotate_staging"
    for rec in records:
        dense = json.load(open(os.path.join(args.src, f"episode_{source[rec.episode_index]:04d}", "dense.json")))
        ts = list(rec.frame_timestamps)
        assert len(ts) == dense["length"], f"episode {rec.episode_index}: {len(ts)} frames in the dataset, {dense['length']} annotated"
        rows = [{**{k: v for k, v in r.items() if k != "frame"}, "timestamp": float(ts[r["frame"]])} for r in dense["language_rows"]]
        st = EpisodeStaging(staging_dir, rec.episode_index)
        st.write("plan", [r for r in rows if r["style"] not in EVENT_STYLES])
        st.write("vqa", [r for r in rows if r["style"] in EVENT_STYLES])
    cams = tuple(k for k in json.load(open(root / "meta/info.json"))["features"] if k.startswith("observation.images."))
    report = StagingValidator(dataset_camera_keys=cams).validate(records, staging_dir)
    print("[LANG] validator:", report.summary(), flush=True)
    assert report.ok, "the fork's validator rejected the rows (see above)"
    LanguageColumnsWriter().write_all(records, staging_dir, root)

    # read one frame back from the parquet, as proof
    t = pq.read_table(records[0].data_path).to_pylist()
    mid = t[len(t) // 4]
    print(f"[LANG] {len(records)} episodes written to {root}; episode {mid['episode_index']} frame {mid['frame_index']}:", flush=True)
    for name in ("language_persistent", "language_events"):
        print(f"[LANG]   {name}: {len(mid[name])} rows", flush=True)
    active = {}
    for r in mid["language_persistent"]:
        if r["timestamp"] <= mid["timestamp"] + 1e-6:
            active[r["style"]] = r["content"]
    for style in ("subtask", "motion"):
        print(f"[LANG]   active {style}: {active.get(style)}", flush=True)
    print("[LANG] done", flush=True)


if __name__ == "__main__":
    main()
