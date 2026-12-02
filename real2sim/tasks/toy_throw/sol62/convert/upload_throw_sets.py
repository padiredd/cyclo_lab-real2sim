"""Upload the two Sol throw sets (2026-11-27) to PUBLIC padiredd dataset repos: the merged LeRobot sets and the raw collector
output (finished chunks, failures included), verify every file on the Hub (LeRobot: sha256 / git blob sha1; raw: sha256 of
LFS files + blob sha1), write a card each. Same pattern as real2sim/infra/hf/upload_datasets.py and upload_raw.py, kept
here so no repo file changes. Run with the lerobot-cyclo python and HF_HOME=/mount/scratch3/prabhath/huggingface_cache.

    python upload_throw_sets.py [yellow] [panda]
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi

REPO = Path("/mount/scratch4/prabhath/cyclo_lab")
HERE = Path(__file__).resolve().parent
STAMP = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
SIM = ("ROBOTIS FFW-SG2 in Isaac Sim 6.2 / Isaac Lab 3.0 (RTX real-time path tracing, ASU Sol A100), the cyclo_lab real2sim "
       "throw collector (real2sim/tasks/toy_throw/collect_throw.py) with the realistic-sim preset (measured table, head-camera "
       "lens, lights x 0.85) and the 'delay' arm model. The RIGHT arm has no power on the real robot, so in the sim it hangs "
       "beside the body at all-zero joints for the whole episode and is never commanded.")
LAYOUT = ("**Left-arm-only layout** (for training on the robot with the unpowered right arm): `observation.state` (14) = "
          "arm_l_joint1-7, gripper_l_joint1, head_joint1-2, lift_joint, linear_x, linear_y, angular_z; `action` (8) = "
          "arm_l_joint1-7, gripper_l_joint1; cameras `observation.images.rgb.cam_left_head` and "
          "`observation.images.rgb.cam_left_wrist`, both stretched to 240 x 240 (the lab's 3-camera DP recipe, minus the right "
          "wrist); 15 fps; one task string per set; successful episodes only.")
GRID = ("Each episode runs one of the 20 basket-grid swings of padiredd/Toy_throw_visual_2k (the data the toy-throw DP, "
        "SmolVLA and OFP policies were trained on): one optimized 15 Hz underhand swing per target on a 0.50-0.74 x "
        "-0.30..+0.02 m grid, low-to-high with an in-plane wrist flick. Safety gate on every kept episode (joint margins, "
        "commanded speed <= 4.8 rad/s, torque < 70 % by inverse dynamics, clearances).")
TASKS = {"Yellow_block_throw_left_arm_only_715": "pick up the yellow block with the left arm and throw it underhand into the blue bowl",
         "Toy_throw_left_arm_only_visual_2k": "pick up the panda with the left arm and throw it underhand into the basket"}
SETS = {
    "yellow": dict(
        lerobot="data_local/lerobot/yellow-block-throw-bowl-left-arm-715", repo="Yellow_block_throw_left_arm_only_715",
        raw="data_local/sim_demos/toy_throw_yellow_bowl", raw_repo="Yellow_block_throw_left_arm_only_715_raw",
        chunks="yellow_chunks.txt",
        title="Yellow block throw into the blue bowl, left arm only (715 demos)",
        blurb=("715 successful sim demos of the SG2 left arm picking up a yellow foam block (123.8 x 47.6 x 38.1 mm = 4 7/8 x "
               "1 7/8 x 1 1/2 in, stepped through-holes, ~30 g) and throwing it underhand into a translucent blue slanted "
               "bowl (base 4 in, rim 5 in high on the low side and 7 in on the high side, 197 mm across the rim). "
               + GRID + " Compared with the panda throws the gripper opens 3 ticks (200 ms) after top speed: the rigid block "
               "otherwise leaves the hand early and lands ~25 cm short (measured on all 20 swings: +0 ticks 0/20 in, +2 15/20, "
               "+3 20/20). **Generalization**: bowl centre within +-4 cm of the swing's target and turned to any yaw "
               "(0-360 deg, so the low side of the rim faces every direction); block anywhere in the left arm's pick area "
               "(x 0.30-0.46, y 0.26-0.58 m) turned +-30 deg; visual randomization (table textures / colours, backdrops, "
               "room lights, spot lights). 768 episodes collected in 8 chunks (6 batches x 16 envs), 715 in the bowl and safe "
               "(93 %), all 768 safe; every success is kept. Recorded with --left_only_record --no_right_cam (no right-arm "
               "data or right wrist camera exists for this set).")),
    "panda": dict(
        lerobot="data_local/lerobot/toy-throw-left-arm-only-visual-2k", repo="Toy_throw_left_arm_only_visual_2k",
        raw="data_local/sim_demos/toy_throw_rightdown_dr2k", raw_repo="Toy_throw_left_arm_only_visual_2k_raw",
        chunks="panda_chunks.txt",
        title="Toy (panda) throw into the basket, right arm down, left arm only (2,204 demos)",
        blurb=("2,204 successful sim demos of the SG2 left arm picking up the IKEA-sized panda plush (108 mm, 27 g, rigid in "
               "the sim, held at 4 N m) anywhere on the left half of the table and throwing it underhand into the woven "
               "basket, with the right arm hanging down (no power). " + GRID + " Gripper opens at top speed (as in "
               "Toy_throw_visual_2k). Basket within +-3 cm of the swing's target; visual randomization (table textures / "
               "colours, backdrops, room lights, spot lights). 2,592 episodes collected in 27 chunks (6 batches x 16 envs), "
               "2,204 successful (85 %); every success is kept. The raw episodes were recorded in the full 22 / 16 layout "
               "with the right wrist and a side camera; this LeRobot set keeps the left-arm columns and the head + left "
               "wrist cameras (the full recording is in the _raw repo).")),
}


def blob_sha1(p):
    h = hashlib.sha1()
    h.update(f"blob {os.path.getsize(p)}\0".encode())
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def verify(api, repo, folder, files):
    remote = {}
    for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True, expand=True):
        if getattr(f, "lfs", None):
            remote[f.path] = ("lfs", f.lfs.sha256)
        elif hasattr(f, "blob_id"):
            remote[f.path] = ("blob", f.blob_id)
    bad = []
    for rel in files:
        p = folder / rel
        if rel not in remote:
            bad.append(f"missing {rel}")
            continue
        kind, h = remote[rel]
        if (sha256(p) if kind == "lfs" else blob_sha1(p)) != h:
            bad.append(f"hash {rel}")
    return bad


def local_files(folder, top=None):
    out = []
    for root, dirs, fs in os.walk(folder):
        dirs[:] = [d for d in dirs if d != ".cache"]
        for fn in fs:
            rel = os.path.relpath(os.path.join(root, fn), folder)
            if top is None or rel.split(os.sep)[0] in top:
                out.append(rel)
    return sorted(out)


def lerobot_card(s, info):
    cams = [k for k in info["features"] if k.startswith("observation.images")]
    return (f"---\nlicense: mit\ntags:\n- LeRobot\n- robotics\n- simulation\n- cyclo_lab\ntask_categories:\n- robotics\n---\n"
            f"# {s['title']}\n\n{s['blurb']}\n\n{LAYOUT}\n\n{SIM}\n\n"
            f"| | |\n|---|---|\n| episodes | {info['total_episodes']:,} |\n| frames | {info['total_frames']:,} |\n| fps | {info['fps']} |\n"
            f"| LeRobot format | {info.get('codebase_version')} |\n| cameras | {', '.join(cams)} |\n"
            f"| task | {TASKS[s['repo']]} |\n\n"
            f"Raw collector output (full-resolution video, per-episode metadata, failed attempts): "
            f"[padiredd/{s['raw_repo']}](https://huggingface.co/datasets/padiredd/{s['raw_repo']}).\n\n"
            f"Uploaded {STAMP} from the lab server.\n")


def raw_card(s, folder, files, chunks):
    metas = [f for f in files if f.endswith("meta.json") and "/episode_" in f]
    succ = sum(bool(json.load(open(folder / f)).get("success")) for f in metas)
    ep = folder / metas[0].rsplit("/", 1)[0]
    z = np.load(ep / "obs.npz")
    npz = ", ".join(f"`{k}` {tuple(z[k].shape)}" for k in z.files)
    keys = ", ".join(json.load(open(ep / "meta.json")))
    size = sum(os.path.getsize(folder / f) for f in files) / 1e9
    return f"""---
license: mit
task_categories: [robotics]
tags: [isaac-lab, simulation, raw, ffw-sg2, cyclo_lab]
---
# {s['raw_repo']}

Raw collector output of [padiredd/{s['repo']}](https://huggingface.co/datasets/padiredd/{s['repo']}): {s['title']}.

{s['blurb']}

{SIM}

| | |
|---|---|
| chunks | {len(chunks)} ({chunks[0]} ... {chunks[-1]}), 96 episodes each, all finished |
| episodes | {len(metas):,} ({succ:,} successful) |
| files / size | {len(files):,} / {size:.1f} GB |

## Layout

- `<chunk>/episode_NNNNNN/`: {', '.join('`' + f.name + '`' for f in sorted(ep.iterdir()))}
  - `obs.npz` (example episode, 15 fps): {npz}
  - `meta.json` keys: {keys}
- `<chunk>/DONE`: chunk finished marker. Chunk names = collector worker and chunk index (seed per chunk in meta.json `seed`).
- Cameras: `cam_left_head.mp4` 672x376 (real head lens), `cam_left_wrist.mp4` 240x424, H.264, 15 fps.

Uploaded {STAMP} from the lab server.
"""


def upload(api, repo, folder, files, card, log):
    api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
    tops = sorted({f.split(os.sep)[0] for f in files})
    allow = [f"{t}/**" if (folder / t).is_dir() else t for t in tops]
    for attempt in range(4):
        try:
            api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder), allow_patterns=allow,
                                    ignore_patterns=[".cache/**"], num_workers=8, print_report=False)
            break
        except Exception as e:
            log(f"{repo}: upload attempt {attempt + 1} failed: {e!r}")
            time.sleep(60)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset",
                    commit_message="dataset card")
    bad = verify(api, repo, folder, files)
    log(f"{repo}: " + (f"VERIFY FAILED ({len(bad)}): {bad[:5]}" if bad else f"verified {len(files)} files"))
    return not bad


def main():
    names = [a for a in sys.argv[1:] if a in SETS] or list(SETS)
    api = HfApi()
    log = lambda *m: print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *m, flush=True)
    for name in names:
        s = SETS[name]
        lr = REPO / s["lerobot"]
        info = json.load(open(lr / "meta/info.json"))
        files = local_files(lr)
        log(f"{name}: LeRobot {info['total_episodes']} episodes, {len(files)} files -> padiredd/{s['repo']}")
        upload(api, f"padiredd/{s['repo']}", lr, files, lerobot_card(s, info), log)
        raw = REPO / s["raw"]
        chunks = (HERE / s["chunks"]).read_text().split()
        files = local_files(raw, top=set(chunks))
        log(f"{name}: raw {len(chunks)} chunks, {len(files)} files -> padiredd/{s['raw_repo']}")
        upload(api, f"padiredd/{s['raw_repo']}", raw, files, raw_card(s, raw, files, chunks), log)
    log("[UPLOAD] done")


if __name__ == "__main__":
    main()
