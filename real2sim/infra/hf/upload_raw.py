"""Upload the RAW collector output in data_local/sim_demos (per-episode mp4 + obs.npz + meta.json, failed episodes
included) to PUBLIC padiredd/<repo> dataset repos, one repo per collection, then verify every file's size on the Hub and
write data_local/scratch_claude/raw_uploads/<repo>.VERIFIED. Nothing is deleted (user 2026-11-05: "upload everything to
huggingface"). Same pattern as data_local/scratch_claude/upload_region10k_raw.py (padiredd/pick-cube-topdown-region10k-raw).
    python upload_raw.py [repo ...] [--verify_only]        (no repo = all groups, in GROUPS order)
"""
import fnmatch, json, sys, time
from pathlib import Path
import numpy as np
from huggingface_hub import HfApi

ROOT = Path("data_local/sim_demos")
OUT = Path("data_local/scratch_claude/raw_uploads")
PRUNED = ("Raw mp4s of this collection were pruned (to every 10th episode, 2026-11-04) to free disk; obs.npz + meta.json "
          "are kept for every episode, and the full-video converted LeRobot set is linked above.")

# repo -> (top-level dirs (globs), blurb, LeRobot sets made from it)
GROUPS = {
    "pick-cup-basket-v6-2k-raw": (["cup2k_v6_p*"],
        "v6 bimanual cup-to-basket handover, code-as-policy program cup_basket/programs/cup_handover_v6.py (right close recorded 0.70, "
        "executed 0.50), seeds 60001+ (same layouts as cup2k_v3), 119 parts, SG2 + CAD gripper.",
        ["pick-cup-basket-v6-2k-3cam", "pick-cup-basket-v6-2k-3cam-rstate070", "pick-cup-basket-v6-2k-plus-real-3cam", "pick-cup-basket-v6early-675-3cam"]),
    "pick-cup-basket-cap2k-raw": (["cup2k_v3_p*"],
        "v3 bimanual cup-to-basket handover, code-as-policy program cup_handover_v3.py (right close 0.50), seeds 60001+, 121 parts.",
        ["pick-cup-basket-cap2k-3cam", "pick-cup-basket-cap1k-3cam"]),
    "pick-cube-topdown-yaw45-2k-raw": (["yaw45_p*"],
        "Motion-planner top-down block pick, block yaw |0-45| deg, full left-arm region, dr2 randomisation, seeds 40001-40040, 40 parts.",
        ["pick-cube-topdown-yaw45-2k-full-dr2-3cam"]),
    "pick-cube-topdown-regiondr10k-raw": (["regiondr10k_p*"],
        "Second 10K full-region block-pick collection with --dr (textures/lights/cameras) + --dr2 (start pose, pushes, gripper, table height), 100 parts.",
        ["pick-cube-topdown-region10k-dr-dr2-3cam", "pick-cube-topdown-regiondr500-dr-dr2-3cam"]),
    "pick-cube-cap2k-v0-yaw45-raw": (["cap2k_v0_p*"],
        "Code-as-policy block pick, program cap/programs/block_pick_v0.py (no retries, executed-only pushes), yaw |0-45|, dr2, seeds 40001-40040.",
        ["pick-cube-cap2k-v0-yaw45-full-dr2-3cam"]),
    "pick-cube-2k-withoutpush-yaw45-raw": (["2k_withoutpush_p*"],
        "Code-as-policy block pick, program block_pick_v1_nocomp.py (no close-time compensation, no pushes), yaw |0-45|, dr2, seeds 40001-40040.",
        ["pick-cube-2k-withoutpush-yaw45-full-dr2-3cam"]),
    "pick-cube-cap1k-retry-raw": (["cap1k_p*"],
        "Code-as-policy block pick with retries, program cap/programs/block_pick_retry.py (30 % induced first-grasp misses + regrasp), dr2, 10 parts.",
        ["pick-cube-cap1k-retry-dr2-3cam"]),
    "pick-cube-topdown-500-raw": (["pick_cube_topdown_25cm_500", "pick_cube_topdown_25cm_dr_500", "pick_cube_topdown_20x25_rt_500"],
        "The three 500-episode top-down block-pick sets: 25x25 cm board (clean), 25x25 cm with --dr, 20x25 cm with random timing/table texture.",
        ["pick-cube-topdown-25cm-500-3cam", "pick-cube-topdown-25cm-dr-500-3cam", "pick-cube-topdown-20x25-rt-500-3cam"]),
    "pick-cube-lime-sim-raw": (["pick_cube_lime_100", "pick_cube_lime_250_board", "pick_cube_lime_250_board_dr"],
        "The early tilted-grasp lime-block sets: 100 demos (first DP), 250 on the 10x10 cm board, 250 board with --dr.",
        ["pick-cube-lime-sim-250-board-3cam", "pick-cube-lime-sim-250-board-dr-3cam"]),
    "Ablation_Block_visual_raw": (["abl_visual_p*"],
        "Visual vs physical DR ablation (real2sim/tasks/block_pick/experiments/ablation_vp, 2026-11-07), VISUAL set: code-as-policy block pick, program "
        "cap/programs/block_pick_v1_nocomp.py (2k_withoutpush recipe: no pushes, |yaw| 0-45 deg, full region, gripper open/close "
        "randomization), seeds 40001-40040, 40 parts x 50 successes, --split_rng. Visual randomization only: table look, backdrop, "
        "block colour, dr2 room lights, spot lights (per-episode values in meta.json `dr`). Paired with Ablation_Block_physical_raw "
        "by meta.json `pair_key` (seed, batch, env). Part 12 was re-collected after a worker was stopped (logs/abl_visual_p012.killed.log).",
        ["Ablation_Block_visual"]),
    "Ablation_Block_physical_raw": (["abl_physical_p*"],
        "Visual vs physical DR ablation (real2sim/tasks/block_pick/experiments/ablation_vp, 2026-11-07), PHYSICAL set: same program, seeds and pairing as "
        "Ablation_Block_visual_raw. Physical randomization only: start pose +-2 deg (meta.json `start_pose`), table height "
        "-2..+2 cm cycled per part (`table_top_z`), camera mount/FOV jitter (`dr.cameras`). Part 12 was re-collected after a worker "
        "was stopped (logs/abl_physical_p012.killed.log).",
        ["Ablation_Block_physical"]),
    "Ablation_Block_both_raw": (["abl_both_p*"],
        "Visual vs physical DR ablation (real2sim/tasks/block_pick/experiments/ablation_vp, 2026-11-07), BOTH set: same program, seeds and pairing as "
        "Ablation_Block_visual_raw / Ablation_Block_physical_raw, with BOTH the visual randomization (same per-episode draws as the "
        "visual set) and the physical randomization (same draws as the physical set), table height -2..+2 cm cycled per part.",
        ["Ablation_Block_both"]),
    "Ablation_Block_none_raw": (["abl_none_p*"],
        "Visual vs physical DR ablation (real2sim/tasks/block_pick/experiments/ablation_vp, 2026-11-07), NONE set: same program, seeds and pairing as the "
        "other three sets, with no visual and no physical randomization (only the shared block pose / yaw / motion / gripper draws).",
        ["Ablation_Block_none"]),
    "Ablation_Cup_visual_raw": (["abl_cup_visual_p*"],
        "Cup-handover visual vs physical DR ablation (real2sim/tasks/cup_basket/experiments/ablation_vp, 2026-11-07), VISUAL set: raw collector output of every part "
        "(24 envs per part, failures included; the LeRobot set Ablation_Cup_visual keeps the first 2,000 successes in part order). **Visual randomization only**: table look (nominal / flat colour / library texture), backdrop (real lab backgrounds / textures / grid), cup colour jitter, dr2 room lights, 0-3 spot lights over the whole work area. Start pose, table height (29.25 in) and cameras nominal.",
        ["Ablation_Cup_visual"]),
    "Ablation_Cup_physical_raw": (["abl_cup_physical_p*"],
        "Cup-handover visual vs physical DR ablation (real2sim/tasks/cup_basket/experiments/ablation_vp, 2026-11-07), PHYSICAL set: raw collector output of every part "
        "(24 envs per part, failures included; the LeRobot set Ablation_Cup_physical keeps the first 2,000 successes in part order). **Physical randomization only**: start pose +-2 deg on both arms, table height -2/-1/0/+1/+2 cm cycled per part, camera mount and FOV jitter. Table, backdrop, lights and cup colour nominal.",
        ["Ablation_Cup_physical"]),
    "Ablation_Cup_both_raw": (["abl_cup_both_p*"],
        "Cup-handover visual vs physical DR ablation (real2sim/tasks/cup_basket/experiments/ablation_vp, 2026-11-07), BOTH set: raw collector output of every part "
        "(24 envs per part, failures included; the LeRobot set Ablation_Cup_both keeps the first 2,000 successes in part order). **Both visual and physical randomization**: the visual set's per-episode draws AND the physical set's.",
        ["Ablation_Cup_both"]),
    "Ablation_Cup_none_raw": (["abl_cup_none_p*"],
        "Cup-handover visual vs physical DR ablation (real2sim/tasks/cup_basket/experiments/ablation_vp, 2026-11-07), NONE set: raw collector output of every part "
        "(24 envs per part, failures included; the LeRobot set Ablation_Cup_none keeps the first 2,000 successes in part order). **No visual and no physical randomization.**",
        ["Ablation_Cup_none"]),
    "Ablation_Cup_physical_dz05_raw": (["abl_cup_physical_dz05_p*"],
        "Cup-handover physical DR with the table height narrowed to +-0.5 cm (real2sim/tasks/cup_basket/experiments/physical_dz05, 2026-11-15/16): raw collector output of every part "
        "(24 envs per part, failures included; the LeRobot set Ablation_Cup_physical_dz05 keeps the first 2,000 successes in part order). Same recipe, seeds and "
        "layouts as Ablation_Cup_physical_raw except the table height offset: -0.5/-0.25/0/+0.25/+0.5 cm cycled per part (instead of -2..+2 cm). Start pose +-2 deg on both arms, "
        "camera mount and FOV jitter, cup-safe gripper randomization; looks, lights and cup colour nominal. Collector logs: data_local/logs/abl_cup_physical_dz05_pNNN.log (not uploaded).",
        ["Ablation_Cup_physical_dz05"]),
    "Toy_throw_visual_2k_raw": (["toy_throw_dr2k"],
        "Raw collector output of the toy-throw visual-DR collection: 25 chunks g<GPU>_c<NN> of 96 episodes (6 batches x 16 envs, seed 20000 + 100 GPU + chunk), failures included (pick slips of the rigid sim panda, misses). 2,000 successful sim demos of the SG2 left arm picking up a small IKEA-sized panda plush (108 mm, 27 g) anywhere on the left half of the table and throwing it UNDERHAND into a woven basket placed anywhere on a 0.50-0.74 x -0.30..+0.02 m grid (20 planned swings, +-3 cm jitter), with the RIGHT arm first moved out of the way (home -> lift pose -> parked beside the table, 0-3.1 s, in the recorded actions; episodes end with the right arm parked, no return home). One optimized 15 Hz swing per grid basket (real2sim/tasks/toy_throw/throw_opt.py, underhand low-to-high with an in-plane wrist flick, gripper opens at top speed); 'delay' arm model (+110 ms arm, +30 ms gripper) and the realistic sim preset. **Visual randomization** as the cup visual sets: table textures / colours, backdrops, room lights, spot lights; real head-camera lens. Safety gate on every kept episode: joints >= 0.207 rad from limits, commands <= 3.64 rad/s, torque < 70 %, arms never closer than at home (33.1 cm). 2,400 episodes collected, 2,113 successful (88 %); the first 2,000 in collection order kept. Code: real2sim/tasks/toy_throw/collect_throw.py --collect --dr_visual (varied/README.md).",
        ["Toy_throw_visual_2k"]),
    "cyclo-lab-sim-dev-runs-raw": (["cup_*", "cap_yaw45_preview", "cmp_cap", "cmp_planner", "yaw15to45_demo10"],
        "Development / tuning runs: cup-handover program versions v3-v9 (test24, grip50-70, fix1/fix2, final), the 5 CaP cup demos, "
        "CaP-vs-planner comparison rollouts, yaw previews; plus every collector log in logs/.", []),
}


def group_files(dirs, repo):
    files = {}
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir() and any(fnmatch.fnmatch(p.name, g) for g in dirs)):
        for f in d.rglob("*"):
            if f.is_file(): files[f.relative_to(ROOT).as_posix()] = f.stat().st_size
    if repo == "cyclo-lab-sim-dev-runs-raw":                 # every log no other group uploads (they get deleted with it)
        other = [g for r, (ds, _, _) in GROUPS.items() if r != repo for g in ds]
        logs = [f for f in (ROOT / "logs").iterdir() if not any(fnmatch.fnmatch(f.name, g + "*") for g in other)]
    else:
        logs = [f for f in (ROOT / "logs").iterdir() if any(fnmatch.fnmatch(f.name, g + "*") for g in dirs)]
    for f in logs:
        if f.is_file(): files[f.relative_to(ROOT).as_posix()] = f.stat().st_size
    return files


def card(repo, dirs, blurb, sets, files):
    metas = [k for k in files if k.endswith("/meta.json")]
    succ = sum(bool(json.load(open(ROOT / k)).get("success")) for k in metas)
    vids = sum(1 for k in files if k.endswith("/cam_left_wrist.mp4"))
    top = sorted({k.split("/")[0] for k in files if not k.startswith("logs/")})
    withvid = [k for k in metas if k.rsplit("/", 1)[0] + "/cam_left_wrist.mp4" in files]
    ep = ROOT / (withvid or metas)[0].rsplit("/", 1)[0] if metas else None
    if vids < len(metas): blurb += " " + PRUNED
    layout = ""
    if ep is not None:
        z = np.load(ep / "obs.npz") if (ep / "obs.npz").exists() else None
        npz = ", ".join(f"`{k}` {tuple(z[k].shape)}" for k in z.files) if z is not None else "-"
        m = list(json.load(open(ep / "meta.json")))
        layout = (f"- `<folder>/episode_NNNN/`: {', '.join('`' + f.name + '`' for f in sorted(ep.iterdir()))}\n"
                  f"  - `obs.npz` (example episode, T steps at 15 fps): {npz}\n  - `meta.json` keys: {', '.join(m)}\n")
    links = "".join(f"- [padiredd/{s}](https://huggingface.co/datasets/padiredd/{s})\n" for s in sets) or "- none (not converted)\n"
    return f"""---
license: mit
task_categories: [robotics]
tags: [isaac-lab, simulation, raw, ffw-sg2, cyclo_lab]
---
# {repo}

{blurb}

Raw Isaac Lab / Isaac Sim 5.1 collector output for the ROBOTIS FFW SG2 (cyclo_lab real2sim pipeline, padiredd). Kept because
it has what the converted LeRobot sets do not: full-resolution video, per-episode randomisation / object metadata and the
failed attempts (`success: false`).

| | |
|---|---|
| folders | {len(top)} ({top[0]} ... {top[-1]}) |
| episodes | {len(metas):,} ({succ:,} successful) |
| episodes with video | {vids:,} |
| files / size | {len(files):,} / {sum(files.values()) / 1e9:.1f} GB |

Converted LeRobot sets (successes only, cameras stretched to 240x240):
{links}
## Layout

- `<folder>/index.json`: collector config of that part and its episode list
{layout}- `logs/`: collector logs
- Cameras: `cam_left_head.mp4` (672x376), `cam_left_wrist.mp4`, `cam_right_wrist.mp4` (240x424), H.264.

Uploaded {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} with real2sim/infra/hf/upload_raw.py.
"""


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(GROUPS)
    api = HfApi(); OUT.mkdir(parents=True, exist_ok=True)
    log = lambda *s: print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *s, flush=True)
    for name in names:
        dirs, blurb, sets = GROUPS[name]; repo = f"padiredd/{name}"
        if (OUT / f"{name}.VERIFIED").exists(): log(f"{name}: already VERIFIED, skipped"); continue
        files = group_files(dirs, name)
        log(f"{name}: {len(files)} files, {sum(files.values()) / 1e9:.1f} GB -> {repo}")
        if "--verify_only" not in sys.argv:
            api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
            top = sorted({k.split("/")[0] for k in files if not k.startswith("logs/")})
            allow = [f"{d}/*" for d in top] + [k for k in files if k.startswith("logs/")]   # fnmatch '*' also matches '/'
            for attempt in range(3):
                try:
                    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=str(ROOT), allow_patterns=allow,
                                            print_report=False); break
                except Exception as e:
                    log(f"{name}: upload attempt {attempt + 1} failed: {e!r}"); time.sleep(120)
            api.upload_file(repo_id=repo, repo_type="dataset", path_or_fileobj=card(name, dirs, blurb, sets, files).encode(),
                            path_in_repo="README.md", commit_message="dataset card")
        hub = {e.path: e.size for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True)
               if getattr(e, "size", None) is not None and not hasattr(e, "tree_id")}
        missing = [k for k in files if k not in hub]; wrong = [k for k in files if k in hub and hub[k] != files[k]]
        if missing or wrong:
            log(f"{name}: NOT VERIFIED, missing {len(missing)} {missing[:3]}, size mismatch {len(wrong)} {wrong[:3]}"); continue
        (OUT / f"{name}.VERIFIED").write_text(json.dumps({"files": len(files), "bytes": sum(files.values())}))
        log(f"{name}: VERIFIED {len(files)} files on the Hub")


if __name__ == "__main__":
    main()
