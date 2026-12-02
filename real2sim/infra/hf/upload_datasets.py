"""Upload local LeRobot sets to public padiredd/<name> dataset repos, verify every file's hash on the Hub, and (with --delete)
remove the local copy once verified (user 2026-11-04: "upload the datasets to huggingface from this server and clear space").
    python upload_datasets.py <set-name> [...] [--delete] [--lerobot_dir data_local/lerobot]
Verification: LFS files by sha256, small files by the git blob sha1 (what list_repo_tree(expand=True) reports)."""
import argparse, hashlib, json, os, shutil, time
from huggingface_hub import HfApi

BLURB = {
    "pick-cup-basket-cap2k-3cam": "2,012 successful sim demos of the bimanual cup-to-basket handover (left rim pinch -> right body grasp -> place on the inverted basket), code-as-policy program cup_basket/programs/cup_handover_v3.py, all 121 parts of the cup2k_v3 collection (seeds 60001+), SG2 + CAD gripper, no DR. The right close is recorded as 0.50 (v3).",
    "pick-cup-basket-cap1k-3cam": "the first 1,011 successes (60 parts) of the cup2k_v3 collection; subset of pick-cup-basket-cap2k-3cam.",
    "pick-cup-basket-cap1k-plus-real-3cam": "pick-cup-basket-cap1k-3cam plus the 19 real teleop demos (omkarpatil/pick-cup-and-place-on-basket, resized to the sim format) appended as the last episodes, for co-training.",
    "pick-cube-2k-withoutpush-yaw45-full-dr2-3cam": "2,000 successful sim block-pick demos, code-as-policy program cap/programs/block_pick_v1_nocomp.py (no close-time hand compensation, no executed-only pushes), yaw |0-45| deg, full left-arm region, dr2 randomisation, seeds 40001-40040 (paired layouts with the planner yaw45 set).",
    "pick-cube-2k-withoutpush-yaw45-full-dr2-plus-real-lime-3cam": "pick-cube-2k-withoutpush-yaw45-full-dr2-3cam plus the 14 real lime-block demos (omkarpatil/pick-lime-block) appended, for co-training.",
    "pick-cube-cap2k-v0-yaw45-full-dr2-3cam": "2,000 successful sim block-pick demos, code-as-policy program cap/programs/block_pick_v0.py (no retries, executed-only pushes on), yaw |0-45|, full region, dr2, seeds 40001-40040.",
    "pick-cube-cap2k-v0-yaw45-full-dr2-plus-real-lime-3cam": "pick-cube-cap2k-v0-yaw45-full-dr2-3cam plus the 14 real lime-block demos appended, for co-training.",
    "pick-cube-topdown-yaw45-2k-full-dr2-3cam": "2,000 successful sim block-pick demos from the motion-planner collector (top-down grasp), yaw |0-45| deg, full left-arm region, dr2, seeds 40001-40040.",
    "pick-cube-yaw45-2k-full-dr2-plus-real-lime-3cam": "pick-cube-topdown-yaw45-2k-full-dr2-3cam plus the 14 real lime-block demos appended, for co-training.",
    "pick-cube-cap1k-retry-dr2-3cam": "1,000 successful sim block-pick demos, code-as-policy program cap/programs/block_pick_retry.py (30 % induced first-grasp misses with regrasp, executed-only pushes), full region, dr2.",
    "pick-cube-cap1k-retry-dr2-plus-real-lime-3cam": "pick-cube-cap1k-retry-dr2-3cam plus the 14 real lime-block demos appended, for co-training.",
    "pick-cube-topdown-regiondr500-dr-dr2-3cam": "500-episode random subset (seed 0) of pick-cube-topdown-region10k-dr-dr2-3cam.",
    "pick-cube-topdown-25cm-dr-500-3cam": "500 sim block-pick demos on the 25x25 cm board with --dr (backdrop/table/light/camera/block randomisation).",
    "pick-cube-topdown-20x25-rt-500-3cam": "500 sim block-pick demos on a 20x25 cm region with random table texture.",
    "pick-cube-topdown-25cm-500-3cam_v21": "pick-cube-topdown-25cm-500-3cam converted to the LeRobot v2.1 format.",
    "pick-cube-topdown-25cm-dr-500-3cam_v21": "pick-cube-topdown-25cm-dr-500-3cam in the LeRobot v2.1 format.",
    "pick-cube-topdown-20x25-rt-500-3cam_v21": "pick-cube-topdown-20x25-rt-500-3cam in the LeRobot v2.1 format.",
    "pick-cube-lime-sim-250-board-3cam": "250 sim block-pick demos on the 10x10 cm board region (early set), 3 cameras.",
    "pick-cube-lime-sim-250-board-dr-3cam": "the 250-board set with --dr randomisation.",
    "pick-cup-basket-v6-2k-3cam": "2,002 successful sim demos of the bimanual cup-to-basket handover with the corrected v6 program cup_basket/programs/cup_handover_v6.py (right close recorded as 0.70, executed 0.50; fully-open descent), cup2k_v6 collection, seeds 60001+ (same layouts as cup2k_v3), SG2 + CAD gripper, no DR. Raw output: padiredd/pick-cup-basket-v6-2k-raw.",
    "pick-cup-basket-v6-2k-3cam-rstate070": "pick-cup-basket-v6-2k-3cam with the right-gripper STATE patched: observation.state[15] remapped with the action's linear map (0.157-0.50 -> 0.157-0.70) so the state tracks the recorded 0.70 command like the real demos; stats recomputed (collect2k_v6/patch_state_grip.py).",
    "pick-cup-basket-v6-2k-plus-real-3cam": "pick-cup-basket-v6-2k-3cam plus the 19 real teleop demos (omkarpatil/pick-cup-and-place-on-basket, resized to the sim format) appended as the last episodes, for co-training.",
    "pick-cup-basket-v6early-675-3cam": "the first 675 successes of the cup2k_v6 collection (v6 program); subset of pick-cup-basket-v6-2k-3cam.",
    "pick-cube-cap2k-visual-dr-yaw45-3cam": ("Ablation_Block_visual: 2,000 successful sim block-pick demos for the visual vs physical domain-randomization ablation (real2sim/tasks/block_pick/experiments/ablation_vp, 2026-11-07). Code-as-policy program cap/programs/block_pick_v1_nocomp.py (the 2k_withoutpush recipe: no pushes, |yaw| 0-45 deg, full left-arm region, seeds 40001-40040, gripper open/close randomization). "
        "**Visual randomization only**: table look (nominal / flat colour / library texture), backdrop (real lab backgrounds / library textures / grid), block colour jitter, dr2 room lights, 0-3 spot lights. Start pose, table height (29.25 in) and cameras are nominal. "
        "Block pose, yaw, motion parameters and gripper values match padiredd/Ablation_Block_physical episode for episode (same pair_key = seed, batch, env; --split_rng)."),
    "pick-cube-cap2k-physical-dr-yaw45-3cam": ("Ablation_Block_physical: 2,000 successful sim block-pick demos for the visual vs physical domain-randomization ablation (real2sim/tasks/block_pick/experiments/ablation_vp, 2026-11-07). Code-as-policy program cap/programs/block_pick_v1_nocomp.py (the 2k_withoutpush recipe: no pushes, |yaw| 0-45 deg, full left-arm region, seeds 40001-40040, gripper open/close randomization). "
        "**Physical randomization only**: start pose +-2 deg on arm joints 1,2,4-7 (10 % nominal), table height -2/-1/0/+1/+2 cm cycled per part, camera mount and FOV jitter (wrist +-5 mm +-1.5 deg, head +-1.5 cm +-2 deg, FOV +-3 %). Table, backdrop, lights and block colour are nominal. "
        "Block pose, yaw, motion parameters and gripper values match padiredd/Ablation_Block_visual episode for episode (same pair_key = seed, batch, env; --split_rng)."),
    "pick-cube-cap2k-both-dr-yaw45-3cam": ("Ablation_Block_both: 2,000 successful sim block-pick demos for the visual vs physical domain-randomization ablation (real2sim/tasks/block_pick/experiments/ablation_vp, 2026-11-07), same program/seeds/pairing as padiredd/Ablation_Block_visual and padiredd/Ablation_Block_physical. "
        "**Both visual and physical randomization**: the visual set's per-episode draws (table look, backdrop, block colour, room + spot lights) AND the physical set's (start pose +-2 deg, table height -2..+2 cm per part, camera mount/FOV). Paired episode for episode with the other three sets (pair_key)."),
    "pick-cube-cap2k-no-dr-yaw45-3cam": ("Ablation_Block_none: 2,000 successful sim block-pick demos for the visual vs physical domain-randomization ablation (real2sim/tasks/block_pick/experiments/ablation_vp, 2026-11-07), same program/seeds/pairing as the other three Ablation_Block sets. "
        "**No visual and no physical randomization** (nominal table, backdrop, lights, block colour, yaml start pose, 29.25 in table, calibrated cameras); only the shared block pose / yaw / motion / gripper draws. Paired episode for episode with the other three sets (pair_key)."),
    "pick-cup-basket-abl-visual-2k-3cam": ("Ablation_Cup_visual: 2,000 successful sim demos of the bimanual cup-to-basket handover for the visual vs physical domain-randomization ablation (real2sim/tasks/cup_basket/experiments/ablation_vp, 2026-11-07). v6 program cup_handover_v6.py (right close recorded 0.70 / executed 0.50), seeds 60001+, cup-safe gripper randomization in all four sets (open 0.10-0.157 both arms, left executed close 1.3-1.5), cut at exactly 2,000 successes in part order. "
        "**Visual randomization only**: table look (nominal / flat colour / library texture), backdrop (real lab backgrounds / textures / grid), cup colour jitter, dr2 room lights, 0-3 spot lights over the whole work area. Start pose, table height (29.25 in) and cameras nominal. Layouts, program parameters and gripper values match the other Ablation_Cup sets episode for episode (meta pair_key; --split_rng)."),
    "pick-cup-basket-abl-physical-2k-3cam": ("Ablation_Cup_physical: 2,000 successful sim demos of the bimanual cup-to-basket handover for the visual vs physical domain-randomization ablation (real2sim/tasks/cup_basket/experiments/ablation_vp, 2026-11-07). v6 program cup_handover_v6.py (right close recorded 0.70 / executed 0.50), seeds 60001+, cup-safe gripper randomization in all four sets (open 0.10-0.157 both arms, left executed close 1.3-1.5), cut at exactly 2,000 successes in part order. "
        "**Physical randomization only**: start pose +-2 deg on both arms, table height -2/-1/0/+1/+2 cm cycled per part, camera mount and FOV jitter. Table, backdrop, lights and cup colour nominal. Layouts, program parameters and gripper values match the other Ablation_Cup sets episode for episode (meta pair_key; --split_rng)."),
    "pick-cup-basket-abl-both-2k-3cam": ("Ablation_Cup_both: 2,000 successful sim demos of the bimanual cup-to-basket handover for the visual vs physical domain-randomization ablation (real2sim/tasks/cup_basket/experiments/ablation_vp, 2026-11-07). v6 program cup_handover_v6.py (right close recorded 0.70 / executed 0.50), seeds 60001+, cup-safe gripper randomization in all four sets (open 0.10-0.157 both arms, left executed close 1.3-1.5), cut at exactly 2,000 successes in part order. "
        "**Both visual and physical randomization**: the visual set's per-episode draws AND the physical set's. Layouts, program parameters and gripper values match the other Ablation_Cup sets episode for episode (meta pair_key; --split_rng)."),
    "pick-cup-basket-abl-physical-dz05-2k-3cam": ("Ablation_Cup_physical_dz05: 2,000 successful sim demos of the bimanual cup-to-basket handover, the physical-randomization recipe of padiredd/Ablation_Cup_physical with the table height narrowed to +-0.5 cm (real2sim/tasks/cup_basket/experiments/physical_dz05, 2026-11-15/16). v6 program cup_handover_v6.py (right close recorded 0.70 / executed 0.50), seeds 60001+, cup-safe gripper randomization, cut at exactly 2,000 successes in part order. "
        "**Physical randomization only**: start pose +-2 deg on both arms, table height -0.5/-0.25/0/+0.25/+0.5 cm cycled per part, camera mount and FOV jitter. Table, backdrop, lights and cup colour nominal. Layouts, program parameters, start poses and gripper values match padiredd/Ablation_Cup_physical episode for episode; only the table height differs. Policy: padiredd/dp-cupbasket-abl-physical-dz05. Raw output: padiredd/Ablation_Cup_physical_dz05_raw."),
    "toy-throw-visual-2k-3cam": ("Toy_throw_visual_2k: 2,000 successful sim demos of the SG2 left arm picking up a small IKEA-sized panda plush (108 mm, 27 g) anywhere on the left half of the table and throwing it UNDERHAND into a woven basket placed anywhere on a 0.50-0.74 x -0.30..+0.02 m grid (20 planned swings, +-3 cm jitter), with the RIGHT arm first moved out of the way (home -> lift pose -> parked beside the table, 0-3.1 s, in the recorded actions; episodes end with the right arm parked, no return home). One optimized 15 Hz swing per grid basket (real2sim/tasks/toy_throw/throw_opt.py, underhand low-to-high with an in-plane wrist flick, gripper opens at top speed); 'delay' arm model (+110 ms arm, +30 ms gripper) and the realistic sim preset. **Visual randomization** as the cup visual sets: table textures / colours, backdrops, room lights, spot lights; real head-camera lens. Safety gate on every kept episode: joints >= 0.207 rad from limits, commands <= 3.64 rad/s, torque < 70 %, arms never closer than at home (33.1 cm). 2,400 episodes collected, 2,113 successful (88 %); the first 2,000 in collection order kept. Code: real2sim/tasks/toy_throw/collect_throw.py --collect --dr_visual (varied/README.md). Raw output: padiredd/Toy_throw_visual_2k_raw."),
    "pick-cup-basket-abl-none-2k-3cam": ("Ablation_Cup_none: 2,000 successful sim demos of the bimanual cup-to-basket handover for the visual vs physical domain-randomization ablation (real2sim/tasks/cup_basket/experiments/ablation_vp, 2026-11-07). v6 program cup_handover_v6.py (right close recorded 0.70 / executed 0.50), seeds 60001+, cup-safe gripper randomization in all four sets (open 0.10-0.157 both arms, left executed close 1.3-1.5), cut at exactly 2,000 successes in part order. "
        "**No visual and no physical randomization.** Layouts, program parameters and gripper values match the other Ablation_Cup sets episode for episode (meta pair_key; --split_rng)."),
    "pick-cup-basket-cap2k-plus-v6early-3cam": "pick-cup-basket-cap2k-3cam (2,012 v3 demos) plus the first 675 v6 successes = 2,687 episodes.",
}
COMMON = ("FFW-SG2 (ROBOTIS) in Isaac Lab, 15 fps, 3 cameras (head, left wrist, right wrist) stretched to 240x240, "
          "16-dim actions / 22-dim state in the real datasets' layout. Collected in the cyclo_lab real2sim pipeline (padiredd).")


def blob_sha1(path):
    h = hashlib.sha1(); size = os.path.getsize(path)
    h.update(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def card(name, folder, title=None):
    info = json.load(open(os.path.join(folder, "meta/info.json")))
    feats = [k for k in info["features"] if not k.startswith("observation.images")]
    cams = [k for k in info["features"] if k.startswith("observation.images")]
    return (f"---\nlicense: mit\ntags:\n- LeRobot\n- robotics\n- simulation\n- cyclo_lab\ntask_categories:\n- robotics\n---\n"
            f"# {title or name}\n\n{BLURB.get(name, 'LeRobot dataset from the cyclo_lab real2sim pipeline.')}\n\n{COMMON}\n\n"
            f"| | |\n|---|---|\n| episodes | {info['total_episodes']} |\n| frames | {info['total_frames']} |\n| fps | {info['fps']} |\n"
            f"| LeRobot format | {info.get('codebase_version')} |\n| cameras | {', '.join(cams)} |\n| other features | {', '.join(feats)} |\n\n"
            f"Uploaded {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} from the lab server with real2sim/infra/hf/upload_datasets.py.\n")


def verify(api, repo, folder):
    remote = {}
    for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True, expand=True):
        if getattr(f, "lfs", None): remote[f.path] = ("lfs", f.lfs.sha256)
        elif hasattr(f, "blob_id"): remote[f.path] = ("blob", f.blob_id)
    bad = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d != ".cache"]            # upload_large_folder's own bookkeeping, not uploaded
        for fn in files:
            p = os.path.join(root, fn); rel = os.path.relpath(p, folder)
            if rel not in remote: bad.append(f"missing {rel}"); continue
            kind, h = remote[rel]
            if (sha256(p) if kind == "lfs" else blob_sha1(p)) != h: bad.append(f"hash {rel}")
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="+"); ap.add_argument("--delete", action="store_true")
    ap.add_argument("--lerobot_dir", default="data_local/lerobot")
    ap.add_argument("--repo_names", nargs="+", default=None, help="Hub repo names (padiredd/<repo>), one per set; default = the set name")
    a = ap.parse_args()
    repos = dict(zip(a.names, a.repo_names)) if a.repo_names else {}
    assert not a.repo_names or len(a.repo_names) == len(a.names)
    api = HfApi(); log = lambda *s: print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *s, flush=True)
    for name in a.names:
        folder = os.path.join(a.lerobot_dir, name); repo = f"padiredd/{repos.get(name, name)}"
        if not os.path.isdir(folder): log(f"{name}: no local folder, skipped"); continue
        top = folder
        if not os.path.isfile(os.path.join(folder, "meta/info.json")):          # dataset kept in a single subfolder (e.g. sub500/)
            subs = [d for d in os.listdir(folder) if os.path.isfile(os.path.join(folder, d, "meta/info.json"))]
            if len(subs) != 1: log(f"{name}: no meta/info.json at the root and {len(subs)} candidate subfolders, skipped"); continue
            folder = os.path.join(folder, subs[0]); log(f"{name}: dataset root is {folder}")
        n_files = sum(len(f) for r, _, f in os.walk(folder) if ".cache" not in r); size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(folder) for f in fs) / 2**30
        log(f"{name}: uploading {n_files} files, {size:.1f} GB -> {repo}")
        api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
        for attempt in range(3):
            try:
                api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=folder, ignore_patterns=[".cache/*", ".cache/**"],
                                  commit_message="upload from the lab server"); break
            except Exception as e:
                log(f"{name}: upload attempt {attempt + 1} failed: {e!r}"); time.sleep(60)
        api.upload_file(path_or_fileobj=card(name, folder, repos.get(name)).encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset",
                        commit_message="dataset card")
        bad = verify(api, repo, folder)
        if bad: log(f"{name}: VERIFY FAILED ({len(bad)}): {bad[:5]}"); continue
        log(f"{name}: verified {n_files} files on the Hub")
        if a.delete:
            shutil.rmtree(top); log(f"{name}: local copy deleted")


if __name__ == "__main__":
    main()
