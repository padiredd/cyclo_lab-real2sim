"""Free space in the repo (user 2026-12-01 13:30 MST: "after the upload, clean up space on the server ... clean the space
too on this repo"): delete local copies that are on padiredd's Hugging Face repos, after checking every file.

Checks (as in the 2026-11-10 / 11-21 clean-ups):
  raw sim_demos      every local file is on the Hub repo at the same path with the same size
  LeRobot sets       every local file is on the Hub with the same content (LFS sha256 / git blob sha1)
  hf_upload/<name>   the replay sets as uploaded: same content check
  checkpoints_train  every checkpoint's pretrained_model file is on padiredd/<run> (root = last step, step-<N>/ the
                     others, as real2sim/tools/upload_policy.py lays it out) with the same content. The optimizer state
                     (training_state/) was never uploaded and goes with the run folder.
  *_parts            per-chunk LeRobot parts of the 5,974 set: deleted only if the merged set passed (the merged set and
                     the raw episodes they were built from are both on the Hub).
A run whose folder is open in a running process (eval policy server, training) is skipped. Files are root-owned (Docker),
so deletes run in the cyclo_lab container. Without --delete it only checks.
    HF_HOME=/mount/scratch3/prabhath/huggingface_cache <lerobot env>/bin/python check_and_delete.py [--delete] [--only <substr>]
"""
import argparse
import hashlib
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path("/mount/scratch4/prabhath/cyclo_lab")
IN_CONTAINER = "/workspace/cyclo_lab"
log = lambda *m: print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *m, flush=True)

U = "padiredd/"
DATA = [  # local folder, repo, prefix in the repo, check
    ("data_local/sim_demos/toy_throw_dr2k", U + "Toy_throw_visual_2k_raw", "toy_throw_dr2k/", "size"),
    ("data_local/sim_demos/toy_throw_rightdown_dr2k", U + "Toy_throw_left_arm_only_visual_2k_raw", "", "size"),
    ("data_local/lerobot/toy-throw-visual-2k-3cam", U + "Toy_throw_visual_2k", "", "content"),
    ("data_local/lerobot/toy-throw-left-arm-only-visual-2k", U + "Toy_throw_left_arm_only_visual_2k", "", "content"),
    ("data_local/lerobot/yellow-block-throw-bowl-left-arm-715", U + "Yellow_block_throw_left_arm_only_715", "", "content"),
    ("data_local/lerobot/yellow-block-throw-bowl-left-arm-5974", U + "Yellow_block_throw_left_arm_only_5974", "", "content"),
] + [(f"data_local/hf_upload/{n}", U + n, "", "content") for n in (
    "cup_drawer_forearm_replay5", "cup_drawer_toppick_front_replay5", "cup_drawer_toppick_replay5",
    "cup_drawer_within_joint_limits_replay5", "toy_throw_diagonal_hardgrip_replay5", "toy_throw_diagonal_replay5",
    "toy_throw_far_timing5", "toy_throw_left_arm_only_replay5", "toy_throw_natural_timing5",
    "toy_throw_right_arm_down_replay5", "toy_throw_sideways_replay5", "toy_throw_underhand_block_timing5",
    "toy_throw_underhand_panda_timing5", "toy_throw_varied_replay5")]
PARTS = ("data_local/lerobot/yellow-block-throw-bowl-left-arm-5974",   # deleted with the merged set's check
         ["data_local/lerobot/yellow-block-throw-bowl-left-arm-sol_parts",
          "data_local/lerobot/yellow-block-throw-bowl-left-arm-solpartial_parts",
          "data_local/lerobot/yellow-block-throw-bowl-left-arm-local51_parts"])
RUNS = ["dp-toythrow-visual-2k", "ofp-toythrow-visual-2k", "smolvla-toythrow-visual-2k", "smolvla-toythrow-visual-2k-40k",
        "dp-yellowthrow-715", "fm-yellowthrow-715", "cm-yellowthrow-715",
        "dp-yellowthrow-5974", "fm-yellowthrow-5974", "cm-yellowthrow-5974"]
OK_PREFIXES = ("data_local/sim_demos/", "data_local/lerobot/", "data_local/hf_upload/", "checkpoints_train/")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def same(local, remote, how):
    """local Path vs a RepoFile from list_repo_tree."""
    size = local.stat().st_size
    if remote is None or remote.size != size:
        return False
    if how == "size":
        return True
    if remote.lfs is not None:
        return remote.lfs.sha256 == sha256(local)
    return remote.blob_id == hashlib.sha1(b"blob %d\0" % size + local.read_bytes()).hexdigest()


def tree(api, repo, kind):
    return {f.path: f for f in api.list_repo_tree(repo, repo_type=kind, recursive=True) if hasattr(f, "lfs")}


def check_pairs(pairs, how):
    """pairs = [(local Path, RepoFile or None)] -> list of local paths that differ / are missing."""
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda pr: same(pr[0], pr[1], how), pairs))
    return [str(p) for (p, _), ok in zip(pairs, res) if not ok]


def check_data(api, local, repo, prefix, how):
    # .cache/huggingface = upload_large_folder's local bookkeeping, never uploaded
    files = [p for p in sorted(Path(local).rglob("*")) if p.is_file() and ".cache" not in p.relative_to(local).parts]
    remote = tree(api, repo, "dataset")
    bad = check_pairs([(p, remote.get(prefix + str(p.relative_to(local)))) for p in files], how)
    return files, bad


def check_run(api, run):
    rd = Path("checkpoints_train") / run
    steps = sorted(int(p.name) for p in (rd / "checkpoints").iterdir() if p.name.isdigit())
    remote = tree(api, U + run, "model")
    if not steps:   # runs that kept only checkpoints/last: compare it with the repo root
        last = rd / "checkpoints" / "last" / "pretrained_model"
        if not last.is_dir():
            return [], ["no checkpoints"]
        pairs = [(f, remote.get(f.name)) for f in sorted(last.iterdir()) if f.is_file()]
        return [p for p, _ in pairs], check_pairs(pairs, "content")
    pairs = []
    for s in steps:
        pre = "" if s == steps[-1] else f"step-{s}/"
        pairs += [(f, remote.get(pre + f.name)) for f in sorted((rd / "checkpoints" / f"{s:06d}" / "pretrained_model").iterdir())
                  if f.is_file()]
    return [p for p, _ in pairs], check_pairs(pairs, "content")


def running(pattern):
    """PIDs of our processes whose command line matches pattern, without this script and the shells that started it."""
    r = subprocess.run(["pgrep", "-u", str(os.getuid()), "-af", pattern], capture_output=True, text=True)
    return [int(l.split()[0]) for l in r.stdout.splitlines() if "check_and_delete.py" not in l]


def in_use(path):
    """True if a running process has the folder name in its command line (policy server, training), or, for the
    5,974 runs, while the eval / upload scripts that still read them (model cards: train_config.json) are running."""
    name = Path(path).name
    if running(f"[{name[0]}]{name[1:]}"):
        return True
    return (str(path).startswith("checkpoints_train/") and "5974" in name
            and bool(running("[e]val_5974_gpu4.sh|[u]pload_hf_5974.sh")))


def size_of(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file() and not p.is_symlink())


def delete(paths):
    for p in paths:
        assert p.startswith(OK_PREFIXES) and ".." not in p and p.count("/") >= 1, p
    subprocess.run(["docker", "exec", "cyclo_lab", "rm", "-rf", "--", *[f"{IN_CONTAINER}/{p}" for p in paths]], check=True)
    left = [p for p in paths if Path(p).exists()]
    assert not left, f"still present: {left}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--only", default="", help="only items whose path contains this")
    a = ap.parse_args()
    os.chdir(REPO)
    api = HfApi()
    freed, passed = 0, set()
    items = [(l, ("data", r, pre, how)) for l, r, pre, how in DATA] + [(f"checkpoints_train/{r}", ("run", r)) for r in RUNS]
    for local, spec in items:
        if a.only not in local:
            continue
        if not Path(local).exists():
            log(f"{local}: not here (already deleted?)")
            continue
        if in_use(local):
            log(f"{local}: in use by a running process; skipped")
            continue
        try:
            files, bad = check_data(api, local, *spec[1:]) if spec[0] == "data" else check_run(api, spec[1])
        except Exception as e:  # repo missing, network
            log(f"{local}: check FAILED ({type(e).__name__}: {e})")
            continue
        nbytes = size_of(local)
        if bad:
            log(f"{local}: {len(bad)}/{len(files)} files missing or different on the Hub, KEPT: {bad[:5]}")
            continue
        passed.add(local)
        log(f"{local}: all {len(files)} checked files identical on the Hub ({nbytes / 1e9:.1f} GB)")
        if a.delete:
            delete([local])
            freed += nbytes
            log(f"{local}: deleted")
    merged, parts = PARTS
    if merged in passed:
        here = [p for p in parts if Path(p).exists()]
        n = sum(size_of(p) for p in here)
        log(f"LeRobot parts of the 5,974 set ({n / 1e9:.1f} GB): merged set verified on the Hub")
        if a.delete and here:
            delete(here)
            freed += n
            log(f"deleted {here}")
    log(f"[CLEANUP] freed {freed / 1e9:.1f} GB" if a.delete else "[CLEANUP] check only, nothing deleted")


if __name__ == "__main__":
    main()
