"""Delete the local raw sim_demos copy of every upload_raw.py group whose Hub upload is VERIFIED (user 2026-11-05: "once
verified, delete the local copies except the lerobot ones"). data_local/lerobot is never touched. Runs until
upload_everything.sh has exited and every VERIFIED group is handled. Files are root-owned (written inside Docker), so the
rm runs in the cyclo_lab container (repo mounted at /workspace/cyclo_lab).
Safety: a group is deleted only if its current local file count + bytes equal the VERIFIED marker (nothing changed since the
check), and only the exact folders / log files that were uploaded are removed. Writes <repo>.DELETED next to the marker."""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import json, subprocess, sys, time
sys.path.insert(0, "real2sim/infra/hf")
from real2sim.infra.hf import upload_raw as u

log = lambda *s: print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *s, flush=True)


def uploader_running():
    return subprocess.run(["pgrep", "-f", "[u]pload_everything.sh"], capture_output=True).returncode == 0


def handle(name):
    marker, done = u.OUT / f"{name}.VERIFIED", u.OUT / f"{name}.DELETED"
    if not marker.exists() or done.exists(): return False
    v = json.loads(marker.read_text()); files = u.group_files(u.GROUPS[name][0], name)
    if len(files) != v["files"] or sum(files.values()) != v["bytes"]:
        log(f"{name}: local files changed since VERIFIED ({len(files)} vs {v['files']}), NOT deleted"); done.write_text("skipped"); return True
    dirs = sorted({k.split("/")[0] for k in files if not k.startswith("logs/")})
    logs = sorted(k for k in files if k.startswith("logs/"))
    targets = [f"/workspace/cyclo_lab/{u.ROOT}/{p}" for p in dirs + logs]
    assert all("/lerobot" not in t and "/sim_demos/" in t for t in targets)
    for i in range(0, len(targets), 200):
        subprocess.run(["docker", "exec", "cyclo_lab", "rm", "-rf", "--", *targets[i:i + 200]], check=True)
    left = [p for p in dirs if (u.ROOT / p).exists()] + [p for p in logs if (u.ROOT / p).exists()]
    if left: log(f"{name}: {len(left)} paths still present after rm: {left[:3]}"); return True
    done.write_text(json.dumps({"dirs": len(dirs), "logs": len(logs), "bytes": v["bytes"]}))
    log(f"{name}: deleted {len(dirs)} folders + {len(logs)} logs, {v['bytes'] / 1e9:.1f} GB freed")
    return True


NAMES = sys.argv[1:] or list(u.GROUPS)          # only these groups (default: all)
log(f"watching for VERIFIED raw uploads: {NAMES}")
while True:
    running = uploader_running()
    for name in NAMES: handle(name)
    if not running: break
    time.sleep(60)
pending = [n for n in NAMES if not (u.OUT / f"{n}.DELETED").exists()]
log(f"done; not deleted (not verified or skipped): {pending}")
log(subprocess.run(["df", "-h", "/mount/scratch4"], capture_output=True, text=True).stdout.splitlines()[-1])
