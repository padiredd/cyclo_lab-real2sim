"""Host-side broker for ONE cup-grasp agent session (HIDDEN from the agents): answers /kit/check and /kit/submit_trial.

Same design as drawer_close/broker.py. The agent's container sees only /kit (read-only) and /work (= <session>/work).
The kit's client scripts drop a request into /work/.requests/<id>/ (program.py, kind, ready) and wait for reply.txt.
  check         -> dryrun.py in the cyclo_lab container (CPU), reply = its report
  submit_trial  -> run_cupgrasp.py on the TRIAL seeds on this session's GPU; the agent-facing result.json and
                   contact_sheet.png go to /work/trials/<N>/; at most --max_trials; a trial is counted only if the sim
                   ran (a program the runner rejects is answered with the reason and not counted)
Every program it receives is archived in <session>/host/programs/; events go to <session>/host/broker.log.
Runs until <session>/host/stop exists and no request is pending.
Usage: python3 broker.py --session data_local/cup_prompt/<name> --gpu 5
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time

REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
IN_CONTAINER = "/workspace/cyclo_lab"
TASK = "real2sim/tasks/cup_grasp_prompt"
TRIAL_SEEDS = "1001-1008"
# the same flags for trials and the final evaluation (prompt_cup.sh): real setup, joint 3 free, and the contact settings that
# keep the fingers out of the cup's wall (README change log 2026-11-15): real gripper force limit 6 N m, 240 Hz physics
SIM_FLAGS = ["--real_setup", "--free_joint3", "--grip_effort", "6", "--physics_hz", "240", "--penetration"]


def cpath(host_path):
    """Host path under the repo -> the same path inside the cyclo_lab container."""
    return os.path.join(IN_CONTAINER, os.path.relpath(os.path.realpath(host_path), REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--max_trials", type=int, default=5)
    ap.add_argument("--sim_flags", default="", help="extra run_cupgrasp.py flags for the trials, e.g. --thin_cup")
    a = ap.parse_args()
    ses = os.path.realpath(a.session)
    work, host = os.path.join(ses, "work"), os.path.join(ses, "host")
    reqs = os.path.join(work, ".requests")
    os.makedirs(reqs, exist_ok=True); os.makedirs(os.path.join(host, "programs"), exist_ok=True)
    sid = os.path.basename(ses)
    logf = open(os.path.join(host, "broker.log"), "a")

    def log(msg):
        logf.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n"); logf.flush()

    def n_trials():
        d = os.path.join(host, "trials")
        return len([x for x in os.listdir(d) if os.path.exists(os.path.join(d, x, "results.json"))]) if os.path.isdir(d) else 0

    log(f"broker start, gpu {a.gpu}, max_trials {a.max_trials}, trial seeds {TRIAL_SEEDS}")
    while True:
        pending = sorted(r for r in os.listdir(reqs) if os.path.exists(os.path.join(reqs, r, "ready"))
                         and not os.path.exists(os.path.join(reqs, r, "reply.txt")))
        if not pending:
            if os.path.exists(os.path.join(host, "stop")):
                break
            time.sleep(1)
            continue
        rid = pending[0]
        rdir = os.path.join(reqs, rid)
        kind = open(os.path.join(rdir, "kind")).read().strip()
        arch = os.path.join(host, "programs", f"{time.strftime('%H%M%S', time.gmtime())}_{rid}_{kind}.py")
        shutil.copy(os.path.join(rdir, "program.py"), arch)
        t0 = time.time()
        if kind == "check":
            p = subprocess.run(["docker", "exec", "cyclo_lab", "bash", "-c",
                                f"cd {IN_CONTAINER} && /isaac-sim/python.sh {TASK}/dryrun.py {cpath(arch)}"],
                               capture_output=True, text=True)
            out = "\n".join(ln for ln in p.stdout.splitlines()
                            if ln.strip() and not ln.startswith("Warning") and "error running python" not in ln)
            code = 0 if out.startswith("CHECK OK") else 1
            reply = out or "CHECK FAILED: no output"
        elif kind == "submit_trial":
            n = n_trials() + 1
            if n > a.max_trials:
                reply, code = f"Refused: all {a.max_trials} trials have been used.", 1
            else:
                out_dir = os.path.join(host, "trials", str(n))
                agent_dir = os.path.join(work, "trials", str(n))
                name = f"cupgrasp_{sid}_trial{n}"
                subprocess.run([os.path.join(REPO, "real2sim", "run.sh"), "--gpu", str(a.gpu), "--timeout", "1200", "--name", name,
                                f"{TASK}/run_cupgrasp.py", *SIM_FLAGS, *a.sim_flags.split(),
                                "--program", os.path.relpath(arch, REPO), "--seeds", TRIAL_SEEDS, "--num_envs", "8",
                                "--out", os.path.relpath(out_dir, REPO), "--sheet",
                                "--agent_result", os.path.relpath(os.path.join(agent_dir, "result.json"), REPO)],
                               cwd=REPO, capture_output=True, text=True)
                lg = open(os.path.join(REPO, "data_local", "logs", f"{name}.log")).read()
                rej = re.search(r"\[CUPGRASP\] rejected: (.*)", lg)
                if os.path.exists(os.path.join(out_dir, "results.json")):
                    r = json.load(open(os.path.join(agent_dir, "result.json")))
                    reply = (f"Trial {n} of {a.max_trials}: picked {r['picked']} episodes.\n"
                             f"Details: /work/trials/{n}/result.json\nContact sheet (episode {r['contact_sheet_episode']}):"
                             f" /work/trials/{n}/contact_sheet.png")
                    code = 0
                else:
                    subprocess.run(["docker", "exec", "cyclo_lab", "rm", "-rf", cpath(out_dir)])   # root-owned (container)
                    if rej:
                        why = rej.group(1)
                    else:
                        m = re.findall(r"(ProgramError: .*|SyntaxError: .*)", lg)
                        why = m[-1] if m else "the simulation could not run this program (run /kit/check on it)"
                    reply, code = f"Trial not run (not counted): {why}", 1
        else:
            reply, code = f"unknown request kind {kind!r}", 2
        log(f"{kind} {rid} -> exit {code} in {time.time() - t0:.0f} s: {reply.splitlines()[0][:160]}")
        with open(os.path.join(rdir, "exit"), "w") as f:
            f.write(str(code))
        with open(os.path.join(rdir, "reply.txt"), "w") as f:
            f.write(reply + "\n")
    log("broker stop")


if __name__ == "__main__":
    main()
