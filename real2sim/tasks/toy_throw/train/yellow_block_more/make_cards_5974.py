"""Write the Hugging Face model cards of dp / fm / cm -yellowthrow-5974 into cards/ (same layout as the 715 cards,
real2sim/tasks/toy_throw/train/yellow_block/make_cards.py, whose model descriptions are reused).

Sim-eval rows are read from eval_yb/<config>_5974/summary.json (eval_5974_gpu4.sh); configs not evaluated yet are left
out and the card says so. Each row also shows the 715 model's score on the same 25 layouts for comparison. Demo
placement ranges come from demo_layout_5974.json (demo_layout.py). Plain python 3:
    python3 real2sim/tasks/toy_throw/train/yellow_block_more/make_cards_5974.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "yellow_block"))
import make_cards as M  # noqa: E402  (715 cards: CONFIGS, RUNS text, LOOK, POINTS, SHOULDER)

EVAL, CKPTS = M.EVAL, M.CKPTS
OUT = HERE / "cards"
DATASET = "padiredd/Yellow_block_throw_left_arm_only_5974"
LAYOUT_F = HERE / "demo_layout_5974.json"
LAYOUT = json.loads(LAYOUT_F.read_text())["rows"] if LAYOUT_F.exists() else None
ROBOT = {f"{c}_robotloop": (f"{label}, robot loop", ms) for c, (label, ms) in M.CONFIGS.items()}
LABELS = {**M.CONFIGS, **ROBOT}
EVALS = {"dp": ("dp_ddim10", "dp_ddpm100", "dp_ddim10_robotloop"),
         "fm": ("fm_4step", "fm_10step", "fm_4step_robotloop"),
         "cm": ("cm_1step", "cm_2step", "cm_1step_robotloop")}
# the 715 runs' robot-loop evals sit in other folders
OLD = {"dp_ddim10_robotloop": "dp_ddim10_robotloop_ticklog"}


def summary(folder):
    f = EVAL / folder / "summary.json"
    return json.loads(f.read_text()) if f.exists() else None


def eval_rows(kind):
    rows, done = [], []
    for c in EVALS[kind]:
        s = summary(f"{c}_5974")
        if s is None:
            continue
        done.append(c)
        n, r = s["episodes"], s["rows"]
        near = [x for x in r if x["basket_xy"][0] < 0.64]
        far = [x for x in r if x["basket_xy"][0] >= 0.64]
        o = summary(OLD.get(c, c))
        old = f"{o['in_basket']}/{o['episodes']}" if o else "-"
        label, ms = LABELS[c]
        rows.append(f"| {label} | {s['in_basket']}/{n} | {s['picked_up']}/{n} | {s['safe']}/{n} | "
                    f"{sum(x['in_basket'] for x in near)}/{len(near)} | {sum(x['in_basket'] for x in far)}/{len(far)} | "
                    f"{ms} | {old} |")
    return rows, done


def placement(done):
    if LAYOUT is None:      # demo_layout.py still downloading the raw meta.json files
        return "## Where to put the block and the bowl\n\nAdded when the card is next updated.\n"
    tab = json.loads(M.LOOK.read_text())["table"]
    (X0, X1), (Y0, Y1) = tab["x"], tab["y"]
    near, left = (lambda x: 100 * (x - X0)), (lambda y: 100 * (Y1 - y))

    def ranges(ix, iy):
        xs, ys = [r[ix] for r in LAYOUT], [r[iy] for r in LAYOUT]
        return (f"{near(min(xs)):.0f}-{near(max(xs)):.0f} | {left(max(ys)):.0f}-{left(min(ys)):.0f} | "
                f"x {min(xs):.2f} to {max(xs):.2f}, y {min(ys):+.2f} to {max(ys):+.2f}")
    yaw = max(abs(r[2]) for r in LAYOUT)
    sx, sy = M.SHOULDER
    pts = json.loads(M.POINTS.read_text())["points"]
    res = {c: {r["id"]: r for r in summary(f"{c}_5974")["rows"]} for c in done}

    def outcome(r):
        s = "in bowl" if r["in_basket"] else ("missed" if r["picked_up"] else "not picked")
        return s if r["safe"] else s + ", unsafe"
    head = "".join(f" {LABELS[c][0]} |" for c in done)
    rows = "\n".join(
        f"| {p['id']:02d} | {near(p['toy_xy'][0]):.1f} | {left(p['toy_xy'][1]):.1f} | {p['block_yaw_deg']:+.0f} | "
        f"{near(p['basket_xy'][0]):.1f} | {left(p['basket_xy'][1]):.1f} | {p['bowl_yaw_deg']:.0f} |"
        + "".join(f" {outcome(res[c][p['id']])} |" for c in done) for p in pts)
    return f"""## Where to put the block and the bowl

Distances go to the **centre** of each object: from the table's near edge (the robot's side) and from the table's left
edge (the robot's left). Table: {100 * (Y1 - Y0):.0f} x {100 * (X1 - X0):.0f} cm from the near edge to the foam board,
as measured on the real table (the sim uses the same table). (x, y) = robot base frame in m, x forward, y to the
robot's left.

**Range covered by the {len(LAYOUT):,} training demos** (the policy has not seen anything outside it):

| object | from the near edge (cm) | from the left edge (cm) | robot frame (m) | rotation |
|---|---|---|---|---|
| yellow block | {ranges(0, 1)} | long side pointing forward (toward the board), turned up to {yaw:.0f} deg either way |
| bowl | {ranges(3, 4)} | any (all angles were used) |

Two more rules of the demo generator: the block is at most 45 cm from the left shoulder (the shoulder sits
{-near(sx):.0f} cm behind the near edge and {left(sy):.0f} cm from the left edge), and the block is at least 26 cm further
left than the bowl centre. The bowl centres were spread over the rectangle above (20 aim points 8 cm apart, each +-4 cm).

**The 25 eval layouts** (all inside the range above). Block angle: 0 = long side pointing forward, + = turned
counter-clockwise seen from above. Bowl angle: 0 = the high side of the rim toward the board, + = counter-clockwise.

| layout | block: near edge (cm) | block: left edge (cm) | block angle (deg) | bowl: near edge (cm) | bowl: left edge (cm) | bowl angle (deg) |{head}
|---|---|---|---|---|---|---|{'---|' * len(done)}
{rows}
"""


def card(kind):
    run = f"{kind}-yellowthrow-5974"
    spec = M.RUNS[f"{kind}-yellowthrow-715"]
    # every uploaded checkpoint (the local folders keep only the last step since the 2026-12-01 clean-up)
    steps = json.loads((HERE / "ckpt_steps_5974.json").read_text())[run]
    last = steps[-1]
    tc = json.loads((CKPTS / run / "checkpoints" / f"{last:06d}" / "pretrained_model" / "train_config.json").read_text())
    info_f = Path(M.REPO_ROOT) / tc["dataset"]["root"] / "meta/info.json"
    if not info_f.exists():   # local set deleted after its upload (2026-12-01 clean-up): its info.json, copied here
        info_f = HERE / "dataset_info_5974.json"
    info = json.loads(info_f.read_text())
    others = ", ".join(f"`step-{s}/`" for s in steps[:-1])
    o, sch = tc["optimizer"], tc.get("scheduler") or {}
    optim = (f"{o['type'].capitalize()} lr {o['lr']:g} (betas {tuple(o.get('betas', ()))}, weight decay {o['weight_decay']:g}), "
             f"{sch.get('name', 'constant')} schedule with {sch.get('num_warmup_steps', 0)} warm-up steps")
    aug = "on" if tc["dataset"]["image_transforms"]["enable"] else "off"
    what = spec["what"].replace("dp-yellowthrow-715", "dp-yellowthrow-5974")
    rows, done = eval_rows(kind)
    notes = {"dp": "Teacher of the consistency model `padiredd/cm-yellowthrow-5974` (this repo's root = step 100000).",
             "fm": "", "cm": ""}[kind]
    if done:
        s = [summary(f"{c}_5974") for c in done]
        if max(x["safe"] for x in s) < 13:
            notes += (f" **Not safe to run on the robot as is**: at most {max(x['safe'] for x in s)}/25 episodes passed "
                      "the safety gate in the sim eval below.")
        ev = f"""| sampler | in bowl | picked up | safe | in bowl, near bowls | in bowl, far bowls | ms / chunk | 715 model, in bowl |
|---|---|---|---|---|---|---|---|
""" + "\n".join(rows)
        missing = [LABELS[c][0] for c in EVALS[kind] if c not in done]
        if missing:
            ev += "\n\nNot evaluated yet: " + "; ".join(missing) + "."
        place = placement(done)
    else:
        ev, place = "Evaluation running; this card is updated with the results when it finishes.", placement([])
    return f"""---
library_name: lerobot
tags: [LeRobot, {spec['kind']}, robotics, ffw-sg2, throwing]
datasets: [{DATASET}]
---
# {run}

Left arm of the ROBOTIS FFW SG2 picks up a yellow foam block (4 7/8 x 1 7/8 x 1 1/2 in) and throws it into a blue
slanted bowl on the table; the right arm hangs unpowered. Trained only on simulated demonstrations. Same recipe as
`padiredd/{kind}-yellowthrow-715`, on 8.4x the demos (5,974 instead of 715).

{what}

Repo root = step {last} (`from_pretrained("padiredd/{run}")`); intermediate checkpoints: {others}. Model weights and
pre/post-processors only (no optimizer state). {notes}

## Training

| | |
|---|---|
| dataset | [`{DATASET}`](https://huggingface.co/datasets/{DATASET}): {info['total_episodes']:,} sim episodes, {info['total_frames']:,} frames at {info['fps']} fps. Episodes 0-797 from Isaac Sim 5.1 (lab server), the rest Isaac Sim 6.2 (ASU Sol) |
| observation | `observation.state` 14: left arm joints 1-7, left gripper, head 2, lift, base odometry 3 (the last 6 do not move in the data); head + left wrist cameras stretched to 240 x 240 |
| action | 8: left arm joints 1-7 + gripper, absolute joint positions at 15 Hz |
| network | ResNet-18 per camera + conditional 1-D U-Net (the LeRobot diffusion policy's), n_obs_steps 1, horizon 64, n_action_steps 32 |
| recipe | {tc.get('steps')} steps, batch {tc.get('batch_size')}, {optim}, image augmentation {aug}, seed {tc.get('seed')} |
| hardware | one RTX A5000 (lab server), 2026-12-01 |
| code | ROBOTIS lerobot-cyclo fork{'' if spec['kind'] == 'diffusion' else ' + the `lerobot_policy_fastdp` plugin'} |

## Simulation evaluation (2026-12-01)

Same 25 fixed block / bowl layouts (seed 2027) and setup as the 715 models: Isaac Sim 5.1 with the real-lab look
(camera colour, lens and table measured from the real robot; bowl rendered opaque), 480 control steps (32 s) per episode.
Sync loop = each chunk computed while the robot waits. Robot loop = as on the real robot: the arm keeps moving while the
next chunk is computed, 0.6 s latency, new chunk requested 0.2 s before the queue runs out and spliced in with a 0.2 s
blend. Safe = passed the safety gate on every physics step: joint limits, 4.8 rad/s, torque <= 70 % of the SG2 effort
limits, clearance to the table, torso and right arm. Near / far = bowl centre closer / further than x 0.64 m from the
robot base. ms = one action chunk at batch 1 on an RTX A5000. Last column = `padiredd/{kind}-yellowthrow-715`, same eval.

{ev}

Not tested on the real robot.

{place}"""


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for kind in ("dp", "fm", "cm"):
        (OUT / f"{kind}-yellowthrow-5974.md").write_text(card(kind))
        print("wrote", OUT / f"{kind}-yellowthrow-5974.md", "evals:", eval_rows(kind)[1])
