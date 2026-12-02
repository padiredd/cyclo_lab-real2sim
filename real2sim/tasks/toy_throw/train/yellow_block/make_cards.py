"""Write the Hugging Face model cards of the three yellow-block throw runs (dp / fm / cm -yellowthrow-715) into cards/.

The sim-eval numbers are read from the 2026-11-28 eval summaries (data_local/outputs/real2sim/tasks/toy_throw/eval_yb/
<config>/summary.json), so the cards match the evals exactly. Plain python 3, no dependencies:
    python3 real2sim/tasks/toy_throw/train/yellow_block/make_cards.py
"""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
EVAL = REPO_ROOT / "data_local/outputs/real2sim/tasks/toy_throw/eval_yb"
CKPTS = REPO_ROOT / "checkpoints_train"
OUT = Path(__file__).resolve().parent / "cards"
DATASET = "padiredd/Yellow_block_throw_left_arm_only_715"
RAW = REPO_ROOT / "data_local/sim_demos/toy_throw_yellow_bowl"           # collector output behind DATASET (meta.json per episode)
POINTS = REPO_ROOT / "real2sim/tasks/toy_throw/sol62/eval_yb/points_yellow25.json"
LOOK = REPO_ROOT / "real2sim/assets/real_look/look.json"                  # the measured real table (edges in the robot frame)
SHOULDER = (0.006, 0.228)                                                 # left shoulder, env frame (collector's reach rule)

# eval config -> (label, batch-1 ms per action chunk on an RTX A5000, measured with the policy server)
CONFIGS = {"dp_ddim10": ("DP, DDIM 10 steps", 74), "dp_ddpm100": ("DP, DDPM 100 steps", 711),
           "fm_10step": ("flow matching, 10 Euler steps", 77), "fm_4step": ("flow matching, 4 Euler steps", 33),
           "cm_1step": ("consistency, 1 step", 10), "cm_2step": ("consistency, 2 steps", 18)}

RUNS = {
    "dp-yellowthrow-715": dict(
        evals=("dp_ddim10", "dp_ddpm100"), kind="diffusion",
        what="LeRobot diffusion policy (DDPM, 100 training timesteps): ResNet-18 per camera + conditional 1-D U-Net.",
        load="""```python
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

repo = "padiredd/dp-yellowthrow-715"
cfg = PreTrainedConfig.from_pretrained(repo)
cfg.num_inference_steps = 10            # DDIM 10 as in the eval below; leave None for DDPM 100
cfg.noise_scheduler_type = "DDIM"       # only with num_inference_steps
policy = get_policy_class(cfg.type).from_pretrained(repo, config=cfg).eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=repo)
```""",
        notes="Teacher of the consistency model `padiredd/cm-yellowthrow-715` (this repo's root = step 100000)."),
    "fm-yellowthrow-715": dict(
        evals=("fm_10step", "fm_4step"), kind="dpflow",
        what="Rectified-flow matching with the diffusion policy's network unchanged (`dpflow`): x_t = (1 - t) a + t eps, the "
             "U-Net predicts eps - a. Inference: Euler from t = 1 to 0 with `num_flow_steps` steps (default 10).",
        load="""Needs the `lerobot_policy_fastdp` plugin (it registers the `dpflow` and `dpcm` policy types) installed into the
lerobot-cyclo env with `pip install --no-deps -e lerobot_policy_fastdp`. Then:

```python
import lerobot_policy_fastdp  # noqa: F401  registers "dpflow"
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

repo = "padiredd/fm-yellowthrow-715"
cfg = PreTrainedConfig.from_pretrained(repo)
cfg.num_flow_steps = 4                  # 10 by default
policy = get_policy_class(cfg.type).from_pretrained(repo, config=cfg).eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=repo)
```""",
        notes="Trained on an RTX 4090 (lab225)."),
    "cm-yellowthrow-715": dict(
        evals=("cm_1step", "cm_2step"), kind="dpcm",
        what="Consistency distillation (`dpcm`, LCM-style) from the diffusion policy `padiredd/dp-yellowthrow-715` at step "
             "100000: the student starts from the teacher's weights and learns to jump along the teacher's DDIM path. "
             "Inference: `cm_inference_steps` network calls per chunk (default 1).",
        load="""Needs the `lerobot_policy_fastdp` plugin (registers `dpcm`), as for `padiredd/fm-yellowthrow-715`. The
`teacher_path` in `config.json` is a local path used only for training; loading for inference does not need it.

```python
import lerobot_policy_fastdp  # noqa: F401  registers "dpcm"
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

repo = "padiredd/cm-yellowthrow-715"
cfg = PreTrainedConfig.from_pretrained(repo)
cfg.cm_inference_steps = 1              # 2-4 = multistep consistency sampling
policy = get_policy_class(cfg.type).from_pretrained(repo, config=cfg).eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=repo)
```""",
        notes="**Not safe to run on the robot as is**: in the sim eval every episode was flagged jerky (commands up to "
              "11 rad/s, torque estimate up to 213 % of the limit)."),
}


def steps_of(run):
    return sorted(int(p.name) for p in (CKPTS / run / "checkpoints").iterdir() if p.name.isdigit())


def eval_row(cfg_name):
    s = json.loads((EVAL / cfg_name / "summary.json").read_text())
    rows = s["rows"]
    near = [r for r in rows if r["basket_xy"][0] < 0.64]
    far = [r for r in rows if r["basket_xy"][0] >= 0.64]
    label, ms = CONFIGS[cfg_name]
    n = s["episodes"]
    return (f"| {label} | {s['in_basket']}/{n} | {s['picked_up']}/{n} | {s['safe']}/{n} | "
            f"{sum(r['in_basket'] for r in near)}/{len(near)} | {sum(r['in_basket'] for r in far)}/{len(far)} | {ms} |")


def placement(spec):
    """Card section: where the block and the bowl were in the training demos, and the 25 eval layouts, in cm from the
    table's near and left edges (as measured on the real table) and in the robot frame."""
    tab = json.loads(LOOK.read_text())["table"]
    (X0, X1), (Y0, Y1) = tab["x"], tab["y"]
    near, left = (lambda x: 100 * (x - X0)), (lambda y: 100 * (Y1 - y))
    demos = [m for m in (json.loads(f.read_text()) for f in sorted(RAW.glob("*/episode_*/meta.json")))
             if m["success"] and m["safe"]]
    assert len(demos) == 715, len(demos)

    def ranges(key):
        xs, ys = [m[key][0] for m in demos], [m[key][1] for m in demos]
        return (f"{near(min(xs)):.0f}-{near(max(xs)):.0f} | {left(max(ys)):.0f}-{left(min(ys)):.0f} | "
                f"x {min(xs):.2f} to {max(xs):.2f}, y {min(ys):+.2f} to {max(ys):+.2f}")
    byaw = [m["block_yaw_deg"] for m in demos]
    sx, sy = SHOULDER
    pts = json.loads(POINTS.read_text())["points"]
    res = {c: {r["id"]: r for r in json.loads((EVAL / c / "summary.json").read_text())["rows"]} for c in spec["evals"]}

    def outcome(r):
        s = "in bowl" if r["in_basket"] else ("missed" if r["picked_up"] else "not picked")
        return s if r["safe"] else s + ", unsafe"
    head = " | ".join(CONFIGS[c][0] for c in spec["evals"])
    rows = "\n".join(
        f"| {p['id']:02d} | {near(p['toy_xy'][0]):.1f} | {left(p['toy_xy'][1]):.1f} | {p['block_yaw_deg']:+.0f} | "
        f"{near(p['basket_xy'][0]):.1f} | {left(p['basket_xy'][1]):.1f} | {p['bowl_yaw_deg']:.0f} | "
        + " | ".join(outcome(res[c][p['id']]) for c in spec["evals"]) + " |" for p in pts)
    far = near(0.64)
    tip = ("" if spec["kind"] == "dpcm" else
           f"\n\nIn the sim eval this policy scored mostly on far bowls (centre {far:.0f} cm or more from the near edge); on "
           "nearer bowls the block usually flew past. For a first real test, put the bowl in the far part of its range.")
    return f"""## Where to put the block and the bowl

Distances go to the **centre** of each object: from the table's near edge (the robot's side) and from the table's left
edge (the robot's left). Table: {100 * (Y1 - Y0):.0f} x {100 * (X1 - X0):.0f} cm from the near edge to the foam board,
as measured on the real table (the sim uses the same table). (x, y) = robot base frame in m, x forward, y to the
robot's left.

**Range covered by the 715 training demos** (the policy has not seen anything outside it):

| object | from the near edge (cm) | from the left edge (cm) | robot frame (m) | rotation |
|---|---|---|---|---|
| yellow block | {ranges('toy_xy')} | long side pointing forward (toward the board), turned up to {max(abs(v) for v in byaw):.0f} deg either way |
| bowl | {ranges('basket_xy')} | any (all angles were used) |

Two more rules of the demo generator: the block is at most 45 cm from the left shoulder (the shoulder sits
{-near(sx):.0f} cm behind the near edge and {left(sy):.0f} cm from the left edge), and the block is at least 26 cm further
left than the bowl centre. The bowl centres were spread over the rectangle above (20 aim points 8 cm apart,
each +-4 cm).{tip}

**The 25 eval layouts** (all inside the range above). Block angle: 0 = long side pointing forward, + = turned
counter-clockwise seen from above. Bowl angle: 0 = the high side of the rim toward the board, + = counter-clockwise.

| layout | block: near edge (cm) | block: left edge (cm) | block angle (deg) | bowl: near edge (cm) | bowl: left edge (cm) | bowl angle (deg) | {head} |
|---|---|---|---|---|---|---|{'---|' * len(spec['evals'])}
{rows}
"""


def card(run, spec):
    steps = steps_of(run)
    last = steps[-1]
    tc = json.loads((CKPTS / run / "checkpoints" / f"{last:06d}" / "pretrained_model" / "train_config.json").read_text())
    others = ", ".join(f"`step-{s}/`" for s in steps[:-1])
    o, sch = tc["optimizer"], tc.get("scheduler") or {}
    optim = (f"{o['type'].capitalize()} lr {o['lr']:g} (betas {tuple(o.get('betas', ()))}, weight decay {o['weight_decay']:g}), "
             f"{sch.get('name', 'constant')} schedule with {sch.get('num_warmup_steps', 0)} warm-up steps")
    aug = "on" if tc["dataset"]["image_transforms"]["enable"] else "off"
    table = "\n".join(eval_row(c) for c in spec["evals"])
    miss = ("" if spec["kind"] == "dpcm" else " Most misses land 8-27 cm past the bowl, so the bowl distance decides the"
            " result more than the policy's aim.")
    return f"""---
library_name: lerobot
tags: [LeRobot, {spec['kind']}, robotics, ffw-sg2, throwing]
datasets: [{DATASET}]
---
# {run}

Left arm of the ROBOTIS FFW SG2 picks up a yellow foam block (4 7/8 x 1 7/8 x 1 1/2 in) and throws it into a blue
slanted bowl on the table; the right arm hangs unpowered. Trained only on simulated demonstrations.

{spec['what']}

Repo root = step {last} (`from_pretrained("padiredd/{run}")`); intermediate checkpoints: {others}. Model weights and
pre/post-processors only (no optimizer state). {spec['notes']}

## Training

| | |
|---|---|
| dataset | [`{DATASET}`](https://huggingface.co/datasets/{DATASET}): 715 sim episodes, 202,426 frames at 15 fps |
| observation | `observation.state` 14: left arm joints 1-7, left gripper, head 2, lift, base odometry 3 (the last 6 do not move in the data); head + left wrist cameras stretched to 240 x 240 |
| action | 8: left arm joints 1-7 + gripper, absolute joint positions at 15 Hz |
| network | ResNet-18 per camera + conditional 1-D U-Net (the LeRobot diffusion policy's), n_obs_steps 1, horizon 64, n_action_steps 32 |
| recipe | {tc.get('steps')} steps, batch {tc.get('batch_size')}, {optim}, image augmentation {aug}, seed {tc.get('seed')} |
| code | ROBOTIS lerobot-cyclo fork{'' if spec['kind'] == 'diffusion' else ' + the `lerobot_policy_fastdp` plugin'} |

## Simulation evaluation (2026-11-28)

25 fixed block / bowl layouts (seed 2027). Isaac Sim 5.1 with the real-lab look (camera colour, lens and table
measured from the real robot), synchronous loop (each chunk computed while the robot waits), 480 control steps (32 s)
per episode. Safe = passed the safety gate on every physics step: joint limits, 4.8 rad/s, torque <= 70 % of the
SG2 effort limits, clearance to the table, torso and right arm. Near / far = bowl centre closer / further than
x 0.64 m from the robot base. ms = one action chunk at batch 1 on an RTX A5000.

| sampler | in bowl | picked up | safe | in bowl, near bowls | in bowl, far bowls | ms / chunk |
|---|---|---|---|---|---|---|
{table}

Caveats: the demonstrations were collected in Isaac Sim 6.2, this eval ran in 5.1 with the bowl rendered opaque
(a translucent material renders black in 5.1).{miss} Not tested on the real robot.

{placement(spec)}"""


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for run, spec in RUNS.items():
        (OUT / f"{run}.md").write_text(card(run, spec))
        print("wrote", OUT / f"{run}.md")
