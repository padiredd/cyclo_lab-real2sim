"""A LeRobot policy behind a local socket, for sim evals of policies that cannot be loaded inside the Isaac container
(no LeRobot there): OFP (plugin real2sim/infra/lerobot_policy_ofp), SmolVLA, ... The policy runs with LeRobot's own
class, pre-processor and post-processor, exactly as a LeRobot deployment loads the checkpoint. The sim side is
common/policy/remote_policy.py (RemotePolicy).

    CUDA_VISIBLE_DEVICES=4 /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python real2sim/common/policy/policy_server.py \
        --checkpoint checkpoints_train/<run>/checkpoints/last/pretrained_model --port 5611

Request  {"op": "info"}                      -> image keys (the dataset's names) + size, chunk sizes, pinned state dims
         {"op": "predict", state, images}    -> raw action chunks (k, n_action_steps, action_dim), float32
         {"op": "stop"}
Arrays travel as (shape, dtype, bytes). The socket is bound to 127.0.0.1 and needs the key in --key_file (mode 600).

State dims whose training range is < 1e-2 (idle joints, odometry) enter at the robot's home value clamped to the
training range, as the robot's deploy patch and the DP evals do (common/policy/deploy_queue.py deploy_state).
"""
import argparse, os, pathlib, secrets, sys, time
from multiprocessing.connection import Listener

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--port", type=int, default=5611)
ap.add_argument("--key_file", default=None, help="default data_local/logs/policy_server_<port>.key")
ap.add_argument("--task", default="pick up the panda with the left arm and throw it underhand into the basket",
                help="language instruction (policies with a tokenizer step)")
ap.add_argument("--image_hw", type=int, nargs=2, default=None,
                help="image size the sim sends = the training dataset's (default: the config's image shape; 240 240 "
                     "for SmolVLA, whose config keeps the base model's 256 x 256)")
ap.add_argument("--num_inference_steps", type=int, default=None,
                help="override the checkpoint's sampling steps (diffusion num_inference_steps, dpflow num_flow_steps, "
                     "dpcm cm_inference_steps, OFP num_inference_steps, SmolVLA num_steps)")
ap.add_argument("--scheduler", choices=("DDPM", "DDIM"), default=None, help="diffusion policy: the sampler")
ap.add_argument("--bench", type=int, default=30, help="time this many batch-1 predictions at start-up (0 = off)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--full_horizon", action="store_true",
                help="diffusion-type policies: return every predicted step (64), not only the first n_action_steps (32); "
                     "the reported n_action_steps stays 32 (toy_throw/handover_check)")
a = ap.parse_args()

for _plugin in ("lerobot_policy_ofp", "lerobot_policy_fastdp"):   # register the plugin policy types that are installed
    try:
        __import__(_plugin)
    except ImportError:
        pass
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from safetensors.torch import load_file

ROBOT_HOME = (-1.5994, 0.4105, -2.3, -1.0982, 2.0193, 0.7225, 0.1107, 0.2577,          # = deploy_queue.ROBOT_HOME
              -1.5994, -0.4105, 2.3, -1.0982, -2.0193, 0.7225, -0.1107, 0.2577,
              0.7563, 0.0077, -0.0852, 0.0, 0.0, 0.0)
dev = "cuda"
torch.manual_seed(a.seed)
cfg = PreTrainedConfig.from_pretrained(a.checkpoint)
cfg.device = dev
STEP_FIELD = {"dpflow": "num_flow_steps", "dpcm": "cm_inference_steps"}.get(
    cfg.type, "num_steps" if hasattr(cfg, "num_steps") else "num_inference_steps")
if a.num_inference_steps:
    setattr(cfg, STEP_FIELD, a.num_inference_steps)
if a.scheduler:
    assert cfg.type == "diffusion", "--scheduler is for the diffusion policy"
    cfg.noise_scheduler_type = a.scheduler
if hasattr(cfg, "pretrained_backbone_weights"):
    cfg.pretrained_backbone_weights = None       # the encoder weights come from the checkpoint (no ImageNet download)
policy = get_policy_class(cfg.type).from_pretrained(a.checkpoint, config=cfg).to(dev).eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=a.checkpoint,
                                     preprocessor_overrides={"device_processor": {"device": dev}})
norm_file = sorted(pathlib.Path(a.checkpoint).glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))[0]
stats = load_file(str(norm_file))
lo, hi = stats["observation.state.min"].to(dev), stats["observation.state.max"].to(dev)
pins = [int(i) for i in ((hi - lo).abs() < 1e-2).nonzero().squeeze(-1).tolist()]
SDIM = int(lo.shape[0])
LEFT14 = list(range(8)) + list(range(16, 22))   # left-arm-only policies: left arm 7 + grip, head 2, lift, odometry 3
assert SDIM in (22, 14), f"state dim {SDIM}"
home = torch.tensor(ROBOT_HOME, device=dev)[LEFT14 if SDIM == 14 else slice(None)]
rename = {}
for step in pre.steps:
    rename.update(getattr(step, "rename_map", None) or {})
back = {v: k for k, v in rename.items()}
keys = [back.get(k, k) for k in cfg.image_features]              # the names the dataset (and the sim) uses
hw = tuple(a.image_hw) if a.image_hw else ((240, 240) if cfg.type == "smolvla"
                                           else tuple(next(iter(cfg.image_features.values())).shape[1:]))
n_act = int(cfg.n_action_steps)
horizon = int(getattr(cfg, "horizon", getattr(cfg, "chunk_size", n_act)))
adim = int(cfg.action_feature.shape[0])
n_out = n_act
if a.full_horizon:      # the policy slices its prediction to [n_obs_steps - 1 : + n_action_steps]; ask it for all of it
    assert cfg.type in ("diffusion", "dpflow", "dpcm"), "--full_horizon is for the diffusion-type policies"
    n_out = horizon - int(cfg.n_obs_steps) + 1
    policy.config.n_action_steps = n_out
steps = getattr(cfg, STEP_FIELD, None)
if cfg.type == "diffusion":
    steps = f"{cfg.noise_scheduler_type}-{cfg.num_inference_steps or cfg.num_train_timesteps}"
info = dict(type=cfg.type, sampling_steps=steps, image_keys=keys, image_hw=list(hw), n_action_steps=n_act, horizon=horizon, action_dim=adim,
            state_dim=SDIM, pins=pins, task=a.task, checkpoint=a.checkpoint)
print(f"[SERVER] {cfg.type} {a.checkpoint}: {steps} sampling step(s), cameras {keys} at {hw}, chunk {n_act}/{horizon}, action dim {adim}, "
      f"state dim {SDIM}, pinned state dims {pins}", flush=True)


def arr(x):
    shape, dtype, buf = x
    return np.frombuffer(buf, dtype=dtype).reshape(shape)


@torch.no_grad()
def predict(req):
    state = torch.from_numpy(arr(req["state"]).copy()).to(dev)
    if state.shape[1] == 22 and SDIM == 14:      # the sim sends the full 22-dim state; keep the left-arm-only dims
        state = state[:, LEFT14]
    if pins:
        state[:, pins] = torch.minimum(torch.maximum(home[pins], lo[pins]), hi[pins])
    batch = {"observation.state": state, "task": [a.task] * len(state)}
    for k in keys:
        batch[k] = torch.from_numpy(arr(req["images"][k]).copy()).to(dev).permute(0, 3, 1, 2).float() / 255.0
    policy.reset()
    b = pre(batch)
    if cfg.type in ("diffusion", "dpflow", "dpcm") and b["observation.state"].ndim == 2:
        b["observation.state"] = b["observation.state"].unsqueeze(1)     # (k, n_obs_steps = 1, D), as the DP expects
    act = policy.predict_action_chunk(b)[:, :n_out, :adim]
    return post(act).float().cpu().numpy()


if a.bench:     # inference time per chunk at batch 1 (what one robot sees): home state, mid-grey images
    pack = lambda x: (tuple(x.shape), str(x.dtype), x.tobytes())
    req = dict(state=pack(torch.tensor(ROBOT_HOME).numpy()[None].astype(np.float32)),
               images={k: pack(np.full((1, *hw, 3), 128, np.uint8)) for k in keys})
    for _ in range(5):
        predict(req)
    torch.cuda.synchronize()
    ts = []
    for _ in range(a.bench):
        t0 = time.time()
        predict(req)
        torch.cuda.synchronize()
        ts.append(1000 * (time.time() - t0))
    info["bench_ms"] = dict(median=round(float(np.median(ts)), 1), p90=round(float(np.percentile(ts, 90)), 1), n=a.bench,
                            gpu=torch.cuda.get_device_name())
    print(f"[SERVER] bench: batch-1 chunk {info['bench_ms']['median']} ms median, {info['bench_ms']['p90']} ms p90 "
          f"({a.bench} calls, {info['bench_ms']['gpu']}; includes pre/post-processing)", flush=True)

key_file = a.key_file or f"data_local/logs/policy_server_{a.port}.key"
key = secrets.token_bytes(32)
fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
os.write(fd, key)
os.close(fd)
calls, t_sum = 0, 0.0
with Listener(("127.0.0.1", a.port), authkey=key) as srv:
    print(f"[SERVER] ready on 127.0.0.1:{a.port} (key {key_file})", flush=True)
    while True:
        with srv.accept() as conn:
            try:
                while True:
                    req = conn.recv()
                    if req["op"] == "info":
                        conn.send(info)
                    elif req["op"] == "predict":
                        t0 = time.time()
                        out = predict(req)
                        torch.cuda.synchronize()
                        calls, t_sum = calls + 1, t_sum + time.time() - t0
                        conn.send((out.shape, str(out.dtype), out.tobytes()))
                        if calls in (1, 2, 10) or calls % 100 == 0:
                            print(f"[SERVER] {calls} calls, last batch {len(out)}: {1000 * (time.time() - t0):.0f} ms, "
                                  f"mean {1000 * t_sum / calls:.0f} ms", flush=True)
                    elif req["op"] == "stop":
                        print(f"[SERVER] stop after {calls} calls, mean {1000 * t_sum / max(calls, 1):.0f} ms", flush=True)
                        sys.exit(0)
            except EOFError:
                print(f"[SERVER] client left after {calls} calls, mean {1000 * t_sum / max(calls, 1):.0f} ms", flush=True)
