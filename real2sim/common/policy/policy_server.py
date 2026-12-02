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
                help="override the checkpoint's sampling steps (OFP num_inference_steps, SmolVLA num_steps)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

import lerobot_policy_ofp  # noqa: F401  (registers the "ofp" policy type)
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
if a.num_inference_steps:
    setattr(cfg, "num_steps" if hasattr(cfg, "num_steps") else "num_inference_steps", a.num_inference_steps)
policy = get_policy_class(cfg.type).from_pretrained(a.checkpoint, config=cfg).to(dev).eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=a.checkpoint,
                                     preprocessor_overrides={"device_processor": {"device": dev}})
norm_file = sorted(pathlib.Path(a.checkpoint).glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))[0]
stats = load_file(str(norm_file))
lo, hi = stats["observation.state.min"].to(dev), stats["observation.state.max"].to(dev)
pins = [int(i) for i in ((hi - lo).abs() < 1e-2).nonzero().squeeze(-1).tolist()]
home = torch.tensor(ROBOT_HOME, device=dev)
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
steps = getattr(cfg, "num_steps", getattr(cfg, "num_inference_steps", None))
info = dict(type=cfg.type, sampling_steps=steps, image_keys=keys, image_hw=list(hw), n_action_steps=n_act, horizon=horizon, action_dim=adim,
            pins=pins, task=a.task, checkpoint=a.checkpoint)
print(f"[SERVER] {cfg.type} {a.checkpoint}: {steps} sampling step(s), cameras {keys} at {hw}, chunk {n_act}/{horizon}, action dim {adim}, "
      f"pinned state dims {pins}", flush=True)


def arr(x):
    shape, dtype, buf = x
    return np.frombuffer(buf, dtype=dtype).reshape(shape)


@torch.no_grad()
def predict(req):
    state = torch.from_numpy(arr(req["state"]).copy()).to(dev)
    if pins:
        state[:, pins] = torch.minimum(torch.maximum(home[pins], lo[pins]), hi[pins])
    batch = {"observation.state": state, "task": [a.task] * len(state)}
    for k in keys:
        batch[k] = torch.from_numpy(arr(req["images"][k]).copy()).to(dev).permute(0, 3, 1, 2).float() / 255.0
    policy.reset()
    act = policy.predict_action_chunk(pre(batch))[:, :n_act, :adim]
    return post(act).float().cpu().numpy()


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
