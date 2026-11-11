"""GR00T N1.7 inference server for the sim rollouts (host, GR00T env), so that rollout_policy.py inside the Isaac Sim
container (a different Python) can query a fine-tuned checkpoint over a plain TCP socket (length-prefixed pickle; the
container has no zmq). One request = one batched observation; one reply = the action chunk.

Request:  {"video": {cam: uint8 (B, 1, H, W, 3)}, "state": {"arm_left": float32 (B, 1, 8), "arm_right": (B, 1, 8)},
           "language": {<language key>: [[task], ...]}}     or   {"info": True}   or   {"reset": True}
Reply:    {"action": float32 (B, horizon, 16)}  (arm_left 8 + arm_right 8, absolute joint targets)
          or the info dict {video_keys, state_keys, language_key, action_horizon, embodiment}

Run (host; the GR00T env has flash-attn, so a GPU is needed):
    CUDA_VISIBLE_DEVICES=4 /mount/scratch4/omkar/datasets/envs/groot/bin/python real2sim/infra/groot/groot_server.py \
        --checkpoint checkpoints_train/<run>/<experiment>/checkpoint-20000 --port 5557
"""
import argparse
import importlib.util
import os
import pickle
import socket
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.realpath(os.path.join(HERE, "..", "..", ".."))
GROOT = os.path.join(REPO, "data_local/groot/Isaac-GR00T-n1.7")

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True, help="checkpoint-<step> directory of a launch_finetune.py run")
p.add_argument("--port", type=int, default=5557)
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--modality_config", default=os.path.join(HERE, "ffw_bg2_pick_cube_3cam_config.py"))
p.add_argument("--embodiment", default="new_embodiment")
p.add_argument("--device", default="cuda")
p.add_argument("--groot_repo", default=GROOT)
args = p.parse_args()

args.checkpoint = os.path.abspath(args.checkpoint)   # resolve before the chdir below
sys.path.insert(0, args.groot_repo)
os.chdir(args.groot_repo)   # the training ran from here too (Cosmos symlink / relative paths)
spec = importlib.util.spec_from_file_location("modality_config", args.modality_config)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)          # registers the modality config for NEW_EMBODIMENT
from gr00t.policy.gr00t_policy import Gr00tPolicy  # noqa: E402

t0 = time.time()
policy = Gr00tPolicy(embodiment_tag=args.embodiment, model_path=args.checkpoint, device=args.device)
mc = policy.modality_configs
info = {"video_keys": list(mc["video"].modality_keys), "state_keys": list(mc["state"].modality_keys),
        "language_key": policy.language_key, "action_horizon": len(mc["action"].delta_indices),
        "action_keys": list(mc["action"].modality_keys), "embodiment": str(policy.embodiment_tag),
        "checkpoint": args.checkpoint}
print(f"[GROOT-SERVER] loaded {args.checkpoint} in {time.time() - t0:.0f} s: {info}", flush=True)


def recv_all(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("client closed")
        buf += chunk
    return buf


def recv_msg(conn):
    (n,) = struct.unpack("!Q", recv_all(conn, 8))
    return pickle.loads(recv_all(conn, n))


def send_msg(conn, obj):
    data = pickle.dumps(obj, protocol=4)
    conn.sendall(struct.pack("!Q", len(data)) + data)


srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind((args.host, args.port))
srv.listen(1)
print(f"[GROOT-SERVER] listening on {args.host}:{args.port}", flush=True)
n_req = 0
while True:
    conn, addr = srv.accept()
    try:
        while True:
            req = recv_msg(conn)
            if req.get("info"):
                send_msg(conn, info)
                continue
            if req.get("reset"):
                policy.reset()
                send_msg(conn, {"ok": True})
                continue
            t1 = time.time()
            action, _ = policy.get_action({"video": req["video"], "state": req["state"], "language": req["language"]})
            chunk = np.concatenate([action[k] for k in info["action_keys"]], axis=-1).astype(np.float32)  # (B, T, 16)
            send_msg(conn, {"action": chunk})
            n_req += 1
            if n_req % 20 == 1:
                print(f"[GROOT-SERVER] request {n_req}: batch {chunk.shape[0]} -> {chunk.shape} in {time.time() - t1:.2f} s", flush=True)
    except (ConnectionError, EOFError):
        print("[GROOT-SERVER] client disconnected", flush=True)
    finally:
        conn.close()
