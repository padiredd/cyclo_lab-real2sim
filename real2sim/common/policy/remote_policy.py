"""The sim side of common/policy/policy_server.py: a LeRobot policy that runs in the host's LeRobot environment and is
asked for action chunks over a local socket. Standard library + numpy + torch only (runs inside the Isaac container).
"""
from multiprocessing.connection import Client

import numpy as np
import torch


class RemotePolicy:
    """info: type, image_keys (dataset names), image_hw, n_action_steps, horizon, action_dim, pins (state dims the server
    sets to the robot's home value)."""

    def __init__(self, port, key_file=None):
        key = open(key_file or f"data_local/logs/policy_server_{port}.key", "rb").read()
        self.conn = Client(("127.0.0.1", int(port)), authkey=key)
        self.conn.send(dict(op="info"))
        self.info = self.conn.recv()
        for k, v in self.info.items():
            setattr(self, k, v)
        self.image_hw = tuple(self.image_hw)

    def predict(self, state, images):
        """state (k, 22) raw joint state, images {key: (k, H, W, 3) uint8} at image_hw (torch, any device) ->
        (k, n_action_steps, action_dim) raw joint targets on the state's device."""
        pack = lambda x: (tuple(x.shape), str(x.dtype), x.tobytes())
        self.conn.send(dict(op="predict", state=pack(state.detach().cpu().numpy().astype(np.float32)),
                            images={k: pack(np.ascontiguousarray(images[k].detach().cpu().numpy().astype(np.uint8)))
                                    for k in self.image_keys}))
        shape, dtype, buf = self.conn.recv()
        return torch.from_numpy(np.frombuffer(buf, dtype=dtype).reshape(shape).copy()).to(state.device)

    def stop(self):
        try:
            self.conn.send(dict(op="stop"))
        except OSError:
            pass
