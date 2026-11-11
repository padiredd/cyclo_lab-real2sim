"""Extract leader commands and joint states from a ROBOTIS episode .mcap into a .npz."""
import sys
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

path, out = sys.argv[1], sys.argv[2]
LEFT = "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory"
RIGHT = "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory"
data = {LEFT: ([], []), RIGHT: ([], []), "/joint_states": ([], [])}
names = {}
t0 = None
with open(path, "rb") as f:
    for schema, ch, msg, dec in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=list(data)):
        t0 = msg.log_time if t0 is None else t0
        t = (msg.log_time - t0) * 1e-9
        if ch.topic == "/joint_states":
            names[ch.topic] = list(dec.name)
            vals = list(dec.position)
        else:
            names[ch.topic] = list(dec.joint_names)
            vals = list(dec.points[-1].positions)
        data[ch.topic][0].append(t)
        data[ch.topic][1].append(vals)
np.savez(
    out,
    left_t=np.array(data[LEFT][0]), left_q=np.array(data[LEFT][1]), left_names=np.array(names[LEFT]),
    right_t=np.array(data[RIGHT][0]), right_q=np.array(data[RIGHT][1]), right_names=np.array(names[RIGHT]),
    js_t=np.array(data["/joint_states"][0]), js_q=np.array(data["/joint_states"][1]),
    js_names=np.array(names["/joint_states"]),
)
L = np.array(data[LEFT][1])
print("left cmd", L.shape, "gripper_l range", L[:, 7].min().round(3), L[:, 7].max().round(3))
g = L[:, 7]; t = np.array(data[LEFT][0])
print("gripper_l first > 0.5 at t =", t[np.argmax(g > 0.5)].round(3), "s; duration", t[-1].round(2))
R = np.array(data[RIGHT][1]); print("gripper_r range", R[:, 7].min().round(3), R[:, 7].max().round(3))
