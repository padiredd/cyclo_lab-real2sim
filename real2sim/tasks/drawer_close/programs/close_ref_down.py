# Reference (HIDDEN from the agents): close the bottom drawer by pushing its front strip with the closed fingers, hand
# pointing straight down in front of the strip. Only used to check the task is solvable and to set the reference numbers.
TIP = 0.040          # pads extend this far past the TCP along the approach axis (down)
FRONT = 0.012        # TCP this far in front of the strip's face at contact (half the closed fingers' thickness + margin)
PAD_DOWN = 0.025     # TCP this far above the strip's centre: the pads span [-0.015, +0.025] around it
GAP = 0.04
RISE = 0.08
OVERSHOOT = 0.004
PUSH_SPEED = 0.10


def play_once(api, rng):
    f = api.part("drawer_front")
    out = api.rotate(f.quat, [1.0, 0.0, 0.0])
    opening = float(api.value("drawer_open")[2])
    down = np.array([0.0, 0.0, -1.0])
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(up, out)                              # along the strip: the fingers close across it
    yield from api.set_gripper(api.grip_close, dur_s=0.5)
    contact = f.pos + out * FRONT + up * PAD_DOWN
    yield from api.move_to(api.pose_from_axes(contact + out * GAP + up * RISE, down, side), dur_s=1.5, tag="reach")
    yield from api.move_to(api.pose_from_axes(contact + out * GAP, down, side), dur_s=0.8, tag="approach")
    yield from api.move_to(api.pose_from_axes(contact, down, side), dur_s=0.5, tag="approach")
    goal = contact - out * (opening + OVERSHOOT)
    yield from api.move_to(api.pose_from_axes(goal, down, side), dur_s=max(0.6, (opening + OVERSHOOT) / PUSH_SPEED),
                           tag="final", extra_s=0.7)
    yield from api.move_to(api.pose_from_axes(goal + out * 0.03 + up * 0.08, down, side), dur_s=0.8, tag="retreat",
                           extra_s=0.5)
    return {"success": float(api.value("drawer_open")[2]) < 0.01, "status": "OK"}
