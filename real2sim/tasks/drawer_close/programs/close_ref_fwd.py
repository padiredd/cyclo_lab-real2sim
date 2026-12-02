# Reference (HIDDEN from the agents): close the bottom drawer by pushing its front strip with the fingertips, hand pointing
# forward into the drawer, fingers closed. Only used to check the task is solvable and to set the reference numbers.
TIP = 0.040          # pads extend this far past the TCP along the approach axis
GAP = 0.04           # stand-off in front of the strip before the push
RISE = 0.06          # come in this much above the strip height
OVERSHOOT = 0.004    # push this far past shut (the frame stops the drawer)
PUSH_SPEED = 0.10    # m/s


def play_once(api, rng):
    f = api.part("drawer_front")
    out = api.rotate(f.quat, [1.0, 0.0, 0.0])            # out of the drawer, toward the robot
    opening = float(api.value("drawer_open")[2])
    approach = -out
    yield from api.set_gripper(api.grip_close, dur_s=0.5)
    pre = f.pos + out * (TIP + GAP) + np.array([0.0, 0.0, RISE])
    yield from api.move_to(api.pose_from_axes(pre, approach), dur_s=1.5, tag="reach")
    start = f.pos + out * (TIP + 0.005)
    yield from api.move_to(api.pose_from_axes(start, approach), dur_s=0.8, tag="approach")
    goal = f.pos + out * (TIP - opening - OVERSHOOT)
    yield from api.move_to(api.pose_from_axes(goal, approach), dur_s=max(0.6, (opening + OVERSHOOT) / PUSH_SPEED),
                           tag="final", extra_s=0.7)
    yield from api.move_to(api.pose_from_axes(goal + out * 0.06, approach), dur_s=0.8, tag="retreat", extra_s=0.5)
    return {"success": float(api.value("drawer_open")[2]) < 0.01, "status": "OK"}
