# Facts

## Robot

- A two-arm robot standing at a table. **Only the left arm moves**; the right arm and the body stay where they start.
- Each arm has 7 joints and a two-finger gripper. Control and recording run at **15 Hz**.
- **TCP** (tool centre point) = the midpoint between the two fingertips. Its **approach axis** is the TCP's z axis
  (from the wrist toward the fingertips) and its **closing axis** is the TCP's x axis (the direction the fingers close
  along). The finger pads extend about **4 cm past the TCP** along the approach axis.
- At the start of every episode the arm is in the same pose, with the fingers open.

## Scene

- Env frame: x forward from the robot, y to the robot's left, z up; metres. The table top is at about 0.743 m.
- The **drawer unit** (white steel mesh, 34.3 cm deep x 29.9 cm wide x 55.9 cm tall, three drawers) stands on the
  table in front of the robot with its front facing the robot. It is fixed: it cannot slide or tip.
  Its position is the same in every episode.
- Each drawer slides straight out along the unit's x axis, from 0 (shut) to 22.9 cm. The drawers' runners resist fast
  motion (like real drawer slides).
- The bottom drawer's front strip is 2.2 cm tall and 2 mm thick and spans the drawer's width; `api.drawer_front()`
  gives the centre of its outer face.
- A small block lies on the right side of the table. It is not part of the task.

## Episode

- At the start: the top and middle drawers are shut; the **bottom drawer is open by between 5 and 22 cm** (different
  in each episode).
- The episode ends when `play_once` returns, or after **20 s** (300 ticks).

## Success

An episode succeeds when `play_once` returned within the 20 s and, at that moment:
- the bottom drawer is within **1.0 cm** of shut, and
- the top and middle drawers are within **0.5 cm** of shut.
