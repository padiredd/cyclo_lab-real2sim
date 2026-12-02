# Facts

## Robot

- A two-arm robot standing at a table. **Only the left arm moves**; the right arm and the body stay where they start.
- Each arm has 7 joints and a two-finger gripper. Control and recording run at **15 Hz**.
- **TCP** (tool centre point) = the midpoint between the two fingertips. Its **approach axis** is the TCP's z axis
  (from the wrist toward the fingertips) and its **closing axis** is the TCP's x axis (the direction the fingers close
  along). The finger pads extend about **4 cm past the TCP** along the approach axis.
- At the start of every episode the arm is in the same pose: the hand is about 20 cm above the table, over the area
  where the cup stands, fingers pointing down (tilted about 15 deg forward), fingers open (finger value 0.157).
  The fingertips start at about the height of the cup's rim, and the cup may stand right under them.

## Gripper

The finger value sets how far apart the two pads are (measured with nothing between them):

| finger value | 0.00 | 0.157 (start) | 0.30 | 0.45 | 0.53 | 0.60 | 0.70 | 0.80 | 0.90 | 1.00 | 1.10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pad opening (mm) | 105 | 95 | 84 | 70 | 63 | 56 | 45 | 34 | 23 | 12 | 0 |

- 1.10 is the mechanical end (the pads touch). Commands up to 1.40 are accepted; a command the fingers cannot reach
  only makes them press harder, up to the gripper's force limit of about 57 N at the pads.
- As the fingers close, the pads also move forward along the approach axis: about 1.5 cm further forward at 0.60
  and 2 cm at 1.10 than at 0.157.

## Scene

- Env frame: x forward from the robot, y to the robot's left, z up; metres. The table top is at about 0.743 m.
- **The cup**: a plastic tumbler standing upright on the table, open end up. 15.9 cm tall, 8.9 cm across the rim,
  6.0 cm across the bottom, straight tapered sides, 35 g, empty. `api.cup()` gives the centre of its bottom.
- How the cup is built in this simulation (what the fingers actually touch):
  - its wall is **12 mm thick** (it is drawn thinner); the inside is hollow above 5 cm from the bottom;
  - the lowest 5 cm is solid; between 2.5 and 5 cm from the bottom the outside is a straight cylinder 7.0 cm across;
  - the top 3 cm of the wall is straight (vertical) too.
- The cup is light and nothing holds it down: it slides or tips over when it is pushed.
- A small block lies on the right side of the table. It is not part of the task.

## Episode

- The cup's position is different in each episode: its centre is within **x 0.46 to 0.54 m, y 0.14 to 0.26 m**
  (in front of the robot, a little to its left).
- The episode ends when `play_once` returns, or after **20 s** (300 ticks).

## Success

An episode succeeds when `play_once` returned within the 20 s and, **1 second after it returned** (the hand keeps its
last command during that second):
- the cup's bottom is at least **5 cm above the table**, and
- the cup is still at the hand.

How the hand holds the cup (from above or from the side, where on the cup, how tilted the cup ends up) is not part of
this success test.
