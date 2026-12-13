# Bulldozer: a NAO wrestling controller for Webots

A Python controller for the [Humanoid Robot Wrestling Competition](https://github.com/cyberbotics/wrestling)
on webots.cloud: two simulated NAO robots in a 2 m ring. A robot loses when its head stays low (fallen or
off the ring) for 10 seconds. If nobody is knocked out in 3 minutes, the robot that covered more of the
ring wins.

This repository is a course demo, built from the official template. It is **not** submitted to the
webots.cloud leaderboard: the template's GitHub workflows, which send every push to the competition
for evaluation, were removed.

## What the robot does

`controllers/participant/participant.py`, a small state machine:

1. **Charge.** Walks at the opponent with the template's inverse-kinematics gait, steering with the top
   camera. The opponent is found by the colour of its plastic parts (blue if we are the red robot,
   crimson if we are blue), in `vision.py`.
2. **Push.** Walks through the opponent to knock it over or off the ring.
3. **Stop at the edge.** The bottom camera measures how much mat is left in front of the feet (the orange
   edge stripe and the parquet floor are matched by colour; robots are not). While pushing, the opponent
   hides the edge, so dead reckoning takes over: yaw from the gyro, distance from the measured walking
   speed (0.22 m/s). Near the edge the robot backs off and turns back to the centre.
4. **Get up.** `getup.py` replaces the template's `FallDetection`: it waits for the Stand motion to end
   before the gait takes the legs back, rolls off a side fall with the shoulder, and retries.
5. **Patrol.** If the opponent is out of sight for 6 s, it walks a square around the ring to raise its
   coverage score.

The world runs unsynchronised (the simulation does not wait for the controller), so camera images are
processed every 4th step and odometry uses the real elapsed time.

One change to the template: `controllers/utils/kinematics.py` used `np.Inf`, which NumPy 2 removed.

## Results so far

Local 3-minute games of the code in this repository, our robot as red, against the template's example
robots. Every game ended in a knock-out.

| Opponent | Won |
|---|---|
| Template default (waves in place) | 1 of 1 (pushed off the ring) |
| Alice | 1 of 1 |
| Eve | 2 of 3 |
| David | 0 of 3 |
| Fatima | 0 of 1 |
| Itself (mirror) | 0 of 3 as red |

The losses have one cause: after a fall on its back in a collision, the template's `GetUpBack` motion
rises to about 0.36 m and falls back, several times in a row, until the 10-second knock-out count runs out.
A sturdier get-up motion is the next thing to improve. The results vary from game to game: the world runs
unsynchronised, so small timing differences change the collisions.

## Running it locally

Needs Linux, Python 3.10 and `xvfb-run` (for headless games).

```bash
mkdir -p .webots && curl -L -o .webots/webots.tar.bz2 https://github.com/cyberbotics/webots/releases/download/R2023b/webots-R2023b-x86-64.tar.bz2
tar -xjf .webots/webots.tar.bz2 -C .webots && rm .webots/webots.tar.bz2
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python numpy opencv-python-headless scipy ahrs
.venv/bin/python scripts/fetch_assets.py      # textures and PROTO files the world needs, fetched once
```

Example opponents, for `--blue alice|david|eve|fatima`:

```bash
for r in alice david eve fatima; do git clone --depth 1 https://github.com/cyberbotics/wrestling-$r.git .refs/wrestling-$r; done
```

Then:

```bash
.venv/bin/python scripts/match.py --blue david --live     # watch a game in a Webots window, real time
.venv/bin/python scripts/match.py --blue eve --trace      # headless game, positions every second
.venv/bin/python scripts/match.py --blue eve --movie game.mp4
.venv/bin/python scripts/tournament.py --rounds 2         # every opponent, results table
```

`--blue self` plays the robot against itself. `WRESTLER_DEBUG=1` prints the robot's state changes.

## Files

- `controllers/participant/`: `participant.py` (behaviour), `vision.py` (opponent and edge detection),
  `getup.py` (fall recovery), `participant.json` (name shown by the competition)
- `controllers/utils/`, `controllers/motions/`, `worlds/`, `protos/`: the competition template (Cyberbotics,
  Apache 2.0, see `LICENSE`)
- `scripts/match.py`, `scripts/tournament.py`: local games; `scripts/fetch_assets.py`: asset mirror
