# Bulldozer: a NAO wrestling controller for Webots

A Python controller for the [Humanoid Robot Wrestling Competition](https://github.com/cyberbotics/wrestling)
on webots.cloud: two simulated NAO robots in a 2 m ring. A robot loses when its head stays low (fallen or
off the ring) for 10 seconds. If nobody is knocked out in 3 minutes, the robot that covered more of the
ring wins.

This repository is a course demo, built from the official template. It is **not** submitted to the
webots.cloud leaderboard: the template's GitHub workflows, which send every push to the competition
for evaluation, were removed.

## The decision maker: a fine-tuned language model

Four times a second the robot writes down its situation as a short sentence, and a language model
picks its next move. The design is the same as our MazePilot drone's decision model:

```
A robot is wrestling in a ring. Opponent: ahead, touching, in view. Mat ahead: edge near.
Ring edge ahead: yes. Room behind: yes. Centre of ring: to the side. Doing: attack, for a short time.
Next move:  ->  attack / retreat / center / search / patrol
```

- **Model:** [TinyStories-8M](https://huggingface.co/roneneldan/TinyStories-8M) (GPT-Neo, 19.7M
  parameters), fine-tuned from the base model. One forward pass; the logits of the five action words at
  the last position give a probability for each move. It never generates text, so it always answers with
  a valid move.
- **Training data:** every situation the robot can describe (2400 prompts; `controllers/participant/policy.py`),
  labelled by the hand-written rule the robot used before (`rule_policy`). 15 epochs on CPU, about 10 minutes.
- **How well it learned the rule** (`scripts/train_brain.py`):

  | Model | Agreement with the rule |
  |---|---|
  | TinyStories-8M before fine-tuning | 12.5 % (480 held-out prompts) |
  | Fine-tuned on 80 % of the prompts | 95.0 % on the other 20 %, which it never saw |
  | Fine-tuned on all prompts (the model the robot uses) | 100 % (2400 of 2400) |

- **Running it:** `brain.py` runs the checkpoint's forward pass in NumPy, so the robot needs neither
  PyTorch nor transformers (importing them took about 5 s, while the unsynchronised world kept running).
  The training script checks that the NumPy pass and PyTorch choose the same move on all 2400 prompts
  (largest logit difference 1e-5). A new prompt takes about 15 ms; answers are cached per prompt.
- **What stays in code:** the cameras, steering, the gait, getting up, and a safety check that overrides
  a model choice that would walk onto the ring edge or back off the ring. It also counts how often it had
  to step in.

`WRESTLER_DECIDER=rules` makes the hand-written rule decide instead, for comparison.

## What the robot does

`controllers/participant/participant.py`. Charging (attack), backing off and turning to the centre
(retreat, center), searching and patrolling are the model's moves; getting up is always code.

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

Local 3-minute games with the language model deciding, our robot as red, against the template's example
robots (`scripts/tournament.py --rounds 2`). Every game ended in a knock-out. In all 12 games the model
was loaded before the first step, and the safety check never had to override it.

| Opponent | Won |
|---|---|
| Template default (waves in place) | 2 of 2 (pushed off the ring) |
| Alice | 2 of 2 |
| Eve | 1 of 2 |
| David | 1 of 2 |
| Fatima | 1 of 2 |
| Itself (mirror, both robots run the model) | 0 of 2 as red |
| **Total** | **7 of 12** |

Earlier, with the hand-written rule deciding, the robot won 4 of 12 against the same set. The model
learned that rule exactly, so the difference is the game-to-game variation, not a better strategy: the
world runs unsynchronised, and small timing differences change the collisions.

The losses have one cause: after a fall in a collision, the template's get-up motions (`GetUpFront`,
`GetUpBack`) lift the robot partway and it falls again, several times in a row, until the 10-second
knock-out count runs out. Sturdier get-up motions are the next thing to improve.

## Running it locally

Needs Linux, Python 3.10 and `xvfb-run` (for headless games).

```bash
mkdir -p .webots && curl -L -o .webots/webots.tar.bz2 https://github.com/cyberbotics/webots/releases/download/R2023b/webots-R2023b-x86-64.tar.bz2
tar -xjf .webots/webots.tar.bz2 -C .webots && rm .webots/webots.tar.bz2
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python numpy opencv-python-headless scipy ahrs safetensors tokenizers
.venv/bin/python scripts/fetch_assets.py      # textures and PROTO files the world needs, fetched once
```

The trained model (80 MB) is attached to the GitHub release, not stored in git:

```bash
gh release download v0.2 -R tugra8005/webots-wrestling-bulldozer -p brain-wrestling.zip && unzip brain-wrestling.zip -d checkpoints/
```

Or train it again (needs PyTorch and transformers; downloads TinyStories-8M):

```bash
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python transformers
.venv/bin/python scripts/train_brain.py           # 80/20 holdout run: how well it generalises
.venv/bin/python scripts/train_brain.py --final   # train on all prompts, save checkpoints/brain-wrestling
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

- `controllers/participant/`: `participant.py` (sensing and acting), `policy.py` (situation as text, the
  rule), `brain.py` (the language model), `vision.py` (opponent and edge detection), `getup.py` (fall
  recovery), `participant.json` (name shown by the competition)
- `scripts/train_brain.py`: fine-tuning and the NumPy-vs-PyTorch check
- `controllers/utils/`, `controllers/motions/`, `worlds/`, `protos/`: the competition template (Cyberbotics,
  Apache 2.0, see `LICENSE`)
- `scripts/match.py`, `scripts/tournament.py`: local games; `scripts/fetch_assets.py`: asset mirror
