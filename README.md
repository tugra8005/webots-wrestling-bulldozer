# Bulldozer: a NAO wrestling controller for Webots

A Python controller for the [Humanoid Robot Wrestling Competition](https://github.com/cyberbotics/wrestling)
on webots.cloud: two simulated NAO robots in a 2 m ring. A robot loses when its head stays low (fallen or
off the ring) for 10 seconds. If nobody is knocked out in 3 minutes, the robot that covered more of the
ring wins.

This repository is a course demo, built from the official template. It is **not** submitted to the
webots.cloud leaderboard: the template's GitHub workflows, which send every push to the competition
for evaluation, were removed.

**In this README:** [team](#team) · [the decision maker](#the-decision-maker-a-fine-tuned-language-model) ·
[the decision model experiment](#the-decision-model-experiment) · [what the robot does](#what-the-robot-does) ·
[engineering improvements](#engineering-improvements) · [results](#results) ·
[running it](#running-it-locally) · [files](#files)

## Team

We are a group of three with four projects in this class, and we divided the work by project:

| Member | Projects |
|---|---|
| Alparslan Tuğra Şahin | This wrestling robot, and MazePilot, a maze-solving drone |
| Abdülbaki Bayır and Seyyid Abdulbaki Bozkurt | Two embedded hardware projects: an LED that blinks when a number is said out loud, and an NDN mesh network |

The two embedded projects still have to be built by hand, so they have no repositories yet.
This repository holds one of the four projects, and its commits come from the member who did it.

## The decision maker: a fine-tuned language model

Every 0.04 s the robot writes down its situation as a short text, and a language model picks its next
move. The design is the same as our MazePilot drone's decision model:

```
A robot is wrestling in a ring. Opponent: ahead, standing, touching, in view. Mat ahead: edge near.
Ring edge ahead: yes. Room behind: yes. Centre of ring: to the side. Doing: attack, for a short time.
Next move:  ->  attack / retreat / center / search / patrol / wait
```

- **Model:** [TinyStories-8M](https://huggingface.co/roneneldan/TinyStories-8M) (GPT-Neo, 19.7M
  parameters), fine-tuned. One forward pass; the logits of the six action words at the last position give
  a probability for each move. It never generates text, so it always answers with a valid move.
- **Running it:** `brain.py` runs the forward pass in NumPy, so the robot needs neither PyTorch nor
  transformers (importing them took about 5 s, while the unsynchronised world kept running). A new
  situation takes about 15 ms; answers are cached per situation.
- **What stays in code:** the cameras, steering, the gait, getting up, and a safety check that overrides
  a choice that would walk onto the ring edge or back off the ring.

## The decision model experiment

**Question.** Can a small language model learn a fighting strategy from recorded games, and give the right move in
situations it was not shown in training?

**1. Describe every situation as text.** The robot's senses are reduced to ten facts: where the opponent is, whether
it stands or is down, contact, the mat ahead, room behind, and so on. Together they give 5,760 possible texts, each
with one of six moves as the answer (`policy.py`).

**2. Start from a simple strategy.** `rule_policy` in `policy.py` is a short hand-written rule. It gives the first
answer for each text: the starting point that the games then correct.

**3. Play games and try other moves.** In 100 games, about a third of the one-second turns used a random move in place of
the rule's (1,003 of 2,758 turns), so that different moves could be compared in the same kind of situation. The opponents
were david, eve, fatima, alice and the robot itself.

**4. Score each turn.** The score is the share of the next 8 seconds in which the opponent was losing (down or off the
ring), minus the share in which we were. It runs from -1 to +1. A move replaces the rule's when it was tried at least 12 times
and its average is better by more than 1.64 standard errors (`scripts/learn_from_games.py`). The games taught:

| Situation | Rule's move (score, turns) | Learned move (score, turns) |
|---|---|---|
| Opponent out of sight, last seen lying down | search (+0.24, 66) | attack (+0.58, 12) |
| Opponent out of sight, ring edge close | center (-0.27, 21) | retreat (+0.06, 88) |
| Opponent out of sight, open mat in front | retreat (+0.29, 131) | patrol (+0.41, 315) |

This changed the answer for 247 of the 5,760 texts. All scores are in `results/lessons.json`.

**5. Fine-tune the language model.** The corrected answers are the training data (`scripts/train_brain.py`). Training
continues from the version 0.2 checkpoint of TinyStories-8M for 14 epochs. Of the 5,760 texts, 4,608 (80 %) are used for
training and 1,152 (20 %) are set aside for the test.

**6. Test on the texts that were set aside** (`results/brain_eval.json`):

| Test | Result |
|---|---|
| Right move on the 1,152 set-aside texts, before this training | 67.2 % |
| Right move on the 1,152 set-aside texts, after it | **99.7 %** |
| Of these, the 45 whose answer the games had changed | **45 of 45** |
| The robot's NumPy version and PyTorch give the same move | all 5,760 texts |

**7. Play full games** with the model making the decisions: see [Results](#results).

**Answer.** Yes. The model gives the taught move for texts that were set aside, including moves that came from the games
and not from the hand-written rule. In a fight it picks every move from the text alone. A new observation is one more
sentence in the text, and new games are new training examples.

## What the robot does

The code is split into sensing, deciding and acting. [docs/architecture.md](docs/architecture.md) has the diagrams
(parts, classes, one decision step by step, robot states, how the model learns) and explains the design patterns.

1. **Charge.** Walks at the opponent, steering with the top camera. The opponent is found by the colour of
   its plastic parts (blue if we are the red robot, crimson if we are blue), in `vision.py`.
2. **Push.** Walks through the opponent to knock it over or off the ring.
3. **Stop at the edge.** The bottom camera measures how much mat is left in front of the feet. While
   pushing, the opponent hides the edge, so dead reckoning takes over: heading from the gyro, distance
   from the measured walking speed.
4. **Get up.** `getup.py` replaces the template's `FallDetection`, with its own tuned motions.
5. **Patrol.** If the opponent is out of sight for 6 s, it walks a square around the ring to raise its
   coverage score.

The world runs unsynchronised (the simulation does not wait for the controller), so camera images are
processed every 4th step and odometry uses the real elapsed time.

One change to the template: `controllers/utils/kinematics.py` used `np.Inf`, which NumPy 2 removed.

## Engineering improvements

Each part was measured and improved on its own:

| Part | What was done | Measured |
|---|---|---|
| Starting to walk | Arms straight ahead as the gait's counterweight, first steps small (`walk.py`) | 12 of 12 clean starts |
| Staying upright | Quicker, flatter steps, body higher, no foot-pressure reflex | 37 of 48 shoves of 2.3 N s survived, was 11 of 48 |
| Getting up | Motions tuned on recorded falls (`scripts/tune_getup.py`) | see the next table |
| Seeing the opponent | Minimum size for a sighting | tells the opponent (1.5 % of the picture or more) from background colours (up to 0.4 %) |
| Knowing the position | Measured walking speeds; heading followed during falls too | median position error 0.10 m, was 0.40 m |

Getting up, without an opponent, after 100 random shoves (`scripts/getup_bench.py`; a shove that did not
topple the robot is not counted):

| | Falls | Back up within 10 s | Recovered at all | Median time |
|---|---|---|---|---|
| Version 0.2 (`results/getup_bench_before.json`) | 89 | 36 (40 %) | 71 (80 %) | 7.7 s |
| Now (`results/getup_bench.json`) | 83 | 77 (93 %) | 79 (95 %) | 5.3 s |

## Results

Headless games as red, four against each of the five example robots (wave, alice, david, eve, fatima), before and
after on the same machine:

| | Version 0.2 | Now |
|---|---|---|
| Won | 10 of 20 (50 %) | **14 of 20 (70 %)** |
| Our falls | 60 | **44** |

These games measure the whole robot: walking, getting up, seeing and deciding together. Every game is recorded:

| File in `results/` | Content |
|---|---|
| `games_llm.json` | this version, the language model decides |
| `games_rules.json` | this version, the hand-written rule decides |
| `games_v0.2.json` | version 0.2 |
| `getup_bench.json`, `getup_bench_before.json` | every fall of the get-up measurement, now and in version 0.2 |
| `lessons.json` | training games: score of each move in each kind of situation |
| `brain_eval.json` | training settings and test scores of the language model |

## Running it locally

Needs Linux, Python 3.10 and `xvfb-run` (for headless games).

```bash
mkdir -p .webots && curl -L -o .webots/webots.tar.bz2 https://github.com/cyberbotics/webots/releases/download/R2023b/webots-R2023b-x86-64.tar.bz2
tar -xjf .webots/webots.tar.bz2 -C .webots && rm .webots/webots.tar.bz2
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python numpy opencv-python-headless scipy ahrs safetensors tokenizers
.venv/bin/python scripts/fetch_assets.py      # textures and PROTO files the world needs, fetched once
```

The trained model (80 MB) is attached to the GitHub release, not stored in git. This code uses the model of
release v0.3:

```bash
gh release download v0.3 -R tugra8005/webots-wrestling-bulldozer -p brain-wrestling.zip && unzip brain-wrestling.zip -d checkpoints/
```

Or train it again (needs PyTorch and transformers; downloads TinyStories-8M):

```bash
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python transformers
.venv/bin/python scripts/train_brain.py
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

To repeat the measurements and the learning:

```bash
.venv/bin/python scripts/getup_bench.py --trials 100                 # falls and recoveries, no opponent
.venv/bin/python scripts/tune_getup.py front --minutes 40            # needs: uv pip install cma
.venv/bin/python scripts/tournament.py david eve fatima alice self --rounds 14 --decider rules --explore 0.35 --seconds 75 --games runs/explore
.venv/bin/python scripts/learn_from_games.py runs/explore            # writes results/lessons.json
.venv/bin/python -m pytest tests                                     # no simulator needed: uv pip install pytest
```

`--blue self` plays the robot against itself. `WRESTLER_DEBUG=1` prints the robot's state changes.

## Files

- `controllers/participant/`
  - `participant.py` creates the parts and connects them, `wrestler.py` is the control loop, `settings.py` reads
    the options
  - sensing: `perception.py`, `vision.py` (opponent and edge detection), `odometry.py` (position in the ring)
  - deciding: `policy.py` (situation as text, the teachers), `brain.py` (the language model), `deciders.py`
    (model or rule, safety check, exploration)
  - acting: `actions.py` (what each word means), `walk.py` (gait settings and soft start), `getup.py` and
    `getup_motions.json` (fall recovery)
  - `observers.py` (debug output, game recording), `participant.json` (name shown by the competition)
- `docs/architecture.md`: diagrams and design
- `controllers/getup_bench/`: the robot side of the get-up bench and tuner
- `scripts/`: `match.py`, `tournament.py` (local games), `getup_bench.py`, `tune_getup.py`,
  `learn_from_games.py`, `train_brain.py`, `fetch_assets.py` (asset mirror)
- `results/`: the measurements quoted above, as written by the scripts
- `tests/`: tests with a stub robot instead of Webots
- `controllers/utils/`, `controllers/motions/`, `worlds/`, `protos/`: the competition template (Cyberbotics,
  Apache 2.0, see `LICENSE`)
