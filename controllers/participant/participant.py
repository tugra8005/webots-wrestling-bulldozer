"""Bulldozer: a wrestling controller for the Webots Humanoid Robot Wrestling Competition.

Decisions are made by a fine-tuned language model (brain.py, TinyStories-8M): four times a
second the robot's situation is written as a short text (policy.render) and the model picks
one of attack / retreat / center / search / patrol. Code does the rest: the cameras, steering,
the walking gait, getting up after a fall, and a safety check that overrides a model choice
which would walk the robot off the ring. Without a trained model (or with
WRESTLER_DECIDER=rules) the hand-written rule the model was trained on decides instead.

Plan for a game:
  1. Walk straight at the opponent, steering with the top camera (it is tracked by the
     colour of its plastic parts: blue if we are red, red if we are blue).
  2. Walk through it to push it over or off the ring.
  3. Never follow it off: the bottom camera measures how much mat is left in front of the
     feet, and when the edge is close the robot backs off and turns back to the centre.
  4. If it falls, it gets up (getup.py).
  5. When the opponent cannot be seen for a while, patrol the ring to raise our coverage,
     which decides the game if nobody is knocked out within 3 minutes.

Position is estimated by dead reckoning: yaw from the gyro, distance from the measured
walking speed. It drifts, so it is only used to find the way back to the centre.
"""

import math
import os
import sys

# one BLAS thread: the language model's small matrix products run 4x faster than with the default
# thread pool, and the simulation keeps the other cores (must be set before NumPy is imported)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from controller import Robot  # noqa: E402

sys.path.append('..')
from utils.camera import Camera  # noqa: E402
from utils.gait_manager import GaitManager  # noqa: E402

import brain  # noqa: E402
import policy  # noqa: E402
import vision  # noqa: E402
from getup import GetUp  # noqa: E402

DEBUG = bool(os.environ.get('WRESTLER_DEBUG'))

HALF_FOV = 1.064 / 2           # NAO camera horizontal field of view / 2 (rad)
FORWARD_SPEED = 0.22           # m/s, measured in simulation at full stride
BACKWARD_SPEED = 0.15          # m/s, estimate
START_DELAY = 0.3              # s before the first step
VISION_EVERY = 4               # process camera images every N control steps (the world runs unsynchronised)

EDGE_STOP = 0.16               # mat fraction ahead below which we stop (~0.35 m from the edge)
EDGE_STOP_PUSHING = 0.07       # while pushing, keep going until ~0.27 m from the edge
PUSH_LOOKAHEAD = 0.3           # m: while pushing, the opponent hides the edge, so odometry checks this far ahead
RING_HALF = 0.95               # m, half the side of the ring (mat 0.96, stripe to 1.0)
CLOSE_SONAR = 0.45             # m, opponent in contact range
DECIDER = os.environ.get('WRESTLER_DECIDER', 'llm')  # 'llm' or 'rules'
ARMS_FORWARD = os.environ.get('WRESTLER_ARMS', 'down') == 'forward'  # arms down was the tested setting
# shoulder pitch 0 is arms straight ahead, +1.57 is arms down; roll keeps them clear of the body
ARM_POSE = {'LShoulderPitch': 0.35, 'RShoulderPitch': 0.35, 'LShoulderRoll': 0.15, 'RShoulderRoll': -0.15,
            'LElbowRoll': -0.1, 'RElbowRoll': 0.1}
PATROL_POINTS = [(0.55, 0.55), (-0.55, 0.55), (-0.55, -0.55), (0.55, -0.55)]


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Wrestler(Robot):
    def __init__(self):
        Robot.__init__(self)
        self.time_step = int(self.getBasicTimeStep())
        self.top = Camera(self, 'CameraTop')
        self.bottom = Camera(self, 'CameraBottom')
        self.getup = GetUp(self, self.time_step)
        self.gait = GaitManager(self, self.time_step)
        self.gyro = self.getDevice('gyro')
        self.gyro.enable(self.time_step)
        self.sonars = [self.getDevice('Sonar/Left'), self.getDevice('Sonar/Right')]
        for sonar in self.sonars:
            sonar.enable(self.time_step)

        # the world gives the opponent a blue customColor; our robot is the red one, and the other way round
        self.enemy_colour = 'blue' if self.getName() == 'participant' else 'red'

        # dead-reckoned pose in a frame where we start at (-0.88, 0) facing +x (towards the opponent)
        self.x, self.y, self.yaw = -0.88, 0.0, 0.0
        self.state = 'attack'
        self.state_since = 0.0
        self.last_seen = -100.0
        self.last_side = 1.0      # +1: opponent last seen on the left, -1: on the right
        self.patrol_index = 0
        self.speed = 0.0          # current commanded speed, for dead reckoning
        self.command = (0.0, False)  # (bearing, backwards), re-sent to the gait at every step
        self.last_time = 0.0
        self.last_print = -1.0
        self.brain = brain.Brain() if DECIDER == 'llm' and brain.available() else None
        self.decisions = self.overrides = 0
        self.log(f'decider: {"language model" if self.brain else "rules"}')

    # ---------------------------------------------------------------- helpers
    def set_state(self, state):
        if state != self.state:
            if DEBUG:
                print(f'[bulldozer] t={self.getTime():.1f} {self.state} -> {state} '
                      f'pose=({self.x:+.2f},{self.y:+.2f},{math.degrees(self.yaw):+.0f})', flush=True)
            self.state = state
            self.state_since = self.getTime()

    def log(self, text):
        if DEBUG:
            print(f'[bulldozer] t={self.getTime():.1f} {text}', flush=True)

    def set_arms(self):
        if ARMS_FORWARD:
            for name, angle in ARM_POSE.items():
                self.getDevice(name).setPosition(angle)

    def in_state_for(self):
        return self.getTime() - self.state_since

    def walk(self, bearing=0.0, backwards=False):
        """Choose the walk: forwards while turning towards `bearing` (rad, + is left), or straight backwards."""
        self.command = (bearing, backwards)

    def apply_walk(self):
        bearing, backwards = self.command
        if backwards:
            self.gait.command_to_motors(heading_angle=math.pi)
            self.speed = -BACKWARD_SPEED
            return
        if abs(bearing) > 0.6:
            # turn in place; GaitManager: radius > 0 turns right
            self.gait.command_to_motors(desired_radius=-0.05 if bearing > 0 else 0.05)
            self.speed = 0.0
        else:
            radius = None if abs(bearing) < 0.03 else -0.25 / bearing
            self.gait.command_to_motors(desired_radius=radius)
            self.speed = FORWARD_SPEED

    def bearing_to(self, x, y):
        return wrap(math.atan2(y - self.y, x - self.x) - self.yaw)

    def update_odometry(self, t):
        # the simulation does not wait for this controller, so use the real elapsed time
        dt = t - self.last_time
        self.last_time = t
        self.yaw = wrap(self.yaw + self.gyro.getValues()[2] * dt)
        self.x += self.speed * math.cos(self.yaw) * dt
        self.y += self.speed * math.sin(self.yaw) * dt
        # the ring is 2 m x 2 m: clamp the estimate so drift cannot run away
        self.x = max(-0.95, min(0.95, self.x))
        self.y = max(-0.95, min(0.95, self.y))

    def near_border(self, lookahead):
        """True if the point `lookahead` metres in front of us (odometry) is off the ring."""
        ax = self.x + lookahead * math.cos(self.yaw)
        ay = self.y + lookahead * math.sin(self.yaw)
        return abs(ax) > RING_HALF or abs(ay) > RING_HALF

    def sonar_distance(self):
        return min(sonar.getValue() for sonar in self.sonars)

    # ---------------------------------------------------------------- main loop
    def run(self):
        steps = 0
        self.set_arms()
        while self.step(self.time_step) != -1:
            t = self.getTime()
            self.gait.update_theta()
            self.update_odometry(t)
            if t < START_DELAY:
                continue
            if self.getup.fallen():
                self.speed = 0.0
                self.set_state('get up')
                self.getup.run(self.log)  # blocks until the robot is back on its feet
                self.last_time = self.getTime()  # odometry: the get-up motion is not walking
                self.set_arms()
                self.set_state('attack')
                continue
            if steps % VISION_EVERY == 0:
                self.decide(t)
            steps += 1
            self.apply_walk()

    def features(self, t, target, pushing, mat_ahead):
        """The situation in the categories the decision maker reads (see policy.py)."""
        if target is None:
            opponent = 'not seen'
            lost = 'lost a moment ago' if t - self.last_seen < policy.LOST_TIME else 'lost for long'
        else:
            opponent = 'left' if target.x < -0.33 else 'right' if target.x > 0.33 else 'ahead'
            lost = 'in view'
        if mat_ahead < EDGE_STOP_PUSHING:
            mat = 'edge at feet'
        elif mat_ahead < EDGE_STOP:
            mat = 'edge near'
        else:
            mat = 'edge far'
        limit = policy.RETREAT_TIME if self.state == 'retreat' else policy.CENTER_TIME
        doing = self.state if self.state in policy.ACTIONS else 'attack'
        return policy.Features(
            opponent=opponent, touching=pushing, mat=mat,
            edge_ahead=self.near_border(PUSH_LOOKAHEAD), room_behind=not self.near_border(-0.3),
            centre_ahead=abs(self.bearing_to(0.0, 0.0)) <= 0.5, lost=lost,
            doing=doing, time='short' if self.in_state_for() < limit else 'long')

    def safe(self, action, f):
        """Code has the last word on the ring edge: never walk forwards onto it, never back off the ring."""
        at_edge = f.mat == 'edge at feet' or (f.mat == 'edge near' and not f.touching)
        if action in ('attack', 'search', 'patrol') and at_edge:
            return 'retreat' if f.room_behind else 'center'
        if action == 'retreat' and not f.room_behind:
            return 'center'
        return action

    def decide(self, t):
        top_img = self.top.get_image()
        bottom_img = self.bottom.get_image()
        seen = vision.find_opponent(top_img, self.enemy_colour)
        seen_low = vision.find_opponent(bottom_img, self.enemy_colour)
        mat_ahead = vision.edge_rows(bottom_img)
        sonar = self.sonar_distance()

        target = seen or seen_low
        if target is not None:
            self.last_seen = t
            self.last_side = 1.0 if target.x < 0 else -1.0
        pushing = (seen_low is not None and seen_low.area > 0.02) or sonar < CLOSE_SONAR

        f = self.features(t, target, pushing, mat_ahead)
        if self.brain:
            choice, probs = self.brain.decide(f)
        else:
            choice, probs = policy.rule_policy(f), None
        action = self.safe(choice, f)
        self.decisions += 1
        if action != choice:
            self.overrides += 1
            self.log(f'safety override: {choice} -> {action}')

        if DEBUG and t - self.last_print >= 0.5:
            self.last_print = t
            p = '' if probs is None else ' p(' + ' '.join(f'{a[:3]}={v:.2f}' for a, v in probs.items()) + ')'
            print(f'[bulldozer] t={t:5.1f} {action:7s}{p} | {policy.render(f)[34:-11]} | '
                  f'pose=({self.x:+.2f},{self.y:+.2f},{math.degrees(self.yaw):+.0f}) '
                  f'model calls={self.brain.calls if self.brain else 0} overrides={self.overrides}', flush=True)

        self.set_state(action)
        if action == 'attack':
            self.walk(-target.x * HALF_FOV if target is not None else 0.0)
        elif action == 'retreat':
            self.walk(backwards=True)
        elif action == 'center':
            self.walk(self.bearing_to(0.0, 0.0))
        elif action == 'search':
            self.walk(self.last_side * 1.0)  # turn in place towards where it was last seen
        else:  # patrol: walk a square around the ring for coverage
            px, py = PATROL_POINTS[self.patrol_index]
            if math.hypot(px - self.x, py - self.y) < 0.2:
                self.patrol_index = (self.patrol_index + 1) % len(PATROL_POINTS)
                px, py = PATROL_POINTS[self.patrol_index]
            self.walk(self.bearing_to(px, py))


wrestler = Wrestler()
wrestler.run()
