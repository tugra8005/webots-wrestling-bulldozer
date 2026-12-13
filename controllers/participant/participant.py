"""Bulldozer: a wrestling controller for the Webots Humanoid Robot Wrestling Competition.

Plan for a game:
  1. Walk straight at the opponent, steering with the top camera (it is tracked by the
     colour of its plastic parts: blue if we are red, red if we are blue).
  2. Walk through it to push it over or off the ring.
  3. Never follow it off: the bottom camera measures how much mat is left in front of the
     feet, and when the edge is close the robot backs off and turns back to the centre.
  4. If it falls, it gets up (FallDetection from the template utils).
  5. When the opponent cannot be seen for a while, patrol the ring to raise our coverage,
     which decides the game if nobody is knocked out within 3 minutes.

Position is estimated by dead reckoning: yaw from the gyro, distance from the measured
walking speed. It drifts, so it is only used to find the way back to the centre.
"""

import math
import os
import sys

from controller import Robot

sys.path.append('..')
from utils.camera import Camera  # noqa: E402
from utils.gait_manager import GaitManager  # noqa: E402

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
RETREAT_TIME = 1.6             # s of walking backwards after reaching the edge
CLOSE_SONAR = 0.45             # m, opponent in contact range
LOST_BEFORE_PATROL = 6.0       # s without seeing the opponent before patrolling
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
        self.state = 'charge'
        self.state_since = 0.0
        self.last_seen = -100.0
        self.last_side = 1.0      # +1: opponent last seen on the left, -1: on the right
        self.patrol_index = 0
        self.speed = 0.0          # current commanded speed, for dead reckoning
        self.command = (0.0, False)  # (bearing, backwards), re-sent to the gait at every step
        self.last_time = 0.0
        self.last_print = -1.0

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
                self.set_state('charge')
                continue
            if steps % VISION_EVERY == 0:
                self.decide(t)
            steps += 1
            self.apply_walk()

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

        if DEBUG and t - self.last_print >= 0.5:
            self.last_print = t
            print(f'[bulldozer] t={t:5.1f} state={self.state:8s} mat={mat_ahead:.2f} sonar={sonar:.2f} '
                  f'top={None if seen is None else round(seen.x, 2)} '
                  f'low={None if seen_low is None else round(seen_low.x, 2)} push={pushing} '
                  f'pose=({self.x:+.2f},{self.y:+.2f},{math.degrees(self.yaw):+.0f})', flush=True)

        # 1. the edge of the ring wins over everything else
        if self.state == 'retreat':
            if self.in_state_for() < RETREAT_TIME and not self.near_border(-0.3):
                self.walk(backwards=True)
                return
            self.set_state('recentre')
        edge = mat_ahead < (EDGE_STOP_PUSHING if pushing else EDGE_STOP)
        if edge or (pushing and self.near_border(PUSH_LOOKAHEAD)):
            if self.near_border(-0.3):
                # no room to back off (odometry): turn towards the centre instead
                self.set_state('recentre')
                self.walk(self.bearing_to(0.0, 0.0))
                return
            self.set_state('retreat')
            self.walk(backwards=True)
            return

        # 2. after backing off, face the centre of the ring before hunting again,
        #    unless the opponent is still in front of us: then push again
        if self.state == 'recentre' and target is None:
            bearing = self.bearing_to(0.0, 0.0)
            if abs(bearing) > 0.5 and self.in_state_for() < 6.0:
                self.walk(bearing)
                return
            self.set_state('charge')

        # 3. hunt the opponent
        if target is not None:
            self.set_state('charge')
            self.walk(-target.x * HALF_FOV)
            return

        # 4. opponent not visible: look around, then patrol for coverage
        if t - self.last_seen < LOST_BEFORE_PATROL:
            self.set_state('search')
            self.walk(self.last_side * 1.0)  # turn in place towards where it was last seen
            return
        self.set_state('patrol')
        px, py = PATROL_POINTS[self.patrol_index]
        if math.hypot(px - self.x, py - self.y) < 0.2:
            self.patrol_index = (self.patrol_index + 1) % len(PATROL_POINTS)
            px, py = PATROL_POINTS[self.patrol_index]
        self.walk(self.bearing_to(px, py))


wrestler = Wrestler()
wrestler.run()
