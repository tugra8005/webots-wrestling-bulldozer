"""The template's walking gait, made harder to knock over.

  - Gait settings (GAIT) chosen by shoving the walking robot on the bench: 37 of 48 shoves of
    2.3 N s survived, against 11 of 48 with the template's settings, at the same speed.
  - Soft start: the template takes the leg phase from the clock and always uses full strides, so the
    first command from a standstill throws the legs into the middle of a full step. `Walker` starts
    at the beginning of a step and lets the stride grow over RAMP seconds.
  - The gait's balance estimate is only updated while walking, so after a fall it still holds the
    tilt of that fall. `restart` resets it to upright.

The arms must point straight ahead (getup.ARMS): the gait relies on them as a counterweight. With the
arms hanging down the robot topples backwards or forwards when it starts to walk.
"""

import math

import numpy as np

from utils.gait_manager import GaitManager

RAMP = 1.0            # s from the first step to full stride
GAIT = {
    'step_period': 0.33,           # s, template 0.4: quicker steps catch a stumble earlier
    'robot_height_offset': 0.32,   # m, template 0.31
    'step_height': 0.025,          # m, template 0.04
    'force_reflex_factor': 0.0,    # template 1.9e-4: pushing back on foot pressure amplified shoves
}
FORWARD_SPEED = 0.23           # m/s, measured in games at full stride
BACKWARD_SPEED = 0.26          # m/s, measured in games
TURN_IN_PLACE = 0.6            # rad: a larger bearing is turned on the spot
FACING = 0.35                  # rad: close enough when only facing the opponent
START_STRIDE = 0.15   # fraction of the full stride used for the first step
IN_PLACE_STEP = 0.02  # m, the template's step length when turning on the spot


class Walker:
    def __init__(self, robot, time_step, ramp=RAMP, start_stride=START_STRIDE, settings=GAIT):
        self.robot = robot
        self.gait = GaitManager(robot, time_step)
        self.ramp = ramp
        self.start_stride = start_stride
        for name, value in settings.items():
            setattr(self.gait.gait_generator, name, value)
        self.started = None

    def restart(self):
        """Call when the robot has stood still or got up: the next command starts from small steps again."""
        self.started = None
        self.gait.gait_generator.pose_estimator.Q = np.array([1.0, 0.0, 0.0, 0.0])  # upright

    def stride(self):
        """Fraction of the full stride in use now, 0..1."""
        if self.started is None:
            return 0.0
        if self.ramp <= 0:
            return 1.0
        return min(1.0, self.start_stride + (1 - self.start_stride) * (self.robot.getTime() - self.started) / self.ramp)

    def command(self, desired_radius=None, heading_angle=0.0, amount=1.0):
        """Send the leg positions for this time step (same arguments as GaitManager; amount scales the stride)."""
        if self.started is None:
            self.started = self.robot.getTime()
        generator = self.gait.gait_generator
        amount *= self.stride()
        generator.set_step_amplitude(amount)
        generator.in_place_step_length = IN_PLACE_STEP * amount
        phase = 2 * math.pi * (self.robot.getTime() - self.started) / generator.step_period
        generator.theta = -phase % (2 * math.pi) - math.pi
        self.gait.command_to_motors(desired_radius=desired_radius, heading_angle=heading_angle)

    def follow(self, walk):
        """Carry out an actions.Walk for this time step. Returns the walking speed in m/s, for odometry."""
        if walk.stay and abs(walk.bearing) <= FACING:
            self.command(amount=0.0)  # step on the spot: steadier than standing still
            return 0.0
        if walk.backwards:
            self.command(heading_angle=math.pi)
            return -BACKWARD_SPEED * self.stride()
        if walk.stay or abs(walk.bearing) > TURN_IN_PLACE:
            # GaitManager: radius > 0 turns right
            self.command(desired_radius=-0.05 if walk.bearing > 0 else 0.05)
            return 0.0
        self.command(desired_radius=None if abs(walk.bearing) < 0.03 else -0.25 / walk.bearing)
        return FORWARD_SPEED * self.stride()
