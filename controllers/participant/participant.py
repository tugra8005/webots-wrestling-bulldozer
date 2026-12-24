"""Bulldozer: a wrestling controller for the Webots Humanoid Robot Wrestling Competition.

Decisions are made by a fine-tuned language model (brain.py, TinyStories-8M): 25 times a second the
robot's situation is written as a short text (policy.render) and the model picks one of attack /
retreat / center / search / patrol / wait. Code does the rest: the cameras, steering, the walking
gait, getting up after a fall, and a safety check that overrides a choice which would walk the robot
off the ring.

This file only puts the robot together. docs/architecture.md shows the parts and how they connect.
"""

import os
import sys

# one BLAS thread: the language model's small matrix products run 4x faster than with the default
# thread pool, and the simulation keeps the other cores (must be set before NumPy is imported)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from controller import Robot  # noqa: E402

sys.path.append('..')
import policy  # noqa: E402
from actions import all_actions  # noqa: E402
from deciders import make_decider  # noqa: E402
from getup import GetUp  # noqa: E402
from observers import make_observers  # noqa: E402
from odometry import Odometry  # noqa: E402
from perception import Perception  # noqa: E402
from settings import Settings  # noqa: E402
from walk import Walker  # noqa: E402
from wrestler import Wrestler  # noqa: E402


class Body(Robot):
    """The NAO. Reports every turn of the body to the odometry, whoever asked for the simulation step."""

    def __init__(self, odometry):
        super().__init__()
        self.time_step = int(self.getBasicTimeStep())
        self.odometry = odometry
        self.gyro = self.getDevice('gyro')
        self.gyro.enable(self.time_step)

    def step(self, time_step):
        before = self.getTime()
        result = super().step(time_step)
        # the simulation does not wait for this controller, so use the real elapsed time
        self.odometry.turn(self.gyro.getValues(), self.getTime() - before)
        return result


def build(settings):
    """Create the parts and connect them (the only place that knows all the concrete classes)."""
    odometry = Odometry()
    body = Body(odometry)
    name = body.getName()
    # the world gives the opponent a blue customColor; our robot is the red one, and the other way round
    perception = Perception(body, body.time_step, enemy_colour='blue' if name == 'participant' else 'red')
    decider = make_decider(settings, name)
    observers = make_observers(settings, name)
    observers.message(body.getTime(), f'decider: {decider.name}')
    return Wrestler(body, perception, odometry, getup=GetUp(body, body.time_step), walker=Walker(body, body.time_step),
                    actions=all_actions(), decider=decider, observers=observers, describe=policy.describe)


if __name__ == '__main__':
    build(Settings.from_environment()).run()
