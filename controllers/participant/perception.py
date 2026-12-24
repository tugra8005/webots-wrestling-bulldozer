"""What the robot senses about the fight: cameras and sonars, reduced to one `Percept` per decision."""

from dataclasses import dataclass
from typing import Optional

import vision
from utils.camera import Camera

CLOSE_SONAR = 0.45    # m, opponent in contact range
CLOSE_AREA = 0.02     # the opponent fills this part of the lower camera: contact range
STANCE_TIME = 4.0     # s that the opponent's last seen stance is remembered


@dataclass(frozen=True)
class Percept:
    time: float
    high: Optional[vision.Sighting]    # the opponent in the upper camera
    low: Optional[vision.Sighting]     # the opponent in the lower camera
    mat_ahead: float                   # lower camera: how much mat is left in front of the feet
    touching: bool
    opponent_down: bool                # remembered for STANCE_TIME
    unseen_for: float                  # s since the opponent was last seen
    last_side: float                   # +1: last seen on the left, -1: on the right

    @property
    def target(self):
        return self.high or self.low


class Perception:
    def __init__(self, robot, time_step, enemy_colour):
        self.upper = Camera(robot, 'CameraTop')
        self.lower = Camera(robot, 'CameraBottom')
        self.sonars = [robot.getDevice('Sonar/Left'), robot.getDevice('Sonar/Right')]
        for sonar in self.sonars:
            sonar.enable(time_step)
        self.enemy_colour = enemy_colour
        self.last_seen = -100.0
        self.last_side = 1.0
        self.opponent_down, self.stance_seen = False, -100.0

    def look(self, t):
        lower_image = self.lower.get_image()
        high = vision.find_opponent(self.upper.get_image(), self.enemy_colour)
        low = vision.find_opponent(lower_image, self.enemy_colour)
        self.remember(t, high, low)
        near = min(sonar.getValue() for sonar in self.sonars) < CLOSE_SONAR
        return Percept(time=t, high=high, low=low, mat_ahead=vision.edge_rows(lower_image),
                       touching=near or (low is not None and low.area > CLOSE_AREA),
                       opponent_down=self.opponent_down, unseen_for=t - self.last_seen, last_side=self.last_side)

    def remember(self, t, high, low):
        target = high or low
        if target is not None:
            self.last_seen = t
            self.last_side = 1.0 if target.x < 0 else -1.0
        down = vision.looks_down(high, low)
        if down is not None:
            self.opponent_down, self.stance_seen = down, t
        elif t - self.stance_seen > STANCE_TIME:
            self.opponent_down = False
