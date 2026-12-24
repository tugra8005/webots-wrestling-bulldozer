"""The robot's moves (command pattern): each action turns what the robot knows into one `Walk` order.

A new move is a new class in ACTIONS plus its word in policy.ACTIONS; nothing else has to change.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

HALF_FOV = 1.064 / 2           # NAO camera horizontal field of view / 2 (rad)
PATROL_POINTS = [(0.55, 0.55), (-0.55, 0.55), (-0.55, -0.55), (0.55, -0.55)]
PATROL_REACHED = 0.2           # m


@dataclass(frozen=True)
class Walk:
    """How to walk until the next decision."""
    bearing: float = 0.0       # rad, turn towards it (+ is left)
    backwards: bool = False
    stay: bool = False         # turn on the spot, do not come closer


class Action(ABC):
    @abstractmethod
    def order(self, percept, odometry):
        """The Walk that carries out this action now."""


def towards(target):
    return 0.0 if target is None else -target.x * HALF_FOV


class Attack(Action):
    """Walk at the opponent and through it."""

    def order(self, percept, odometry):
        return Walk(towards(percept.target))


class Wait(Action):
    """Turn towards the opponent, but keep the distance."""

    def order(self, percept, odometry):
        return Walk(towards(percept.target), stay=True)


class Retreat(Action):
    def order(self, percept, odometry):
        return Walk(backwards=True)


class Center(Action):
    def order(self, percept, odometry):
        return Walk(odometry.bearing_to(0.0, 0.0))


class Search(Action):
    """Turn in place towards where the opponent was last seen."""

    def order(self, percept, odometry):
        return Walk(percept.last_side)


class Patrol(Action):
    """Walk a square around the ring, for coverage."""

    def __init__(self):
        self.next = 0

    def order(self, percept, odometry):
        if odometry.distance_to(*PATROL_POINTS[self.next]) < PATROL_REACHED:
            self.next = (self.next + 1) % len(PATROL_POINTS)
        return Walk(odometry.bearing_to(*PATROL_POINTS[self.next]))


def all_actions():
    """{word the decision maker uses: action}, new objects for one robot."""
    return {'attack': Attack(), 'retreat': Retreat(), 'center': Center(), 'search': Search(), 'patrol': Patrol(),
            'wait': Wait()}
