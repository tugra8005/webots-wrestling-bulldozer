"""What the robot knows at a decision, as text, and the hand-written rule that labels it.

The decision maker is a language model (brain.py). It reads `render(features)` and picks one
of ACTIONS. `rule_policy` is the hand-written rule the model was trained to reproduce, and the
fallback when no trained model is present. Code (participant.py) turns the action into motor
commands: how to steer towards the opponent, the centre or a patrol point is not the model's job.

Every field is already reduced to the categories the rule needs, so a prompt determines its
label exactly and the set of possible prompts is small enough to enumerate (`all_features`).
"""

from dataclasses import dataclass
from itertools import product

ACTIONS = ['attack', 'retreat', 'center', 'search', 'patrol']

OPPONENT = ['not seen', 'left', 'ahead', 'right']   # where it is in the camera image
MAT = ['edge at feet', 'edge near', 'edge far']      # bottom camera: how much mat is left ahead
LOST = ['in view', 'lost a moment ago', 'lost for long']
TIME = ['short', 'long']                              # time spent in the current action vs its limit

RETREAT_TIME = 1.6    # s of walking backwards after reaching the edge
CENTER_TIME = 6.0     # s at most spent turning towards the centre
LOST_TIME = 6.0       # s without seeing the opponent before patrolling


@dataclass(frozen=True)
class Features:
    opponent: str          # OPPONENT
    touching: bool         # opponent in contact range (sonar, or large in the bottom camera)
    mat: str               # MAT
    edge_ahead: bool       # odometry: 0.3 m ahead is off the ring
    room_behind: bool      # odometry: 0.3 m behind is still on the ring
    centre_ahead: bool     # odometry: the ring centre is within 0.5 rad of the heading
    lost: str              # LOST
    doing: str             # ACTIONS: what the robot is doing now
    time: str              # TIME


def render(f):
    return (
        'A robot is wrestling in a ring. '
        f'Opponent: {f.opponent}, {"touching" if f.touching else "not touching"}, {f.lost}. '
        f'Mat ahead: {f.mat}. '
        f'Ring edge ahead: {"yes" if f.edge_ahead else "no"}. '
        f'Room behind: {"yes" if f.room_behind else "no"}. '
        f'Centre of ring: {"ahead" if f.centre_ahead else "to the side"}. '
        f'Doing: {f.doing}, for a {f.time} time. '
        'Next move:'
    )


def rule_policy(f):
    """The hand-written decision rule (the robot's behaviour before the language model)."""
    doing, time = f.doing, f.time
    # a finished retreat, or one with no room left behind, becomes a new turn to the centre
    if doing == 'retreat':
        if time == 'short' and f.room_behind:
            return 'retreat'
        doing, time = 'center', 'short'
    # the edge of the ring wins over everything else; while pushing, the opponent hides the edge
    # from the camera, so odometry decides
    pushing = f.touching
    at_edge = f.mat == 'edge at feet' or (f.mat == 'edge near' and not pushing)
    if at_edge or (pushing and f.edge_ahead):
        return 'retreat' if f.room_behind else 'center'
    seen = f.opponent != 'not seen'
    # after backing off, face the centre before hunting again
    if doing == 'center' and not seen and not f.centre_ahead and time == 'short':
        return 'center'
    if seen:
        return 'attack'
    if f.lost == 'lost a moment ago':
        return 'search'
    return 'patrol'


def all_features():
    """Every consistent combination of fields."""
    for opp, touching, mat, edge_ahead, room_behind, centre_ahead, lost, doing, time in product(
            OPPONENT, (False, True), MAT, (False, True), (False, True), (False, True), LOST, ACTIONS, TIME):
        if (opp == 'not seen') == (lost == 'in view'):
            continue  # "in view" exactly when the opponent is seen
        yield Features(opp, touching, mat, edge_ahead, room_behind, centre_ahead, lost, doing, time)
