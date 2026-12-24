"""What the robot knows at a decision, as text, and the teachers that label it for training.

The decision maker is a language model (brain.py). It reads `render(features)` and picks one of
ACTIONS. Two teachers exist: `rule_policy`, the hand-written rule (also the fallback when no trained
model is present), and `learned_policy`, the rule corrected by what worked in recorded games. The
model is trained on the second. Code (participant.py) turns the action into motor commands: how to
steer towards the opponent, the centre or a patrol point is not the model's job.
"""

from dataclasses import dataclass
from itertools import product

ACTIONS = ['attack', 'retreat', 'center', 'search', 'patrol', 'wait']

OPPONENT = ['not seen', 'left', 'ahead', 'right']   # where it is in the camera image
STANCE = ['standing', 'down']                       # is the opponent on its feet (camera, remembered for a while)
MAT = ['edge at feet', 'edge near', 'edge far']      # bottom camera: how much mat is left ahead
LOST = ['in view', 'lost a moment ago', 'lost for long']
TIME = ['short', 'long']                              # time spent in the current action vs its limit

RETREAT_TIME = 1.6    # s of walking backwards after reaching the edge
CENTER_TIME = 6.0     # s at most spent turning towards the centre
LOST_TIME = 6.0       # s without seeing the opponent before patrolling

SIDE = 0.33                # part of the half image: further out counts as left or right
EDGE_STOP = 0.16           # mat fraction ahead below which we stop (~0.35 m from the edge)
EDGE_STOP_PUSHING = 0.07   # while pushing, keep going until ~0.27 m from the edge
PUSH_LOOKAHEAD = 0.3       # m: while pushing, the opponent hides the edge, so odometry checks this far ahead
ROOM_BEHIND = 0.3          # m
CENTRE_AHEAD = 0.5         # rad


@dataclass(frozen=True)
class Features:
    opponent: str          # OPPONENT
    stance: str            # STANCE
    touching: bool         # opponent in contact range (sonar, or large in the bottom camera)
    mat: str               # MAT
    edge_ahead: bool       # odometry: 0.3 m ahead is off the ring
    room_behind: bool      # odometry: 0.3 m behind is still on the ring
    centre_ahead: bool     # odometry: the ring centre is within 0.5 rad of the heading
    lost: str              # LOST
    doing: str             # ACTIONS: what the robot is doing now
    time: str              # TIME


def describe(percept, odometry, doing, doing_for):
    """The situation in words: what the robot senses, reduced to the categories the decision maker reads."""
    target = percept.target
    if target is None:
        opponent = 'not seen'
        lost = 'lost a moment ago' if percept.unseen_for < LOST_TIME else 'lost for long'
    else:
        opponent = 'left' if target.x < -SIDE else 'right' if target.x > SIDE else 'ahead'
        lost = 'in view'
    if percept.mat_ahead < EDGE_STOP_PUSHING:
        mat = 'edge at feet'
    elif percept.mat_ahead < EDGE_STOP:
        mat = 'edge near'
    else:
        mat = 'edge far'
    limit = RETREAT_TIME if doing == 'retreat' else CENTER_TIME
    return Features(
        opponent=opponent, stance='down' if percept.opponent_down else 'standing', touching=percept.touching, mat=mat,
        edge_ahead=odometry.off_ring(PUSH_LOOKAHEAD), room_behind=not odometry.off_ring(-ROOM_BEHIND),
        centre_ahead=abs(odometry.bearing_to(0.0, 0.0)) <= CENTRE_AHEAD, lost=lost,
        doing=doing, time='short' if doing_for < limit else 'long')


def render(f):
    return (
        'A robot is wrestling in a ring. '
        f'Opponent: {f.opponent}, {f.stance}, {"touching" if f.touching else "not touching"}, {f.lost}. '
        f'Mat ahead: {f.mat}. '
        f'Ring edge ahead: {"yes" if f.edge_ahead else "no"}. '
        f'Room behind: {"yes" if f.room_behind else "no"}. '
        f'Centre of ring: {"ahead" if f.centre_ahead else "to the side"}. '
        f'Doing: {f.doing}, for a {f.time} time. '
        'Next move:'
    )


def rule_policy(f):
    """The hand-written starting strategy, which recorded games then correct (learned_policy)."""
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


def cell(f):
    """The coarse kind of situation in which game results are compared (scripts/learn_from_games.py)."""
    view = {'left': 'side', 'right': 'side'}.get(f.opponent, f.opponent)
    danger = f.mat != 'edge far' or f.edge_ahead
    return '|'.join([f.stance, view, 'touching' if f.touching else 'apart', 'edge' if danger else 'mat'])


def learned_policy(f, lessons):
    """The rule, corrected where games showed another action to work better.

    `lessons` maps cell -> {rule's action: better action}; it is written by scripts/learn_from_games.py
    and is what the language model is trained on.
    """
    action = rule_policy(f)
    return lessons.get(cell(f), {}).get(action, action)


def all_features():
    """Every consistent combination of fields."""
    for opp, stance, touching, mat, edge_ahead, room_behind, centre_ahead, lost, doing, time in product(
            OPPONENT, STANCE, (False, True), MAT, (False, True), (False, True), (False, True), LOST, ACTIONS, TIME):
        if (opp == 'not seen') == (lost == 'in view'):
            continue  # "in view" exactly when the opponent is seen
        yield Features(opp, stance, touching, mat, edge_ahead, room_behind, centre_ahead, lost, doing, time)
