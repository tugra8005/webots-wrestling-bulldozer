"""Tests of the robot code without a simulator: .venv/bin/python -m pytest tests"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'tests' / 'stubs'), str(ROOT / 'tests'), str(ROOT / 'controllers' / 'participant'), str(ROOT / 'controllers'),
                str(ROOT / 'scripts')]

import brain  # noqa: E402
import deciders  # noqa: E402
import getup  # noqa: E402
import learn_from_games  # noqa: E402
import match  # noqa: E402
import participant  # noqa: E402
import policy  # noqa: E402
import scenario  # noqa: E402
import tournament  # noqa: E402
import vision  # noqa: E402
from actions import Walk, all_actions  # noqa: E402
from observers import FightObserver  # noqa: E402
from odometry import Odometry  # noqa: E402
from settings import Settings  # noqa: E402

BLUE, MAT = (255, 85, 0, 255), (120, 150, 170, 255)   # BGRA


def picture(*boxes):
    image = np.full((120, 160, 4), MAT, np.uint8)
    for x, y, w, h in boxes:
        image[y:y + h, x:x + w] = BLUE
    return image


# ---------------------------------------------------------------- policy
def test_every_situation_has_its_own_prompt():
    situations = list(policy.all_features())
    assert len({policy.render(f) for f in situations}) == len(situations)


def test_rule_backs_off_at_the_edge_and_never_waits():
    for f in policy.all_features():
        action = policy.rule_policy(f)
        assert action in policy.ACTIONS and action != 'wait'
        if f.mat == 'edge at feet':
            assert action in ('retreat', 'center')


def test_lessons_change_only_their_own_situations():
    f = next(f for f in policy.all_features() if policy.rule_policy(f) == 'attack')
    lessons = {policy.cell(f): {'attack': 'wait'}}
    for g in policy.all_features():
        expected = 'wait' if policy.cell(g) == policy.cell(f) and policy.rule_policy(g) == 'attack' else policy.rule_policy(g)
        assert policy.learned_policy(g, lessons) == expected


# ---------------------------------------------------------------- vision
def test_opponent_position_and_stance():
    standing = vision.find_opponent(picture((100, 40, 20, 50)), 'blue')
    assert standing.x > 0.3
    assert vision.looks_down(standing, None) is False
    lying = vision.find_opponent(picture((60, 100, 40, 12)), 'blue')
    assert vision.looks_down(lying, None) is True
    assert vision.looks_down(None, lying) is True      # only the lower camera sees it
    assert vision.looks_down(None, None) is None
    assert vision.find_opponent(picture(), 'blue') is None
    speck = picture((80, 45, 7, 7))   # the background has specks of the opponent's colour
    assert vision.find_opponent(speck, 'blue') is None


# ---------------------------------------------------------------- the whole controller on a stub robot
class Diary(FightObserver):
    def __init__(self):
        self.activities, self.decisions = [], []

    def activity_changed(self, t, old, new, odometry):
        self.activities.append(new)

    def decided(self, percept, situation, decision, odometry):
        self.decisions.append(decision)


def run_robot(script=None, seconds=4.0, settings=Settings(decider='rules'), **images):
    """Play on the stub robot; returns the wrestler and what an observer saw."""
    wrestler, diary = participant.build(settings), Diary()
    wrestler.observers.members.append(diary)
    wrestler.body.end = seconds
    wrestler.body.images.update(images)
    wrestler.body.script = script
    wrestler.run()
    return wrestler, diary


@pytest.mark.parametrize('top', [picture(), picture((70, 40, 20, 50)), picture((60, 95, 50, 15))])
def test_controller_runs(top):
    wrestler, diary = run_robot(CameraTop=top, CameraBottom=picture())
    assert len(diary.decisions) > 50 and wrestler.body.commands > 1000


def test_same_behaviour_as_before_the_refactoring():
    before = json.loads((ROOT / 'tests' / 'scripted_fight.json').read_text())
    fight = scenario.ScriptedFight()
    _, diary = run_robot(fight, seconds=scenario.SECONDS)
    assert [d.action for d in diary.decisions] == before['actions']
    for now, then in zip(fight.trace[::50], before['joints'], strict=True):
        assert now == pytest.approx(then, abs=1e-4)


def test_training_games_are_recorded(tmp_path):
    settings = Settings(decider='rules', explore=0.5, log=str(tmp_path / 'game'))
    run_robot(seconds=8.0, settings=settings, CameraTop=picture((70, 40, 20, 50)), CameraBottom=picture((60, 20, 50, 60)))
    (tmp_path / 'game-truth.txt').write_text('\n'.join(f'{i / 10} 0 0 0.55 0.5 0 0.1' for i in range(80)))
    found = list(learn_from_games.turns(tmp_path))
    assert len(found) >= 7 and any(explored for _, _, explored, _ in found)
    assert all(score == 1.0 for *_, score in found)


def test_controller_gets_up_and_walks_again():
    def fall(robot):
        lying = 1.0 < robot.time < 6.0
        robot.values['accelerometer'] = [9.81, 0.0, 0.0] if lying else [0.0, 0.0, -9.81]
    wrestler, diary = run_robot(fall, seconds=12.0, CameraTop=picture((70, 40, 20, 50)), CameraBottom=picture())
    assert 'get up' in diary.activities and wrestler.activity == 'attack'


def test_heading_follows_the_gyro():
    def turn(robot):
        robot.values['gyro'] = [0.0, 0.0, 1.0]
    wrestler, _ = run_robot(turn, seconds=1.5, CameraTop=picture(), CameraBottom=picture())
    assert abs(wrestler.odometry.yaw - 1.5) < 0.05


# ---------------------------------------------------------------- parts on their own
def test_odometry():
    odometry = Odometry()
    odometry.advance(0.2, 1.0)
    assert odometry.x == pytest.approx(-0.68) and odometry.y == 0.0
    assert odometry.off_ring(-0.3) and not odometry.off_ring(0.3)
    assert odometry.bearing_to(-0.68, 0.5) == pytest.approx(math.pi / 2)


def test_every_word_has_an_action():
    assert set(all_actions()) == set(policy.ACTIONS)


def test_patrol_moves_on_to_the_next_corner():
    odometry, patrol = Odometry(), all_actions()['patrol']
    first = patrol.order(None, odometry)
    odometry.x, odometry.y = 0.55, 0.55
    assert isinstance(first, Walk) and patrol.order(None, odometry) != first and patrol.next == 1


class Always(deciders.Decider):
    def __init__(self, action):
        self.action = action

    def decide(self, situation, t):
        return deciders.Decision(self.action, self.action)


def test_safety_check_guards_any_decider():
    for f in policy.all_features():
        for word in policy.ACTIONS:
            decision = deciders.SafeDecider(Always(word)).decide(f, 0.0)
            assert decision.choice == word
            if f.mat == 'edge at feet':
                assert decision.action not in ('attack', 'search', 'patrol')
            if not f.room_behind:
                assert decision.action != 'retreat'


def test_exploring_keeps_a_random_action_for_one_turn():
    f = next(policy.all_features())
    decider = deciders.ExploringDecider(Always('attack'), 1.0, deciders.random.Random(1))
    first, same, later = (decider.decide(f, t) for t in (0.0, 0.9, 1.1))
    assert first.explored and first == same and later.turn == 2


# ---------------------------------------------------------------- get-up motions
def test_motions_are_complete():
    motions = getup.load_motions()
    assert set(motions) == {'front', 'back'}
    for frames in motions.values():
        for frame in frames:
            assert frame['move'] >= 0 and frame['hold'] >= 0
            assert set(frame['pose']) <= set(getup.JOINTS)
            assert all(math.isfinite(angle) for angle in frame['pose'].values())


# ---------------------------------------------------------------- learning from games
def test_outcome_counts_losing_time():
    up, down = [0, 0, 0.55], [0, 0, 0.1]
    assert learn_from_games.losing(down, up) and not learn_from_games.losing(up, down)
    assert learn_from_games.losing([1.2, 0, 0.5], up)
    rows = [(False, True)] * 200
    assert learn_from_games.outcome(rows, 0.0, 0) == 1.0
    assert learn_from_games.outcome(rows, 0.0, 1) == -1.0


def test_only_clear_differences_become_lessons():
    clear = [('c', 'attack', True, -0.5 + 0.01 * (i % 3)) for i in range(20)] + \
            [('c', 'wait', True, 0.5 + 0.01 * (i % 3)) for i in range(20)]
    assert learn_from_games.learn(clear)[1] == {'c': {'attack': 'wait'}}
    noise = [('c', a, True, (-1) ** i) for a in ('attack', 'wait') for i in range(20)]
    assert learn_from_games.learn(noise)[1] == {}
    few = [('c', 'attack', True, -0.5)] * 20 + [('c', 'wait', True, 0.5)] * 3
    assert learn_from_games.learn(few)[1] == {}


# ---------------------------------------------------------------- match tools
def test_win_rate_interval():
    low, high = tournament.interval(7, 12)
    assert 0.31 < low < 0.33 and 0.80 < high < 0.82
    assert tournament.interval(0, 0) == (0.0, 1.0)


def test_stopping_a_match_that_already_ended():
    import subprocess
    proc = subprocess.Popen(['true'], start_new_session=True)
    proc.wait()
    match.stop(proc)   # the live window may be closed first


# ---------------------------------------------------------------- the trained model, when it is downloaded
@pytest.mark.skipif(not brain.available(), reason='model not downloaded')
def test_model_follows_its_teacher():
    model = brain.Brain()
    lessons = json.loads((ROOT / 'results' / 'lessons.json').read_text())['lessons']
    situations = list(policy.all_features())[::40]
    same = sum(model.decide(f)[0] == policy.learned_policy(f, lessons) for f in situations)
    assert same / len(situations) > 0.9


# ---------------------------------------------------------------- tournament
def test_reading_a_game():
    out = 't=  1\n[bulldozer] fallen on back, attempt 1\n[bulldozer] fallen on back, attempt 2\nt= 17\nBlue is KO. Red wins!\nperformance:1'
    game = tournament.read_game(out)
    assert game['won'] and game['falls'] == 1 and game['seconds'] == 17 and not game['crashed']
    assert not tournament.read_game(out, we_are_blue=True)['won']
    assert tournament.read_game('Traceback')['won'] is None


def test_games_against_ourselves_are_not_counted():
    games = [{'opponent': 'eve', 'won': True}, {'opponent': 'eve', 'won': False}, {'opponent': 'self', 'won': True}]
    summary = tournament.summarise(games, 'llm', 'red')
    assert (summary['wins'], summary['games']) == (1, 2) and summary['per_opponent'] == {'eve': '1/2', 'self': '1/1'}
