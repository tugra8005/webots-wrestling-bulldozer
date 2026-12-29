"""Watching a fight without touching it (observer pattern): the robot announces, these print or record."""

import json
from dataclasses import asdict

import policy

PRINT_EVERY = 0.5   # s


class FightObserver:
    """Override what is of interest."""

    def message(self, t, text):
        pass

    def activity_changed(self, t, old, new, odometry):
        pass

    def decided(self, percept, situation, decision, odometry):
        pass


class ConsolePrinter(FightObserver):
    """Debug output; scripts/tournament.py counts falls and safety overrides in it."""

    def __init__(self):
        self.last = -1.0
        self.overrides = 0

    def message(self, t, text):
        print(f'[bulldozer] t={t:.1f} {text}', flush=True)

    def activity_changed(self, t, old, new, odometry):
        self.message(t, f'{old} -> {new} pose={odometry}')

    def decided(self, percept, situation, decision, odometry):
        t = percept.time
        if decision.overridden:
            self.overrides += 1
            self.message(t, f'safety override: {decision.choice} -> {decision.action}')
        if t - self.last < PRINT_EVERY:
            return
        self.last = t
        shares = decision.probabilities or {}
        p = ' p(' + ' '.join(f'{a[:3]}={v:.2f}' for a, v in shares.items()) + ')' if shares else ''
        self.message(t, f'{decision.action:7s}{p} | {policy.render(situation)[32:-11]} | pose={odometry} '
                        f'overrides={self.overrides}')


class GameRecorder(FightObserver):
    """One JSON line per decision, for scripts/learn_from_games.py."""

    def __init__(self, path):
        self.file = open(path, 'w')

    def decided(self, percept, situation, decision, odometry):
        view = [None if v is None else [round(n, 3) for n in (v.x, v.top, v.bottom, v.area)]
                for v in (percept.high, percept.low)]
        print(json.dumps({
            't': round(percept.time, 3), 'f': asdict(situation), 'choice': decision.choice, 'action': decision.action,
            'explored': decision.explored, 'epoch': decision.turn, 'view': view,
            'pose': [round(odometry.x, 2), round(odometry.y, 2), round(odometry.yaw, 2)]}), file=self.file, flush=True)


class Observers(FightObserver):
    """Passes every announcement on to all of its members."""

    def __init__(self, members):
        self.members = list(members)

    def message(self, *event):
        for member in self.members:
            member.message(*event)

    def activity_changed(self, *event):
        for member in self.members:
            member.activity_changed(*event)

    def decided(self, *event):
        for member in self.members:
            member.decided(*event)


def make_observers(settings, robot_name):
    members = []
    if settings.debug:
        members.append(ConsolePrinter())
    if settings.log:
        members.append(GameRecorder(f'{settings.log}-{robot_name}.jsonl'))
    return Observers(members)
