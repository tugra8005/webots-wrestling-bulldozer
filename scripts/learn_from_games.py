"""Learn from recorded games which action works in which situation.

    .venv/bin/python scripts/tournament.py --decider rules --rounds 8 --explore 0.35 --games runs/explore
    .venv/bin/python scripts/learn_from_games.py runs/explore

In the training games the robot follows the hand-written rule, but in about a third of the one-second
turns it tries a random action instead. Each turn is scored by what happened in the next HORIZON
seconds: the share of that time the opponent was losing (down or off the ring) minus the share we were.
The random turns are what allows a comparison: without them each situation would show one action only.

For every kind of situation (policy.cell) the actions are compared, and where another action clearly beat
the rule's own, the correction is written to results/lessons.json. scripts/train_brain.py teaches the
language model the corrected policy.
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'controllers' / 'participant'))
from policy import Features, cell  # noqa: E402

HORIZON = 8.0      # s
LOW_HEAD = 0.45    # m, and outside the ring at 1 m: the referee's conditions
MIN_TURNS = 12     # turns needed with an action before it may replace the rule's
CONFIDENCE = 1.64  # standard errors by which it must be better


def losing(head, other):
    x, y, z = head
    return z < other[2] and (z < LOW_HEAD or abs(x) > 1 or abs(y) > 1)


def read_truth(path):
    """[(we as red are losing, blue is losing), ...] ten times a second."""
    rows = []
    for line in path.read_text().splitlines():
        v = [float(n) for n in line.split()]
        red, blue = v[1:4], v[4:7]
        rows.append((losing(red, blue), losing(blue, red)))
    return rows


def outcome(rows, start, me):
    """Opponent's minus our share of losing time after `start`; a finished game stays as it ended."""
    first, count = round(start * 10), round(HORIZON * 10)
    part = [rows[min(i, len(rows) - 1)] for i in range(first, first + count)]
    return sum(row[1 - me] - row[me] for row in part) / count


def turns(folder):
    """One (cell, action, explored, score) per turn of every recorded game."""
    for truth in sorted(Path(folder).glob('*-truth.txt')):
        rows = read_truth(truth)
        for me, name in enumerate(('participant', 'opponent')):
            log = truth.with_name(truth.name.replace('truth.txt', f'{name}.jsonl'))
            if not log.is_file() or len(rows) < 50:
                continue
            seen = None
            for line in log.read_text().splitlines():
                d = json.loads(line)
                if d['epoch'] == seen:
                    continue
                seen = d['epoch']
                yield cell(Features(**d['f'])), d['action'], d['explored'], outcome(rows, d['t'], me)


def learn(data):
    """{cell: {action: [n, mean, standard error]}} and the corrections it supports."""
    scores = defaultdict(lambda: defaultdict(list))
    for where, action, _, score in data:
        scores[where][action].append(score)
    values, lessons = {}, {}
    for where, actions in sorted(scores.items()):
        everything = [s for group in actions.values() for s in group]
        mean_all = sum(everything) / len(everything)
        spread = math.sqrt(sum((s - mean_all) ** 2 for s in everything) / max(1, len(everything) - 1))
        values[where] = {a: [len(g), round(sum(g) / len(g), 3), round(spread / math.sqrt(len(g)), 3)]
                         for a, g in sorted(actions.items())}
        enough = {a: v for a, v in values[where].items() if v[0] >= MIN_TURNS}
        if not enough:
            continue
        for action, (_, mean, error) in enough.items():
            def clearly(other):   # standard errors by which the other action was better
                return (enough[other][1] - mean) / max(1e-9, math.hypot(error, enough[other][2]))
            best = max(enough, key=clearly)
            if best != action and clearly(best) > CONFIDENCE:
                lessons.setdefault(where, {})[action] = best
    return values, lessons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'lessons.json'))
    args = ap.parse_args()
    data = list(turns(args.folder))
    values, lessons = learn(data)
    games = len(list(Path(args.folder).glob('*-truth.txt')))
    for where, actions in values.items():
        print(f'{where}: ' + ', '.join(f'{a} {v[1]:+.2f}±{v[2]:.2f} (n={v[0]})' for a, v in actions.items()))
        for old, new in lessons.get(where, {}).items():
            print(f'    lesson: {old} -> {new}')
    print(f'{games} games, {len(data)} turns, {sum(e for _, _, e, _ in data)} of them random; actions '
          f'{dict(Counter(a for _, a, _, _ in data))}')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'games': games, 'turns': len(data), 'horizon_seconds': HORIZON, 'lessons': lessons,
                               'values_n_mean_error': values}, indent=1) + '\n')


if __name__ == '__main__':
    main()
