"""Play our controller (red) against several opponents (blue) and print a results table.

Usage:
    .venv/bin/python scripts/tournament.py                    # every opponent once
    .venv/bin/python scripts/tournament.py --rounds 2 eve self
    .venv/bin/python scripts/tournament.py --as-blue           # we play blue against each red opponent
    .venv/bin/python scripts/tournament.py --rounds 4 --save results/games-llm.json
    .venv/bin/python scripts/tournament.py --decider rules --explore 0.35 --seconds 75 --games runs/explore

Matches run two at a time (--jobs); the world is unsynchronised, so heavier parallel load
slows the controllers and can change results.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALL = ['wave', 'alice', 'david', 'eve', 'fatima', 'self']
FALL = re.compile(r'fallen on (\w+), attempt 1\b')


def interval(wins, games):
    """95 % Wilson interval of a win rate: how much these few games really say."""
    if not games:
        return 0.0, 1.0
    z, p = 1.96, wins / games
    middle = (p + z * z / (2 * games)) / (1 + z * z / games)
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / (1 + z * z / games)
    return max(0.0, middle - half), min(1.0, middle + half)


def read_game(out, we_are_blue=False, both_ours=False):
    """What the output of match.py says about a game."""
    lines = out.splitlines()
    verdict = next((line for line in lines if re.search(r'KO\. |wins coverage', line)), 'no verdict')
    performance = re.search(r'performance:(\d)', out)
    red_won = performance is not None and performance.group(1) == '1'
    times = re.findall(r'^t=\s*(\d+)', out, re.M)
    game = {'won': red_won != we_are_blue if performance else None, 'verdict': verdict,
            'seconds': int(times[-1]) if times else None, 'falls': None, 'safety_overrides': None,
            'crashed': 'Traceback' in out}
    if not both_ours:   # against ourselves the output of the two robots cannot be told apart
        ours = [line for line in lines if '[bulldozer]' in line]
        game['falls'] = sum(bool(FALL.search(line)) for line in ours)
        game['safety_overrides'] = max((int(n) for n in re.findall(r'overrides=(\d+)', '\n'.join(ours))), default=0)
    return game


def play(opponent, round_no, args):
    folder = Path(args.games).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    colour = 'blue' if args.as_blue else 'red'
    red, blue = (opponent, 'self') if args.as_blue else ('self', opponent)
    name = f'{colour}-vs-{opponent}-{round_no}'
    env = dict(os.environ, WRESTLER_DEBUG='1', WRESTLER_SEED=name, WRESTLER_DECIDER=args.decider)
    if args.explore:
        truth = folder / f'{name}-truth.txt'
        truth.unlink(missing_ok=True)
        env.update(WRESTLER_EXPLORE=str(args.explore), WRESTLER_LOG=str(folder / name), MATCH_TRUTH=str(truth))
    cmd = [sys.executable, str(ROOT / 'scripts' / 'match.py'), '--red', red, '--blue', blue, '--trace']
    if args.seconds:
        cmd += ['--seconds', str(args.seconds)]
    start = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=2000, env=env).stdout
    (folder / f'{name}.log').write_text(out)
    return {'opponent': opponent, 'round': round_no, 'we_play': colour,
            **read_game(out, args.as_blue, opponent == 'self'), 'wall_seconds': round(time.time() - start)}


def summarise(results, decider, colour):
    """Totals. Games against ourselves are listed but not counted: they are won half the time by definition."""
    counted = [g for g in results if g['opponent'] != 'self']
    wins = sum(bool(g['won']) for g in counted)
    low, high = interval(wins, len(counted))
    table = {}
    for g in results:
        won, games = table.get(g['opponent'], (0, 0))
        table[g['opponent']] = (won + bool(g['won']), games + 1)
    return {'decider': decider, 'we_play': colour, 'wins': wins, 'games': len(counted),
            'win_rate_95': [round(low, 3), round(high, 3)],
            'per_opponent': {o: f'{won}/{games}' for o, (won, games) in table.items()}, 'results': results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('opponents', nargs='*', default=ALL)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--first-round', type=int, default=1)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--as-blue', action='store_true')
    parser.add_argument('--decider', choices=['llm', 'rules'], default='llm')
    parser.add_argument('--explore', type=float, default=0.0, help='chance of a random action, for training games')
    parser.add_argument('--seconds', type=int, help='stop each game after this many simulated seconds')
    parser.add_argument('--games', default=str(ROOT / 'runs' / 'games'), help='folder for the log of each game')
    parser.add_argument('--save', help='write the results to this .json file')
    args = parser.parse_args()
    games = [(o, r) for r in range(args.first_round, args.first_round + args.rounds) for o in args.opponents]
    results = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for g in pool.map(lambda g: play(*g, args), games):
            results.append(g)
            mark = 'WIN ' if g['won'] else 'LOSS' if g['won'] is False else '??? '
            print(f'{mark} vs {g["opponent"]:7s} #{g["round"]}  {g["verdict"]:28s} at {g["seconds"]} s, our falls '
                  f'{g["falls"]}  ({g["wall_seconds"]} s wall)' + (' CONTROLLER CRASHED' if g['crashed'] else ''), flush=True)
    summary = summarise(results, args.decider, 'blue' if args.as_blue else 'red')
    low, high = summary['win_rate_95']
    print(f'\n{summary["wins"]}/{summary["games"]} won against other robots (95 % interval {low:.0%} to {high:.0%})')
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
