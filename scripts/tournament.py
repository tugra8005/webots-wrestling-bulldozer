"""Play our controller (red) against several opponents (blue) and print a results table.

Usage:
    .venv/bin/python scripts/tournament.py                    # every opponent once
    .venv/bin/python scripts/tournament.py --rounds 2 eve self
    .venv/bin/python scripts/tournament.py --as-blue           # we play blue against each red opponent

Matches run two at a time (--jobs); the world is unsynchronised, so heavier parallel load
slows the controllers and can change results.
"""

import argparse
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALL = ['wave', 'alice', 'david', 'eve', 'fatima', 'self']
LOGS = ROOT / 'runs'


def play(opponent, round_no, as_blue):
    LOGS.mkdir(exist_ok=True)
    red, blue = (opponent, 'self') if as_blue else ('self', opponent)
    cmd = [sys.executable, str(ROOT / 'scripts' / 'match.py'), '--red', red, '--blue', blue, '--trace']
    start = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600).stdout
    log = LOGS / f'{"blue" if as_blue else "red"}-vs-{opponent}-{round_no}.log'
    log.write_text(out)
    verdict = next((line for line in out.splitlines() if re.search(r'KO\. |wins coverage', line)), 'no verdict')
    perf = re.search(r'performance:(\d)', out)
    red_won = perf is not None and perf.group(1) == '1'
    we_won = red_won != as_blue if perf else None
    last = [line for line in out.splitlines() if line.startswith('t=')]
    return opponent, round_no, we_won, verdict, last[-1] if last else '', time.time() - start, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('opponents', nargs='*', default=ALL)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--as-blue', action='store_true')
    args = parser.parse_args()
    games = [(o, r) for r in range(1, args.rounds + 1) for o in args.opponents]
    wins = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        for opp, rnd, won, verdict, last, secs, log in pool.map(lambda g: play(*g, args.as_blue), games):
            wins += bool(won)
            mark = 'WIN ' if won else 'LOSS' if won is False else '??? '
            print(f'{mark} vs {opp:7s} #{rnd}  {verdict:45s} {last}  ({secs:.0f} s, {log.name})', flush=True)
    print(f'\n{wins}/{len(games)} won')


if __name__ == '__main__':
    main()
