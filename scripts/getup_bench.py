"""Knock the robot over many times without an opponent and report how well it gets back up.

    .venv/bin/python scripts/getup_bench.py --trials 100
    .venv/bin/python scripts/getup_bench.py --trials 100 --old 024c420   # get-up and gait of that commit

A trial counts as recovered when the robot stands and walks for 1.5 s before the referee's 10 s
knock-out count runs out. Writes results/getup_bench.json (or --save).
"""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import webots_bench  # noqa: E402


def run(seed, trials, disturb, old):
    with tempfile.TemporaryDirectory(prefix='getup-') as tmp:
        folder = Path(tmp)
        webots_bench.prepare(folder)
        if old:
            code = subprocess.run(['git', 'show', f'{old}:controllers/participant/getup.py'], cwd=webots_bench.ROOT,
                                  capture_output=True, text=True, check=True).stdout
            (folder / 'controllers' / 'participant' / 'getup.py').write_text(code)
        config = {'seed': seed, 'trials': trials, 'disturb': disturb, 'template_gait': bool(old)}
        out = webots_bench.start(folder, config).communicate()[0]
    if 'BENCH-DONE' not in out:
        sys.exit(out[-3000:])
    return [json.loads(line.split('BENCH ', 1)[1]) for line in out.splitlines() if 'BENCH {' in line]


def summary(results):
    times = [r['time'] for r in results if r['up']]
    share = {}
    for side in ('front', 'back', 'left', 'right'):
        group = [r for r in results if r['fell'] == side]
        share[side] = f'{sum(r["up"] for r in group)}/{len(group)}'
    return {'falls': len(results), 'recovered': len(times), 'median_seconds': statistics.median(times) if times else None,
            'recovered_within_10_s': sum(t <= 10 for t in times),
            'recovered_first_try': sum(r['up'] and r['attempts'] <= 1 for r in results), 'recovered_by_side': share}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=100)
    ap.add_argument('--seed', type=int, default=100)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--disturb', type=float, default=0.0, help='N s, random pushes while it gets up')
    ap.add_argument('--old', help='commit whose getup.py, with the template gait, is tested instead')
    ap.add_argument('--save', default=str(webots_bench.ROOT / 'results' / 'getup_bench.json'))
    args = ap.parse_args()
    each = args.trials // args.jobs
    with ThreadPoolExecutor(args.jobs) as pool:
        parts = pool.map(lambda i: run(args.seed + i, each, args.disturb, args.old), range(args.jobs))
        results = [r for part in parts for r in part]
    total = {'version': args.old or 'current', 'disturb': args.disturb, **summary(results)}
    print(json.dumps(total, indent=1))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**total, 'trials': results}, indent=1) + '\n')


if __name__ == '__main__':
    main()
