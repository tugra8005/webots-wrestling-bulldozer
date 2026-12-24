"""Tune the get-up motions on recorded falls (CMA-ES over timing and joint angles).

    uv pip install --python .venv/bin/python cma
    .venv/bin/python scripts/tune_getup.py front --minutes 60
    .venv/bin/python scripts/tune_getup.py back --minutes 60

Starts from controllers/participant/getup_motions.json and writes the best motion back to it. Every
generation scores all candidates on the same falls, drawn from a pool; the cost is the time to stand
up, with a penalty when the robot is not on its feet after 1.5 s of walking.
"""

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import webots_bench  # noqa: E402

MOTIONS = webots_bench.ROOT / 'controllers' / 'participant' / 'getup_motions.json'
TIME_SCALE = 0.5     # one unit of a timing parameter changes a duration by a factor e^0.5
ANGLE_SCALE = 0.25   # rad per unit of a joint parameter


def decode(x, base, first_angle_frame):
    """Parameter vector -> frames. Two timing parameters per frame, one per joint angle from first_angle_frame on."""
    frames, i = [], 0
    for number, frame in enumerate(base):
        move = max(0.02, frame['move']) * math.exp(TIME_SCALE * x[i])
        hold = max(0.02, frame['hold']) * math.exp(TIME_SCALE * x[i + 1])
        i += 2
        pose = dict(frame['pose'])
        if number >= first_angle_frame:
            for joint in pose:
                pose[joint] = round(pose[joint] + ANGLE_SCALE * x[i], 4)
                i += 1
        frames.append({'move': round(move, 3), 'hold': round(hold, 3), 'pose': pose})
    return frames


def size(base, first_angle_frame):
    return sum(2 + (len(f['pose']) if n >= first_angle_frame else 0) for n, f in enumerate(base))


class Workers:
    def __init__(self, count, folder):
        self.queue = Path(folder) / 'queue'
        self.queue.mkdir()
        self.count, self.number, self.procs = count, 0, []
        for w in range(count):
            project = Path(folder) / f'project{w}'
            project.mkdir()
            webots_bench.prepare(project)
            self.procs.append(webots_bench.start(project, {}, subprocess.DEVNULL, GETUP_QUEUE=str(self.queue), GETUP_WORKER=str(w)))

    def score(self, tasks):
        """Spread the tasks over the workers, wait, and return their results in order."""
        names = []
        for i, task in enumerate(tasks):
            self.number += 1
            name = f'{i % self.count}-{self.number:07d}.json'
            part = self.queue / f'new-{name}'
            part.write_text(json.dumps(task))
            part.rename(self.queue / f'job-{name}')
            names.append(self.queue / f'done-{name}')
        results = []
        for path in names:
            while not path.exists():
                if any(p.poll() is not None for p in self.procs):
                    sys.exit('a Webots worker stopped')
                time.sleep(0.05)
            results.append(json.loads(path.read_text()))
            path.unlink()
        return results

    def close(self):
        for p in self.procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)


def main():
    import cma
    ap = argparse.ArgumentParser()
    ap.add_argument('side', choices=['front', 'back'])
    ap.add_argument('--minutes', type=float, default=60)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--pop', type=int, default=16)
    ap.add_argument('--falls', type=int, default=4, help="falls per candidate")
    ap.add_argument('--sigma', type=float, default=0.3)
    ap.add_argument('--shove', type=float, default=0.0, help='N s, one random push during each get-up')
    ap.add_argument('--first-angle-frame', type=int, default=2)
    ap.add_argument('--out', default=str(MOTIONS))
    args = ap.parse_args()

    motions = json.loads(MOTIONS.read_text())
    base = motions[args.side]
    dims = size(base, args.first_angle_frame)
    es = cma.CMAEvolutionStrategy([0.0] * dims, args.sigma,
                                  {'popsize': args.pop, 'seed': 1, 'verbose': -9, 'CMA_diagonal': True})
    rng, start = random.Random(5), time.time()
    with tempfile.TemporaryDirectory(prefix='getup-') as folder:
        workers = Workers(args.jobs, folder)
        try:
            def tasks(xs, falls, seed, shove):
                return [{'side': args.side, 'arms': 0.0, 'falls': falls, 'seed': seed, 'shove': shove,
                         'motions': {args.side: decode(x, base, args.first_angle_frame)}} for x in xs]

            check = list(range(24))
            best_x, best = [0.0] * dims, workers.score(tasks([[0.0] * dims], check, 0, args.shove))[0]
            print(f'{dims} parameters; start: cost {best["cost"]:.2f}, up {best["ups"]}/{len(check)}', flush=True)
            generation = 0
            while time.time() - start < args.minutes * 60:
                generation += 1
                xs = es.ask()
                falls = rng.sample(range(24), args.falls)
                results = workers.score(tasks(xs, falls, generation, args.shove))
                es.tell(xs, [r['cost'] for r in results])
                if generation % 5 == 0:
                    mean = list(es.mean)
                    top = min(range(len(xs)), key=lambda i: results[i]['cost'])
                    for x, r in zip((mean, list(xs[top])),
                                    workers.score(tasks([mean, xs[top]], check, 0, args.shove))):
                        if r['cost'] < best['cost']:
                            best_x, best = x, r
                            motions[args.side] = decode(best_x, base, args.first_angle_frame)
                            Path(args.out).write_text(json.dumps(motions, indent=1) + '\n')
                    print(f'gen {generation} [{(time.time() - start) / 60:.0f} min] generation mean '
                          f'{sum(r["cost"] for r in results) / len(results):.2f}, best on 24 falls: cost '
                          f'{best["cost"]:.2f}, up {best["ups"]}/{len(check)}', flush=True)
        finally:
            workers.close()


if __name__ == '__main__':
    main()
