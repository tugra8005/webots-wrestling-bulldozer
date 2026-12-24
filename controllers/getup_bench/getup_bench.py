"""Get-up test bench: knock one walking robot over again and again and time its recovery.

Started by scripts/getup_bench.py in a world with the ring and a single robot. Each trial restores
the start state, walks, shoves the robot in a random direction until it falls, and then runs the
same recovery code as in a match (participant/getup.py). A trial succeeds when the robot is back up
and stays up for 1.5 s of walking before the referee's 10 s knock-out count would have run out.

Trials depend only on the seed, so two get-up versions can be compared on the same kind of falls.

With GETUP_QUEUE set it is a worker of scripts/tune_getup.py instead: it records a pool of fallen
poses once and then scores the candidate motions that arrive as files in that folder.
"""

import json
import math
import os
import random
import sys
import time
from pathlib import Path

from controller import Supervisor

sys.path.append('..')
sys.path.append('../participant')
from getup import GetUp  # noqa: E402
from utils.gait_manager import GaitManager  # noqa: E402
from walk import Walker  # noqa: E402

LOW_HEAD = 0.45      # m, the referee's knock-out height (controllers/referee/referee.py)
KO_TIME = 10.0       # s the head may stay low
STEADY_TIME = 1.5    # s of walking that count as "back up"


class KnockedOut(Exception):
    pass


class TemplateWalk:
    """The template's gait as the robot used it before walk.py, for comparison."""

    def __init__(self, robot, time_step):
        self.gait = GaitManager(robot, time_step)

    def restart(self):
        pass

    def command(self):
        self.gait.update_theta()
        self.gait.command_to_motors()


class Bench(Supervisor):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dt = int(self.getBasicTimeStep())
        self.node = self.getSelf()
        self.head = self.node.getFromProtoDef('HEAD_SLOT')
        self.walker = TemplateWalk(self, self.dt) if config.get('template_gait') else Walker(self, self.dt)
        self.getup = GetUp(self, self.dt)
        self.low_since = None
        self.counting = False
        self.shoves = []

    def step(self, dt=None):
        """One simulation step that also keeps the referee's knock-out count and applies planned shoves."""
        result = super().step(self.dt if dt is None else dt)
        if not self.counting:
            return result
        t = self.getTime()
        if self.head.getPosition()[2] > LOW_HEAD:
            self.low_since = None
        elif self.low_since is None:
            self.low_since = t
        elif t - self.low_since > KO_TIME:
            raise KnockedOut
        if self.shoves and t >= self.shoves[0][0]:
            self.shove(*self.shoves.pop(0)[1:])
        return result

    def shove(self, direction, impulse):
        """A push of `impulse` N s on the upper body, given within one step."""
        force = impulse / (self.dt / 1000)
        self.node.addForceWithOffset([force * math.cos(direction), force * math.sin(direction), 0.0],
                                     [0.0, 0.0, 0.08], False)

    def fall(self, rng):
        """Walk from the start pose and shove until the robot falls. Returns the side, or None if it never fell."""
        self.counting = False
        self.shoves = []
        self.low_since = None
        self.node.loadState('start')
        self.node.resetPhysics()
        for _ in range(5):
            super().step(self.dt)
        walk_until = self.getTime() + rng.uniform(0.6, 1.6)
        direction = rng.uniform(-math.pi, math.pi)
        self.walker.restart()
        while self.getTime() < walk_until:
            self.walker.command()
            self.step()
            self.getup.fallen()
        for _ in range(10):
            self.shove(direction, rng.uniform(5.0, 8.0))
            for _ in range(60):
                self.walker.command()
                self.step()
                if self.getup.fallen():
                    return self.getup.orientation()
        return None

    def trial(self, rng):
        fell = self.fall(rng)
        if not fell:
            return None
        start = self.getTime()
        self.counting = True
        strength = self.config.get('disturb', 0.0)
        if strength:
            t = start
            while t < start + 25:
                t += rng.uniform(0.5, 2.0)
                self.shoves.append((t, rng.uniform(-math.pi, math.pi), rng.uniform(0.3, 1.0) * strength))
        attempts = 0
        try:
            while True:
                attempts += self.getup.run() or 0
                self.walker.restart()
                steady = self.getTime() + STEADY_TIME
                while self.getTime() < steady and not self.getup.fallen():
                    self.walker.command()
                    self.step()
                if self.getTime() >= steady and self.head.getPosition()[2] > LOW_HEAD:
                    return {'fell': fell, 'up': True, 'attempts': attempts,
                            'time': round(self.getTime() - start - STEADY_TIME, 2)}
        except KnockedOut:
            return {'fell': fell, 'up': False, 'attempts': attempts, 'time': None}

    def run(self):
        for _ in range(3):
            super().step(self.dt)
        self.node.saveState('start')
        seed = self.config.get('seed', 0)
        for i in range(self.config.get('trials', 20)):
            result = self.trial(random.Random(seed * 100003 + i))
            if result:
                print('BENCH ' + json.dumps({'trial': i, **result}), flush=True)
        print('BENCH-DONE', flush=True)
        self.simulationQuit(0)
        super().step(self.dt)

    # ---------------------------------------------------------------- tuning worker
    def record_falls(self, count):
        """Save `count` fallen poses per side; the same ones in every worker."""
        self.pool = {'front': [], 'back': []}
        for i in range(count * 6):
            if min(len(names) for names in self.pool.values()) >= count:
                break
            if not self.fall(random.Random(777000 + i)):
                continue
            for _ in range(3):   # a side fall is rolled onto the front or back first, as in a match
                self.getup.wait(0.3)
                side = self.getup.orientation()
                if side not in ('left', 'right'):
                    break
                self.getup.roll(side)
            if side in self.pool and len(self.pool[side]) < count:
                name = f'{side}{len(self.pool[side])}'
                self.node.saveState(name)
                self.pool[side].append(name)

    def score(self, side, motions, arms, falls, shove, seed):
        """Mean cost of one get-up attempt over the chosen falls: seconds needed, more if it failed."""
        self.getup.motions = motions
        self.getup.arms = arms
        total, ups = 0.0, 0
        for number in falls:
            rng = random.Random(seed * 1009 + number)
            self.node.loadState(self.pool[side][number % len(self.pool[side])])
            self.node.resetPhysics()
            start = self.getTime()
            self.low_since, self.counting = None, True
            self.shoves = [(start + rng.uniform(0.3, 4.5), rng.uniform(-math.pi, math.pi), shove)] if shove else []
            self.getup.play(side)
            up_time = self.getTime() - start
            self.walker.restart()
            steady, upright = 0, self.node.getOrientation()[8]
            while steady < STEADY_TIME * 1000 / self.dt and not self.getup.fallen():
                self.walker.command()
                self.step()
                steady += 1
            ok = steady >= STEADY_TIME * 1000 / self.dt and self.head.getPosition()[2] > LOW_HEAD
            ups += ok
            walked = steady * self.dt / 1000 / STEADY_TIME
            total += up_time if ok else 10.0 + 5.0 * (1 - upright) + 4.0 * (1 - walked)
        self.counting = False
        return total / len(falls), ups

    def work(self, queue, worker):
        self.node.saveState('start')
        self.record_falls(self.config.get('pool', 24))
        print('BENCH ' + json.dumps({k: len(v) for k, v in self.pool.items()}), flush=True)
        while True:
            for job in sorted(queue.glob(f'job-{worker}-*.json')):
                task = json.loads(job.read_text())
                job.unlink()
                if task.get('quit'):
                    self.simulationQuit(0)
                    super().step(self.dt)
                    return
                cost, ups = self.score(**task)
                out = queue / job.name.replace('job', 'part')
                out.write_text(json.dumps({'cost': cost, 'ups': ups}))
                out.rename(queue / job.name.replace('job', 'done'))
            time.sleep(0.02)


if __name__ == '__main__':
    bench = Bench(json.loads(os.environ.get('GETUP_BENCH', '{}')))
    if os.environ.get('GETUP_QUEUE'):
        for _ in range(3):
            bench.step()
        bench.work(Path(os.environ['GETUP_QUEUE']), os.environ['GETUP_WORKER'])
    else:
        bench.run()
