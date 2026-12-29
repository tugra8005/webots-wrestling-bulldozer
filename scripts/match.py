"""Run one headless wrestling match locally and report the result.

Usage:
    .venv/bin/python scripts/match.py --blue fatima
    .venv/bin/python scripts/match.py --red path/to/red.py --blue self --trace
    .venv/bin/python scripts/match.py --blue david --live      # watch it in a Webots window

The project is copied to a temporary folder. --red replaces the participant (red)
controller, --blue replaces the opponent (blue) controller. Each accepts a path to a
.py file or one of the names in OPPONENTS. The copy's referee prints the head positions
once per second (--trace) so the match can be followed without the 3D view.
"""

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from webots_bench import MIRROR, ROOT, WEBOTS, use_mirror  # noqa: E402

REF = Path(os.environ.get('WRESTLING_REF', ROOT / '.refs'))  # example controllers, cloned as described in README.md

OPPONENTS = {
    'self': ROOT / 'controllers' / 'participant' / 'participant.py',
    'wave': ROOT / 'controllers' / 'opponent' / 'opponent.py',  # template default: waves in place
    'alice': REF / 'wrestling-alice' / 'controllers' / 'participant' / 'participant.py',
    'david': REF / 'wrestling-david' / 'controllers' / 'participant' / 'participant.py',
    'eve': REF / 'wrestling-eve' / 'controllers' / 'participant' / 'participant.py',
    'fatima': REF / 'wrestling-fatima' / 'controllers' / 'participant' / 'participant.py',
}

TRACE_PATCH = '''
            if CI and time % 1000 == 0:
                p0 = self.robot[0].getPosition()
                p1 = self.robot[1].getPosition()
                print('TRACE t=%3d red=(%+.2f %+.2f %.2f) blue=(%+.2f %+.2f %.2f) cov=%.2f/%.2f ko=%d/%d' % (
                    time // 1000, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2],
                    self.coverage[0], self.coverage[1], self.ko_count[0], self.ko_count[1]), flush=True)
'''

INTERESTING = re.compile(r'wins|KO|Error|Traceback|error|bulldozer|movie')
VERDICTS = {1: 'RED (participant) wins', 0: 'BLUE (opponent) wins', None: 'no result'}

# the true head positions ten times a second, for learning from games (scripts/learn_from_games.py)
TRUTH_PATCH = '''
            if os.environ.get('MATCH_TRUTH') and time % 100 == 0:
                with open(os.environ['MATCH_TRUTH'], 'a') as truth:
                    heads = [[round(v, 3) for v in self.robot[i].getPosition()] for i in range(2)]
                    truth.write('%.1f %s\\n' % (time / 1000, ' '.join(str(v) for head in heads for v in head)))
'''

MOVIE_START = '''        if os.environ.get('MATCH_MOVIE'):
            self.movieStartRecording(os.environ['MATCH_MOVIE'], 1280, 720, 0, 90, 1, False)
'''
MOVIE_STOP = '''            if os.environ.get('MATCH_MOVIE'):
                self.movieStopRecording()
                while not self.movieIsReady():
                    self.step(time_step)
                print('movie saved:', os.environ['MATCH_MOVIE'], 'failed' if self.movieFailed() else 'ok', flush=True)
'''


def resolve(spec):
    path = OPPONENTS.get(spec, Path(spec))
    if not Path(path).is_file():
        sys.exit(f'controller not found: {spec} ({path})')
    return Path(path)


def prepare(red, blue, workdir):
    shutil.copytree(ROOT, workdir, ignore=shutil.ignore_patterns('.webots', '.venv', '.git', '.refs', 'runs', '__pycache__'))
    controllers = workdir / 'controllers'
    shutil.copy(red, controllers / 'participant' / 'participant.py')
    # a participant.py used as the opponent must be named after its folder
    for item in (controllers / 'participant').iterdir():
        if item.name not in ('participant.py', 'participant.json'):
            dest = controllers / 'opponent' / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy(item, dest)
    shutil.copy(blue, controllers / 'opponent' / 'opponent.py')
    if not MIRROR.is_dir():
        sys.exit('asset mirror missing: run scripts/fetch_assets.py first')
    use_mirror(workdir)
    referee = controllers / 'referee' / 'referee.py'
    text = referee.read_text()
    anchor = '            box = [0] * 3\n'
    text = text.replace(anchor, TRACE_PATCH.lstrip('\n') + TRUTH_PATCH.lstrip('\n') + anchor, 1)
    anchor = "        coverage_labels = [''] * 2\n"
    text = text.replace(anchor, MOVIE_START + anchor, 1)
    anchor = '            self.animationStopRecording()'
    text = text.replace(anchor, MOVIE_STOP + anchor, 1)
    referee.write_text(text)


class View:
    """How a match is shown (strategy pattern). The base class shows nothing and runs as fast as it can."""
    timeout = 1800   # s of real time
    options = ['--mode=fast', '--no-rendering', '--minimize']
    screen = ['xvfb-run', '-a', '-s', '-screen 0 1920x1080x24']

    def command(self, world):
        return [*self.screen, str(WEBOTS), '--batch', *self.options, '--stdout', '--stderr', str(world)]

    def environment(self):
        return {}

    def finished(self, proc):
        """Called when the result is known, before Webots is stopped."""


class Movie(View):
    timeout = 7200
    options = ['--mode=fast']   # the movie needs the 3D view

    def __init__(self, path):
        self.path = Path(path).resolve()

    def environment(self):
        return {'MATCH_MOVIE': str(self.path)}


class Live(View):
    """A Webots window on this desktop, in real time; it stays open on the result until closed."""
    timeout = float('inf')
    options = ['--mode=realtime']
    screen = []

    def environment(self):
        return {'QT_QPA_PLATFORM': 'xcb'}

    def finished(self, proc):
        print('Game over. Close the Webots window to finish.', flush=True)
        for _ in proc.stdout:   # keep reading: a full pipe would freeze the window
            pass


def stop(proc):
    """Kill Webots and its controllers. They may be gone already, e.g. when the live window was closed."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def follow(proc, lines, trace, seconds, deadline):
    """Print the interesting output until the game ends. Returns 1 if red won, 0 if blue won, None without result."""
    for line in proc.stdout:
        line = line.rstrip()
        lines.append(line)
        if 'TRACE' in line:
            if trace:
                print(line.split('TRACE ', 1)[1])
            if seconds is not None and int(re.search(r't=\s*(\d+)', line).group(1)) >= seconds:
                return None
        elif 'Fontconfig' not in line and (trace or INTERESTING.search(line)):
            print(line)
        result = re.search(r'performance:(\d)', line)
        if result:
            return int(result.group(1))
        if time.time() > deadline:
            print('TIMEOUT')
            return None
    return None


def run(red, blue, view, trace=False, seconds=None):
    """Play one match and return 1 if red won, 0 if blue won, None without result."""
    start, lines = time.time(), []
    with tempfile.TemporaryDirectory(prefix='wrestling-') as tmp:
        workdir = Path(tmp) / 'project'
        prepare(red, blue, workdir)
        env = {**os.environ, 'CI': '1', 'PATH': f"{ROOT / '.venv' / 'bin'}:{os.environ['PATH']}", **view.environment()}
        env.pop('WAYLAND_DISPLAY', None)
        proc = subprocess.Popen(view.command(workdir / 'worlds' / 'wrestling.wbt'), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            result = follow(proc, lines, trace, seconds, start + view.timeout)
            if result is not None:
                view.finished(proc)
        finally:
            stop(proc)
    if result is None:
        print('\n'.join(lines[-40:]))
    print(f'RESULT: {VERDICTS[result]}  [{time.time() - start:.0f} s wall]')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--red', default='self')
    parser.add_argument('--blue', default='wave')
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--seconds', type=int, help='stop after this many simulated seconds')
    parser.add_argument('--movie', help='record the match to this .mp4 file (slower: renders the 3D view)')
    parser.add_argument('--live', action='store_true', help='open the Webots window and play in real time')
    args = parser.parse_args()
    chosen = Live() if args.live else Movie(args.movie) if args.movie else View()
    run(resolve(args.red), resolve(args.blue), chosen, args.trace, args.seconds)
