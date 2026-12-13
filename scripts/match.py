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
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEBOTS = ROOT / '.webots' / 'webots' / 'webots'
REF = Path(os.environ.get('WRESTLING_REF', ROOT / '.refs'))  # example controllers, cloned by scripts/get_refs.sh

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
    shutil.copytree(ROOT, workdir, ignore=shutil.ignore_patterns('.webots', '.venv', '.git', '.refs', 'runs'))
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
    mirror = ROOT / '.webots' / 'assets'
    if not mirror.is_dir():
        sys.exit('asset mirror missing: run scripts/fetch_assets.py first')
    for f in list((workdir / 'worlds').glob('*.wbt')) + list((workdir / 'protos').glob('*.proto')):
        f.write_text(re.sub(r'https://raw\.githubusercontent\.com/cyberbotics/webots/R2023[ab]/', f'{mirror}/',
                            f.read_text()))
    referee = controllers / 'referee' / 'referee.py'
    text = referee.read_text()
    anchor = '            box = [0] * 3\n'
    text = text.replace(anchor, TRACE_PATCH.lstrip('\n') + anchor, 1)
    anchor = "        coverage_labels = [''] * 2\n"
    text = text.replace(anchor, MOVIE_START + anchor, 1)
    anchor = '            self.animationStopRecording()'
    text = text.replace(anchor, MOVIE_STOP + anchor, 1)
    referee.write_text(text)


def run(red, blue, trace=False, timeout=400, seconds=None, movie=None, live=False):
    with tempfile.TemporaryDirectory(prefix='wrestling-') as tmp:
        workdir = Path(tmp) / 'project'
        prepare(red, blue, workdir)
        env = dict(os.environ)
        env['PATH'] = f"{ROOT / '.venv' / 'bin'}:{env['PATH']}"
        env['CI'] = '1'
        env.pop('WAYLAND_DISPLAY', None)
        view = ['--no-rendering', '--minimize']
        if movie:
            env['MATCH_MOVIE'] = str(Path(movie).resolve())
            view = []  # the movie needs the 3D view
            timeout = 1800
        cmd = ['xvfb-run', '-a', '-s', '-screen 0 1920x1080x24', str(WEBOTS), '--batch', '--mode=fast',
               *view, '--stdout', '--stderr', str(workdir / 'worlds' / 'wrestling.wbt')]
        if live:
            # a Webots window on this desktop, in real time; it stays open on the result until closed
            env['QT_QPA_PLATFORM'] = 'xcb'
            cmd = [str(WEBOTS), '--batch', '--mode=realtime', '--stdout', '--stderr',
                   str(workdir / 'worlds' / 'wrestling.wbt')]
            timeout = float('inf')
        start = time.time()
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                start_new_session=True)
        result, lines = None, []
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                line = line.rstrip()
                lines.append(line)
                if 'TRACE' in line:
                    if trace:
                        print(line.split('TRACE ', 1)[1])
                    if seconds is not None and int(re.search(r't=\s*(\d+)', line).group(1)) >= seconds:
                        break
                elif 'Fontconfig' in line:
                    continue
                elif re.search(r'wins|KO|Error|Traceback|error|bulldozer|movie', line) or trace:
                    print(line)
                m = re.search(r'performance:(\d)', line)
                if m:
                    result = int(m.group(1))
                    if live:
                        print('Game over. Close the Webots window to finish.', flush=True)
                        proc.wait()
                    break
                if time.time() - start > timeout:
                    print('TIMEOUT')
                    break
        finally:
            os.killpg(proc.pid, 9)
            proc.wait()
        if result is None:
            print('\n'.join(lines[-40:]))
        print(f'RESULT: {"RED (participant) wins" if result == 1 else "BLUE (opponent) wins" if result == 0 else "no result"}'
              f'  [{time.time() - start:.0f} s wall]')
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
    run(resolve(args.red), resolve(args.blue), args.trace, seconds=args.seconds, movie=args.movie, live=args.live)
