"""Start Webots on the get-up bench world (the ring and one robot, no opponent, no cameras used)."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEBOTS = ROOT / '.webots' / 'webots' / 'webots'
MIRROR = ROOT / '.webots' / 'assets'

ROBOT = '''Floor {
  size 6 6
}
WrestlingRing {
}
DEF WRESTLER_RED Nao {
  translation 0 0 0.384
  name "participant"
  controller "getup_bench"
  supervisor TRUE
  synchronization TRUE
  selfCollision TRUE
}
'''


def use_mirror(folder):
    """Point the remote asset links of a project copy at the local mirror (scripts/fetch_assets.py)."""
    for f in list((folder / 'worlds').glob('*.wbt')) + list((folder / 'protos').glob('*.proto')):
        f.write_text(re.sub(r'https://raw\.githubusercontent\.com/cyberbotics/webots/R2023[ab]/', f'{MIRROR}/',
                            f.read_text()))


def prepare(folder):
    """Copy the controllers and write the bench world, made from the match world's own header."""
    skip = shutil.ignore_patterns('__pycache__')
    for name in ('controllers', 'protos', 'worlds'):
        shutil.copytree(ROOT / name, folder / name, ignore=skip)
    world = (ROOT / 'worlds' / 'wrestling.wbt').read_text()
    header = re.sub(r' *window .*\n', '', world[:world.index('Viewpoint {')])
    path = folder / 'worlds' / 'getup_bench.wbt'
    path.write_text(header + ROBOT)
    use_mirror(folder)
    return path


def start(folder, config, output=subprocess.PIPE, **env):
    """Start one Webots process in a prepared folder; returns the Popen object.

    Webots prints a lot: read the output, or pass output=subprocess.DEVNULL, or it stops when the pipe is full.
    """
    environment = dict(os.environ, GETUP_BENCH=json.dumps(config), OPENBLAS_NUM_THREADS='1',
                       PATH=f"{ROOT / '.venv' / 'bin'}:{os.environ['PATH']}", **env)
    cmd = ['xvfb-run', '-a', str(WEBOTS), '--batch', '--mode=fast', '--no-rendering', '--minimize', '--stdout',
           '--stderr', str(folder / 'worlds' / 'getup_bench.wbt')]
    return subprocess.Popen(cmd, env=environment, stdout=output, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
