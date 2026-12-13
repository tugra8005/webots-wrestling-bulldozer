"""Mirror the Webots R2023b assets used by worlds/wrestling.wbt into .webots/assets.

Webots downloads remote PROTO files and textures at run time; its parallel HTTP/2 downloads
fail on some networks. This fetches them one by one and rewrites their webots:// links to
the local mirror, so scripts/match.py can run offline.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIRROR = ROOT / '.webots' / 'assets'
BASE = 'https://raw.githubusercontent.com/cyberbotics/webots/R2023b/'
REMOTE = re.compile(r'https://raw\.githubusercontent\.com/cyberbotics/webots/R2023[ab]/([^"\s]+)')
QUOTED = re.compile(r'"((?:webots://)?[^"\s]+\.(?:proto|jpg|jpeg|png|hdr|obj|dae|stl))"')
# textures built from a field value at run time (TexturedBackground "music_hall", Parquetry "mosaic")
EXTRA = [f'projects/default/worlds/textures/cubic/music_hall_{side}.{ext}'
         for side in ('back', 'bottom', 'front', 'left', 'right', 'top') for ext in ('jpg', 'hdr')] + \
        [f'projects/appearances/protos/textures/parquetry/mosaic_parquetry_{kind}.jpg'  # Parquetry "mosaic"
         for kind in ('base_color', 'roughness', 'normal', 'occlusion')]


def fetch(rel):
    dest = MIRROR / rel
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(['curl', '-fsSL', '--retry', '3', '-o', str(dest), BASE + rel])
    if res.returncode != 0:
        dest.unlink(missing_ok=True)
        print(f'  missing: {rel}')
        return None
    print(f'  fetched: {rel}')
    return dest


def crawl():
    seeds = set()
    for f in list((ROOT / 'worlds').glob('*.wbt')) + list((ROOT / 'protos').glob('*.proto')):
        seeds.update(REMOTE.findall(f.read_text()))
    queue, seen = sorted(seeds) + EXTRA, set()
    while queue:
        rel = queue.pop()
        if rel in seen:
            continue
        seen.add(rel)
        path = fetch(rel)
        if path is None or path.suffix != '.proto':
            continue
        text = path.read_text()
        for ref in QUOTED.findall(text):
            if ref.startswith('webots://'):
                queue.append(ref[len('webots://'):])
            elif not ref.startswith(('http', '/')):
                queue.append(str(Path(rel).parent / ref))
        path.write_text(text.replace('webots://', f'{MIRROR}/'))


if __name__ == '__main__':
    crawl()
    print(f'mirror: {MIRROR}', file=sys.stderr)
