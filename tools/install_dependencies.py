"""Restore the pinned wheels in vendor/; the system Python is never modified.

    python3 tools/install_dependencies.py
"""
import hashlib
import json
from pathlib import Path
import platform
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
# (project, version, wheel file, SHA-256) — Python 3.12, Linux ARM64.
WHEEL_MACHINE = 'aarch64'
WHEEL_PYTHON = (3, 12)
WHEELS = [
    ('scipy', '1.14.1', 'scipy-1.14.1-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl',
     '30ac8812c1d2aab7131a79ba62933a2a76f582d5dbbc695192453dae67ad6310'),
    # Zenoh client, same version as the remote zenoh-bridge-ros2dds router.
    ('eclipse-zenoh', '1.10.2', 'eclipse_zenoh-1.10.2-cp39-abi3-manylinux_2_28_aarch64.whl',
     'd732e89381c1ad28ee587ad11da4ed2d8b12d985f32d0485658c81b125f4ef9b'),
]


def main():
    # Elsewhere these wheels would hide a working SciPy of the system behind one that
    # cannot load (a PC: x86_64, Python 3.10).
    machine = platform.machine()
    python = sys.version_info[:2]
    if machine != WHEEL_MACHINE or python != WHEEL_PYTHON:
        print(f'vendor/ not filled: its wheels are for Linux ARM64 and Python 3.12, this is '
              f'{machine} with Python {python[0]}.{python[1]}. Install SciPy in this Python, '
              f'and eclipse-zenoh for the robots received over Zenoh.')
        return
    downloads = ROOT / 'downloads'
    downloads.mkdir(exist_ok=True)
    for project, version, filename, checksum in WHEELS:
        wheel = downloads / filename
        if not wheel.exists():
            metadata = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/{project}/{version}/json'))
            artifact = next(item for item in metadata['urls'] if item['filename'] == filename)
            urllib.request.urlretrieve(artifact['url'], wheel)
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != checksum:
            raise RuntimeError(f'{project} wheel checksum mismatch; installation stopped')
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(ROOT / 'vendor')
        print(f'{project} {version} restored in vendor/ (Python 3.12, Linux ARM64).')


if __name__ == '__main__':
    main()
