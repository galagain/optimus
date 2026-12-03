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
ZENOH = ('eclipse-zenoh', '1.10.2')     # same version as the remote zenoh-bridge-ros2dds router
# machine -> (lowest Python, only that Python, [(project, version, wheel file, SHA-256)])
WHEELS = {
    # A robot's computer (Linux ARM64, Python 3.12): SciPy and the Zenoh client.
    'aarch64': ((3, 12), True, [
        ('scipy', '1.14.1', 'scipy-1.14.1-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl',
         '30ac8812c1d2aab7131a79ba62933a2a76f582d5dbbc695192453dae67ad6310'),
        (*ZENOH, 'eclipse_zenoh-1.10.2-cp39-abi3-manylinux_2_28_aarch64.whl',
         'd732e89381c1ad28ee587ad11da4ed2d8b12d985f32d0485658c81b125f4ef9b'),
    ]),
    # A PC (x86_64): the Zenoh client alone, for the robots received over Zenoh. Its wheel
    # suits every Python from 3.9; SciPy stays the one of the system (a SciPy wheel put in
    # vendor/ for another Python would hide it behind one that cannot load).
    'x86_64': ((3, 9), False, [
        (*ZENOH, 'eclipse_zenoh-1.10.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
         'cd3c922c9f018568f9c7c8747f1aad81b646f5d8e98cc24bfa4aa160f35cdb96'),
    ]),
}


def wheels_for(machine, python):
    """The wheels of this machine and Python, or None when vendor/ has none for them."""
    if machine not in WHEELS:
        return None
    lowest, only, wheels = WHEELS[machine]
    if python < lowest or (only and python != lowest):
        return None
    return wheels


def main():
    machine = platform.machine()
    python = sys.version_info[:2]
    wheels = wheels_for(machine, python)
    if wheels is None:
        print(f'vendor/ not filled: no pinned wheel for {machine} with Python {python[0]}.{python[1]}. '
              f'Install SciPy in this Python, and eclipse-zenoh for the robots received over Zenoh.')
        return
    downloads = ROOT / 'downloads'
    downloads.mkdir(exist_ok=True)
    for project, version, filename, checksum in wheels:
        installed = ROOT / 'vendor' / f"{project.replace('-', '_')}-{version}.dist-info"
        if installed.is_dir():
            continue
        wheel = downloads / filename
        if not wheel.exists():
            metadata = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/{project}/{version}/json'))
            artifact = next(item for item in metadata['urls'] if item['filename'] == filename)
            urllib.request.urlretrieve(artifact['url'], wheel)
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != checksum:
            raise RuntimeError(f'{project} wheel checksum mismatch; installation stopped')
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(ROOT / 'vendor')
        print(f'{project} {version} restored in vendor/ ({machine}, Python {python[0]}.{python[1]}).')


if __name__ == '__main__':
    main()
