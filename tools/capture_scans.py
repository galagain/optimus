"""Record a Zenoh robot's scans with their poses, to replay the detection offline.

    python3 -m tools.capture_scans sim-husky 60 capture.pkl

Writes a list of (stamp, sensor points, rotation, origin) in the robot's map frame.
"""
import json
import pickle
import sys
import time
import project
from sources.base import TransformUnavailable
from sources.zenoh_source import ZenohSource


class Recorder:
    """Stands in for a RobotWorker: keeps what the source delivers."""

    def __init__(self):
        self.scans, self.errors = [], []

    def receive(self, scan):
        self.scans.append(scan)

    def restart(self):
        self.scans.clear()

    def fail(self, _counter, error):
        self.errors.append(str(error))


def capture(robot, seconds):
    config = json.loads((project.ROOT/'robots.json').read_text())
    config = next(item for item in config['robots'] if item['id'] == robot)
    recorder = Recorder()
    source = ZenohSource(config, recorder)
    time.sleep(seconds)
    scans = list(recorder.scans)
    time.sleep(1.0)  # let the poses of the last scans arrive
    frames = []
    for scan in scans:
        try:
            rotation, origin = source.lookup(config['frame'], scan.frame, scan.stamp)
        except TransformUnavailable:
            continue
        frames.append((scan.time, scan.load(), rotation, origin))
    source.close()
    return frames


if __name__ == '__main__':
    frames = capture(sys.argv[1], float(sys.argv[2]))
    with open(sys.argv[3], 'wb') as output:
        pickle.dump(frames, output)
    print(f'{len(frames)} scans enregistrés')
