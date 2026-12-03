"""The bodies of the robot models (bodies.json), and the scenes that use them.

A robot of robots*.json names its model with "body": "hunter_2". Its entry then gets every
key of that model; the keys written in the entry itself win. Keys that start with "_" are
notes for the people who fill the file, never read here.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BODIES_FILE = ROOT / 'bodies.json'


def load_scene(path):
    """A scene file (robots*.json), each robot completed with the body of its model."""
    scene = json.loads(Path(path).read_text())
    if not BODIES_FILE.exists():
        return scene
    bodies = json.loads(BODIES_FILE.read_text())
    robots = []
    for robot in scene.get('robots', []):
        robots.append(with_body(robot, bodies))
    scene['robots'] = robots
    return scene


def with_body(robot, bodies):
    """`robot` with the keys of the model it names; itself when it names none."""
    name = robot.get('body')
    if name is None:
        return robot
    if name not in bodies:
        raise KeyError(f"robot {robot.get('id')}: no body '{name}' in bodies.json")
    merged = {}
    for key, value in bodies[name].items():
        if key.startswith('_'):
            continue
        merged[key] = value
    merged.update(robot)
    return merged
