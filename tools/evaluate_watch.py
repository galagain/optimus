"""Play the camp demo without a browser and measure the watch against the truth.

    python3 -m tools.evaluate_watch [seconds]

Starts the three robots of robots.camp.json in this process, lets them make
their rounds, and compares twice a second what the watch reports with who
really walks in the forest (the simulated world knows). Prints the progress of
the rounds, then per person: how long it was in sight of a robot, how long it
was followed, and as what; and the contacts that were nobody.
"""
import json
import math
import sys
import time
import numpy as np
import project
from exploration.explore import Explorer
from surveillance.watch import Watch
from viewer import server
from viewer.stream_worker import calculate_ground, ground_pool

SIGHT_M = 12.0       # a person this close to a robot should be followed


def main(seconds):
    config = json.loads((project.ROOT/'robots.camp.json').read_text())
    pool = ground_pool(config.get('ground_workers', 3))
    for future in [pool.submit(calculate_ground, np.empty((0, 3)), np.zeros(3), {}) for _ in range(3)]:
        future.result()
    workers, sources = server.connect(config['robots'], pool)
    explorer = Explorer(workers, config.get('exploration'))
    watch = Watch(workers, config['surveillance'])
    world = sources[0].world
    people = {}          # name -> seconds in sight, seconds followed, seconds under each kind
    ghosts = {}          # contact id -> (kind, seconds) of contacts that matched nobody
    started, step = time.monotonic(), 0.5
    try:
        while time.monotonic()-started < seconds:
            time.sleep(step)
            elapsed = time.monotonic()-started
            truth = world.people()
            poses = [w.pose for w in workers.values() if w.pose]
            contacts = [c for c in watch.status()['contacts'] if not c['lost_s']]
            used = set()
            for index, (name, role, x, y) in enumerate(truth):
                name = name or f'Étranger {index}'
                entry = people.setdefault(name, dict(role=role, sight=0.0, followed=0.0, ami=0.0, ennemi=0.0, inconnu=0.0))
                near = [c for c in contacts if math.hypot(c['x']-x, c['y']-y) < 2.5]
                used.update(c['id'] for c in near)
                if any(math.hypot(px-x, py-y) < SIGHT_M for px, py, *_ in poses):
                    entry['sight'] += step
                    if near:
                        entry['followed'] += step
                if near:
                    entry[near[0]['kind']] += step
            for contact in contacts:
                if contact['id'] not in used:
                    robot = min(math.hypot(px-contact['x'], py-contact['y']) for px, py, *_ in poses)
                    person = min(math.hypot(x-contact['x'], y-contact['y']) for _, _, x, y in truth)
                    note = (f"({contact['x']:.0f}, {contact['y']:.0f}), {contact['size']} m, {contact['speed']} m/s, "
                            f"robot le plus proche à {robot:.1f} m, personne à {person:.1f} m")
                    ghosts[contact['id']] = (contact['kind'], ghosts.get(contact['id'], (0, 0.0))[1]+step, note)
            if int(elapsed/step) % 30 == 0:
                status = explorer.status()
                tasks = ', '.join(f"{name.split('-')[-1]} {task['text']}" for name, task in status['robots'].items())
                late = max(w.status()['detection']['latency_ms'] for w in workers.values())
                print(f"{elapsed:5.0f} s · {status['explored_m2']} m² · {len(status['zones'])} zones · {tasks} · "
                      f"{len(contacts)} contacts · retard {late:.0f} ms", flush=True)
    finally:
        explorer.close()
        watch.close()
        for worker in workers.values():
            worker.stop()
        for source in sources:
            source.close()
        world.close()
        pool.shutdown(wait=False, cancel_futures=True)
    print('\nPersonne           rôle     en vue  suivie  → ami  ennemi  inconnu  (secondes)')
    for name, e in people.items():
        print(f"{name:18} {e['role']:8} {e['sight']:6.0f} {e['followed']:7.0f} {e['ami']:6.0f} {e['ennemi']:7.0f} {e['inconnu']:8.0f}")
    false = {k: v for k, v in ghosts.items() if v[1] >= 1.0}
    print(f"\nContacts qui n'étaient personne (≥ 1 s) : {len(false)}"
          + ''.join(f"\n  n° {k} : {kind}, {total:.0f} s — {note}" for k, (kind, total, note) in false.items()))


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 180.0)
