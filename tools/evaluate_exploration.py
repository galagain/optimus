"""Play a demo without a browser and measure the exploration map against the truth.

    python3 -m tools.evaluate_exploration [seconds] [configuration] [--save folder]

Starts the robots of robots.demo.json (or another demo configuration) in this
process, lets them explore, and compares the traversability map with the simulated
world, which knows where every wall, trunk and parked car stands and that its
terrain is nowhere steep. Printed every 20 s:

- the memory this process holds, what each robot is doing, how far it drove since
  the last line, and how late its LiDAR processing is;
- **false obstacles**: obstacle cells more than 0.6 m from anything that stands
  there, and more than 1.5 m from whatever moves there at that instant (cars,
  pedestrians, the other robots); **false slopes**: steep cells away from every
  object (the terrain of the demos never exceeds a few degrees);
- **free ground lost**: the share of the explored cells where a robot really has
  room to pass (clear of every fixed object by its radius and more) that the map
  does not give as free;
- **fixed objects**: the other way round, what really stands there and the map does
  not show. *Holes*: known cells inside a fixed object that are neither obstacle nor
  slope (a wall with gaps); of which *free*: cells the map would send a robot through;
- **around the robots**: the same figures on what the robots drive on, their own
  view within `local_radius_m` of each of them (exploration/explore.py, local_view).

At the end, where the false obstacles are: on the way of what moves, on the trail
of another robot, on the robot's own trail, elsewhere. With --save, the last map
and these masks are written to the folder as an .npz file, to look at them.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import project
from exploration import explore
from exploration.explore import Explorer
from sources.synthetic_lidar import path_distance
from viewer import server
from viewer.stream_worker import calculate_ground, ground_pool

NEAR_OBJECT_M = 0.6        # an obstacle cell this close to a fixed object is that object
NEAR_MOVER_M = 1.5         # ... and this close to something that moves there now, it is that
STEP_S = 20.0


def fixed_distance(scene, x, y):
    """Distance from each point to the nearest fixed object of the scene (wall,
    building, parked car, trunk, pole): what really stands in the way."""
    best = np.full(np.shape(x), np.inf)
    for bx, by, hx, hy, _ in scene.boxes:
        dx, dy = np.maximum(np.abs(x-bx)-hx, 0), np.maximum(np.abs(y-by)-hy, 0)
        best = np.minimum(best, np.hypot(dx, dy))
    for cx, cy, radius, _ in scene.cylinders:
        best = np.minimum(best, np.maximum(np.hypot(x-cx, y-cy)-radius, 0))
    return best


def judge(grid, scene, movers, config, near=None):
    """Masks of the map cells that are wrong, and the counts that go with them.
    near: [(x, y, radius)]; when given, only the cells within one of these discs count."""
    cls = grid.cls
    ii, jj = np.indices(cls.shape)
    x, y = (jj+grid.x0+.5)*grid.cell, (ii+grid.y0+.5)*grid.cell
    if near is not None:
        close = np.zeros(cls.shape, dtype=bool)
        for nx, ny, radius in near:
            close |= np.hypot(x-nx, y-ny) <= radius
        cls = np.where(close, cls, explore.UNKNOWN)
    fixed = fixed_distance(scene, x, y)
    moving = np.full(cls.shape, np.inf)
    for mx, my, reach in movers:
        moving = np.minimum(moving, np.hypot(x-mx, y-my)-reach)
    obstacle, steep = cls == explore.OBSTACLE, cls == explore.STEEP
    false_obstacle = obstacle & (fixed > NEAR_OBJECT_M) & (moving > NEAR_MOVER_M)
    false_steep = steep & (fixed > NEAR_OBJECT_M)
    known = cls != explore.UNKNOWN
    # Where a robot really has room: clear of every fixed object by its radius, the
    # safety margin and one cell more.
    room = known & (fixed > config['robot_radius_m']+config['safety_m']+grid.cell) & (moving > NEAR_MOVER_M)
    passable = (cls == explore.FREE) | (cls == explore.FRONTIER)
    lost = room & ~passable
    # The other way round: what really stands there and the map does not show. A cell
    # inside a fixed object that is neither obstacle nor slope is a hole in it; one the
    # map gives as free is a place it would send a robot through.
    inside = fixed == 0
    hole = inside & known & ~obstacle & ~steep
    missed = inside & passable
    return dict(x=x, y=y, false_obstacle=false_obstacle, false_steep=false_steep, lost=lost, hole=hole, missed=missed,
                counts=dict(obstacle=int(obstacle.sum()), false_obstacle=int(false_obstacle.sum()),
                            steep=int(steep.sum()), false_steep=int(false_steep.sum()),
                            room=int(room.sum()), lost=int(lost.sum()),
                            hole=int(hole.sum()), missed=int(missed.sum())))


def main(seconds, file, save):
    config = json.loads((project.ROOT/file).read_text())
    pool = ground_pool(config.get('ground_workers', 3))
    for future in [pool.submit(calculate_ground, np.empty((0, 3)), np.zeros(3), {}) for _ in range(3)]:
        future.result()
    workers, sources = server.connect(config['robots'], pool)
    explorer = Explorer(workers, config.get('exploration'))
    explorer.start()
    world = sources[0].world
    scene = world.scene
    settings = explorer.config
    trails = {name: [] for name in workers}       # every position of each robot, for the summary
    doing = {name: {} for name in workers}        # seconds spent under each status
    driven = {name: 0.0 for name in workers}
    started = last = time.monotonic()
    verdict = grid = None
    try:
        while time.monotonic()-started < seconds:
            time.sleep(0.5)
            now = time.monotonic()
            status = explorer.status()
            for name, worker in workers.items():
                pose = worker.pose
                if pose:
                    if trails[name]:
                        driven[name] += math.hypot(pose[0]-trails[name][-1][0], pose[1]-trails[name][-1][1])
                    trails[name].append(pose[:2])
                state = status['robots'].get(name, {}).get('status', '?')
                doing[name][state] = doing[name].get(state, 0.0)+0.5
            if now-last < STEP_S:
                continue
            last = now
            grid = explorer.grid
            if grid is None:
                print(f'{now-started:5.0f} s · pas encore de carte', flush=True)
                continue
            movers = [(x, y, math.hypot(*half)) for x, y, _, half, _, _ in world.bodies(None)]
            verdict = judge(grid, scene, movers, settings)
            c = verdict['counts']
            # What the robots drive on: their own view, around each of them.
            around = [(*worker.pose[:2], settings['local_radius_m']) for worker in workers.values() if worker.pose]
            v = judge(explorer.shown or grid, scene, movers, settings, around)['counts']
            robots = ' · '.join(f"{name.split('-')[-1]} {status['robots'][name]['text'][:26]} (+{driven[name]:.0f} m, "
                                f"retard {workers[name].status()['detection'].get('latency_ms', 0)/1000:.1f} s)"
                                for name in workers if name in status['robots'])
            memory = int(subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True, text=True).stdout or 0)/1024
            print(f"{now-started:5.0f} s · {memory:4.0f} Mo · {status['explored_m2']:5.0f} m² · {len(status['zones'])} zones · "
                  f"faux obstacles {c['false_obstacle']}/{c['obstacle']} · fausses pentes {c['false_steep']}/{c['steep']} · "
                  f"sol libre perdu {100*c['lost']/max(c['room'], 1):.1f} % · objets fixes : {c['hole']} trous dont {c['missed']} libres · "
                  f"autour des robots {v['false_obstacle']}/{v['obstacle']}, "
                  f"{v['false_steep']}/{v['steep']}, {100*v['lost']/max(v['room'], 1):.1f} %, {v['hole']} trous dont {v['missed']} libres · {robots}", flush=True)
            driven = {name: 0.0 for name in workers}
    finally:
        explorer.close()
        for worker in workers.values():
            worker.stop()
        for source in sources:
            source.close()
        world.close()
        pool.shutdown(wait=False, cancel_futures=True)
    print('\nTemps passé par état (s) :')
    for name, states in doing.items():
        print(f"  {name:8}", ', '.join(f'{state} {t:.0f}' for state, t in sorted(states.items(), key=lambda e: -e[1])))
    if verdict is None:
        return
    # Where the false obstacles are.
    wrong = verdict['false_obstacle'] | verdict['false_steep']
    x, y = verdict['x'][wrong], verdict['y'][wrong]
    left = np.ones(len(x), dtype=bool)
    print(f"\nObjets fixes à la fin : {verdict['counts']['hole']} cellules trouées, dont {verdict['counts']['missed']} données libres")
    print(f'\n{len(x)} cellules fausses (obstacle ou pente) à la fin :')
    if len(x):
        on_way = np.zeros(len(x), dtype=bool)
        for patrol in scene.patrols:
            on_way |= np.array([path_distance(patrol.path, px, py) for px, py in zip(x, y)]) < max(patrol.half)+1.0
        print(f'  {int((on_way & left).sum()):5d} sur le trajet de ce qui bouge (voitures, piétons)')
        left &= ~on_way
        for name, trail in trails.items():
            if not trail:
                continue
            points = np.array(trail[::4])
            near = np.array([np.hypot(points[:, 0]-px, points[:, 1]-py).min() for px, py in zip(x, y)]) < 1.0
            print(f'  {int((near & left).sum()):5d} à moins de 1 m de la trace de {name}')
            left &= ~near
        print(f'  {int(left.sum()):5d} ailleurs')
    if save:
        folder = Path(save)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder/'exploration.npz', cls=grid.cls, x0=grid.x0, y0=grid.y0, cell=grid.cell,
                            slope=grid.slope, score=grid.score, terrain=grid.terrain,
                            false_obstacle=verdict['false_obstacle'], false_steep=verdict['false_steep'],
                            lost=verdict['lost'], hole=verdict['hole'], missed=verdict['missed'], **{f'trail_{name}': np.array(trail) for name, trail in trails.items()})
        print(f'carte écrite dans {folder/"exploration.npz"}')


if __name__ == '__main__':
    arguments = [a for a in sys.argv[1:] if not a.startswith('--')]
    folder = sys.argv[sys.argv.index('--save')+1] if '--save' in sys.argv else None
    if folder in arguments:
        arguments.remove(folder)
    main(float(arguments[0]) if arguments else 300.0, arguments[1] if len(arguments) > 1 else 'robots.demo.json', folder)
