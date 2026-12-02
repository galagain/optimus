"""Measure ground and motion detection on labelled synthetic sequences.

    python3 -m tools.evaluate_detection [sequences.pkl] [--all]
    python3 -m tools.evaluate_detection --replay capture.pkl   (from tools.capture_scans)

Ground: precision / recall of the ground mask, per scan, against exact labels.
Motion: the final map (what the viewer shows) and the live scan labels, against
the moving objects of the scene; false alarms are split by what they really are.
"""
import math
import pickle
import sys
import time
import numpy as np
from perception.native_backend import SpatialCache
from perception.objects import Tracker, clusters
from sources import synthetic_lidar as L
from viewer.stream_worker import calculate_ground


def world(frame):
    _, sensor, rotation, origin, labels = frame
    return sensor @ rotation.T + origin


def ground_scores(frames, config):
    hit = found = truth = 0
    elapsed = 0.0
    masks = []
    for frame in frames:
        points = world(frame)
        mask, ms = calculate_ground(points, frame[3], config)
        elapsed += ms
        real = frame[4] == L.GROUND
        hit += int((mask & real).sum()); found += int(mask.sum()); truth += int(real.sum())
        masks.append(mask)
    precision, recall = hit/max(found, 1), hit/max(truth, 1)
    return dict(precision=precision, recall=recall, f1=2*precision*recall/max(precision+recall, 1e-9),
                ms=elapsed/len(frames)), masks


def motion_scores(frames, masks, config, warmup=15):
    cache = SpatialCache(config)
    tracker = Tracker(config)
    first_truth = {}          # map point -> true label of the return that created it
    live = np.zeros((4, 2), dtype=np.int64)   # true label × (not dynamic, dynamic), live scan
    ground = np.zeros(3, dtype=np.int64)      # final ground: hit, found, truth
    tracks = np.zeros(3, dtype=np.int64)      # moving objects: hit, shown, real
    for index, (frame, mask) in enumerate(zip(frames, masks)):
        stamp, sensor, rotation, origin, truth = frame
        points = world(frame)
        labels, _ = cache.update(points, sensor, mask, rotation, origin, stamp)
        real = truth == L.GROUND
        ground += [int(((labels == 1) & real).sum()), int((labels == 1).sum()), int(real.sum())]
        objects = [o for o in tracker.step(points, labels, stamp, cache.ground_at) if o['moving']]
        if index >= warmup:
            movers = [c[1] for c in clusters(points[truth == L.MOVING])]
            matched = set()
            for item in objects:
                near = [k for k, c in enumerate(movers) if math.hypot(c[0]-item['x'], c[1]-item['y']) < 1.5]
                if near:
                    matched.add(near[0])
            tracks += [len(matched), len(objects), len(movers)]
        for key, value in zip(map(tuple, points.astype(np.float32)), truth):
            first_truth.setdefault(key, value)
        np.add.at(live, (truth, (labels == 3).astype(int)), 1)
    data, _ = cache.snapshot()
    cache.close()
    table = np.zeros((4, 2), dtype=np.int64)
    for point in data:
        truth = first_truth.get(tuple(point[:3]))
        if truth is not None:
            table[truth, int(point[3] == 3)] += 1

    def summary(counts):
        hit, missed = counts[L.MOVING, 1], counts[L.MOVING, 0]
        false = counts[:, 1].sum()-hit
        return dict(recall=hit/max(hit+missed, 1), precision=hit/max(hit+false, 1),
                    false_ground=int(counts[L.GROUND, 1]), false_static=int(counts[L.STATIC, 1]),
                    false_foliage=int(counts[L.FOLIAGE, 1]), moving=int(hit+missed))
    final = dict(precision=ground[0]/max(ground[1], 1), recall=ground[0]/max(ground[2], 1))
    final['f1'] = 2*final['precision']*final['recall']/max(final['precision']+final['recall'], 1e-9)
    objects = dict(recall=tracks[0]/max(tracks[2], 1), precision=min(1, tracks[0]/max(tracks[1], 1)),
                   shown=int(tracks[1]), real=int(tracks[2]))
    return summary(table), summary(live), final, objects


def report(sequences, variants):
    for name, frames in sequences.items():
        print(f'\n== {name} ({len(frames)} scans)')
        for title, config in variants:
            ground, masks = ground_scores(frames, config)
            map_score, live_score, final, objects = motion_scores(frames, masks, config)
            print(f'  {title}')
            print(f'    sol        précision {ground["precision"]:.3f}  rappel {ground["recall"]:.3f}'
                  f'  F1 {ground["f1"]:.3f}  {ground["ms"]:.0f} ms/scan')
            print(f'    sol final  précision {final["precision"]:.3f}  rappel {final["recall"]:.3f}'
                  f'  F1 {final["f1"]:.3f}  (après carte d’élévation)')
            for label, score in (('carte', map_score), ('direct', live_score)):
                print(f'    dyn {label:7s}précision {score["precision"]:.3f}  rappel {score["recall"]:.3f}'
                      f'  faux: sol {score["false_ground"]}, statique {score["false_static"]},'
                      f' feuillage {score["false_foliage"]}  (mobiles: {score["moving"]})')
            print(f'    objets     précision {objects["precision"]:.3f}  rappel {objects["recall"]:.3f}'
                  f'  ({objects["shown"]} affichés, {objects["real"]} réels, scan par scan)')


def replay(frames, variants):
    """Recorded robot scans, without labels: shares of each class and cost per scan."""
    print(f'\n== enregistrement réel ({len(frames)} scans, {frames[-1][0]-frames[0][0]:.1f} s capteur)')
    for title, config in variants:
        cache = SpatialCache(config)
        ground_share, live_dynamic, ground_ms, cache_ms = [], [], 0.0, 0.0
        for stamp, sensor, rotation, origin in frames:
            points = sensor @ rotation.T + origin
            mask, ms = calculate_ground(points, origin, config)
            labels, metrics = cache.update(points, sensor, mask, rotation, origin, stamp)
            ground_ms += ms; cache_ms += metrics['cache_ms']
            ground_share.append(mask.mean()); live_dynamic.append((labels == 3).mean())
        _, counts = cache.snapshot()
        cache.close()
        total = max(sum(counts), 1)
        print(f'  {title}')
        print(f'    sol {np.mean(ground_share):.1%} des points du scan · dynamique {np.mean(live_dynamic[len(frames)//2:]):.2%}'
              f' du scan · carte : {counts[3]} dynamiques sur {total} ({counts[3]/total:.2%})'
              f' · {ground_ms/len(frames):.0f} + {cache_ms/len(frames):.0f} ms/scan')


VARIANTS = [
    ('nouveau (terrain + carte d’élévation + suivi)', dict(ground_method='terrain', dynamic_ratio=0.25)),
    ('terrain sans carte d’élévation', dict(ground_method='terrain', dynamic_ratio=0.25, ground_refine=False)),
]
LEGACY = [
    ('rapport de stage (5°, ratio 0,25)', dict(ground_method='stage', ground_angle_deg=5, dynamic_ratio=0.25, motion_filter=False)),
    ('rapport, réglage simulation (15°, ratio 0,5)', dict(ground_method='stage', ground_angle_deg=15, dynamic_ratio=0.5, motion_filter=False)),
    ('robuste (terrain + filtre de scintillement)', dict(ground_method='terrain', dynamic_ratio=0.25)),
]

if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--replay':
        replay(pickle.load(open(sys.argv[2], 'rb')), LEGACY[-1:]+VARIANTS)
        sys.exit()
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if args:
        sys.argv[1:2] = args[:1]
        sequences = pickle.load(open(sys.argv[1], 'rb'))
    else:
        started = time.monotonic()
        sequences = L.scenes()
        print(f'Séquences synthétiques générées en {time.monotonic()-started:.0f} s')
    report(sequences, LEGACY+VARIANTS if '--all' in sys.argv else VARIANTS)
