"""Bounded online adaptation of stage.pdf, including its §6 history horizon."""
from collections import OrderedDict, deque
import time
import numpy as np
from perception.stage.ground import ground_mask
from perception.stage.motion import depth_image, visibility_votes

VOXEL_M = 0.1
MAX_VOXELS = 60000
HISTORY_FRAMES = 12
MIN_VOTES = 3


def representatives(points):
    keys, inverse = np.unique(np.floor(points / VOXEL_M).astype(np.int64),
                              axis=0, return_inverse=True)
    sums = np.zeros((len(keys), 3))
    np.add.at(sums, inverse, points)
    counts = np.bincount(inverse)
    centroids = sums / counts[:, None]
    distances = np.sum((points-centroids[inverse])**2, axis=1)
    order = np.lexsort((distances, inverse))
    first = np.r_[True, inverse[order][1:] != inverse[order][:-1]]
    indices = order[first]
    return keys, indices


def classify(record, threshold):
    if record['ground']:
        return 1
    votes = np.asarray(record['votes'])
    informative = np.count_nonzero(votes.sum(axis=1))
    if informative < MIN_VOTES:
        return 0
    dynamic, static = votes.sum(axis=0)
    if dynamic + static <= 0:
        return 0
    return 3 if dynamic / (dynamic + static) > threshold else 2


class StagePipeline:
    def __init__(self, config):
        self.config = config
        self.frame_count = 0
        self.records = OrderedDict()
        self.history = deque(maxlen=HISTORY_FRAMES-1)

    def process(self, points, sensor_points, rotation, origin):
        started = time.monotonic()
        self.frame_count += 1
        ground = ground_mask(points, origin,
            passes=self.config.get('ground_passes', 5),
            repetitions=self.config.get('ground_repetitions', 5),
            angle_deg=self.config.get('ground_angle_deg', 5))
        depth = depth_image(sensor_points)
        frame = (depth, rotation, origin)
        self.vote_existing(frame)
        self.insert(points, ground, frame)
        self.history.append(frame)
        threshold = self.config.get('dynamic_ratio', 0.25)
        labels = {key: classify(record, threshold) for key, record in self.records.items()}
        scan_labels = []
        for point, is_ground in zip(points, ground):
            key = tuple(np.floor(point / VOXEL_M).astype(np.int64))
            scan_labels.append(1 if is_ground else labels.get(key, 0))
        map_labels = list(labels.values())
        counts = np.bincount(map_labels, minlength=4).tolist()
        return dict(points=np.round(points, 3).tolist(), points_labels=scan_labels,
            map=[np.round(r['point'], 3).tolist() for r in self.records.values()],
            map_labels=map_labels, ground=dict(method='stage_report',
                angle_deg=self.config.get('ground_angle_deg', 5), support=int(ground.sum())),
            detection=dict(method='stage_report_online', counts=counts,
                history_frames=min(self.frame_count, HISTORY_FRAMES), min_votes=MIN_VOTES,
                dynamic_ratio=threshold, processing_ms=round((time.monotonic()-started)*1000)))

    def vote_existing(self, frame):
        keys = [key for key, record in self.records.items() if not record['ground']]
        if not keys:
            return
        points = np.asarray([self.records[key]['point'] for key in keys])
        votes = visibility_votes(points, *frame)
        for key, vote in zip(keys, votes):
            self.records[key]['votes'].append(vote)
        # Ground records also age out old evidence if their ground label changes.
        for record in self.records.values():
            if record['ground']:
                record['votes'].append(np.zeros(2))

    def insert(self, points, ground, frame):
        keys, indices = representatives(points)
        new_indices = [i for key, i in zip(keys, indices) if tuple(key) not in self.records]
        prior_votes = {}
        if new_indices:
            batch = points[new_indices]
            history = [*self.history, frame]
            votes = np.asarray([visibility_votes(batch, *past) for past in history])
            prior_votes = {index: votes[:, j] for j, index in enumerate(new_indices)}
        for key, index in zip(keys, indices):
            key = tuple(key)
            if key not in self.records:
                self.records[key] = dict(point=points[index], ground=bool(ground[index]),
                    votes=deque(prior_votes[index], maxlen=HISTORY_FRAMES))
            else:
                record = self.records[key]
                # Preserve the physical point receiving votes; update only its
                # ground classification. Each new voxel uses its scan centroid.
                record['ground'] = bool(ground[index])
                self.records.move_to_end(key)
        while len(self.records) > MAX_VOXELS:
            self.records.popitem(last=False)
