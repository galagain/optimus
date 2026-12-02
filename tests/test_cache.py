import unittest
import numpy as np
from perception.native_backend import SpatialCache
from perception.stage.ground import angular_vote
from tests import reference


class CacheTests(unittest.TestCase):
    # A 30-scan window, as in the first live version; time does not limit it here.
    # The report's votes alone: the flicker and neighbourhood filters have their own tests.
    CONFIG=dict(history_max_scans=30,history_seconds=1e6,motion_filter=False)

    def setUp(self):
        self.cache=SpatialCache(self.CONFIG)

    def tearDown(self):
        self.cache.close()

    def feed(self, points, ground=None, origin=None, rotation=None, stamp=None):
        points=np.asarray(points,dtype=np.float64).reshape(-1,3)
        origin=np.zeros(3) if origin is None else origin
        rotation=np.eye(3) if rotation is None else rotation
        ground=np.zeros(len(points),dtype=bool) if ground is None else ground
        sensor=(points-origin) @ rotation
        return self.cache.update(points,sensor,ground,rotation,origin,stamp)

    def labels(self):
        data,counts=self.cache.snapshot()
        return {tuple(p[:3]):int(p[3]) for p in data},counts

    def test_static_disappearance_occlusion(self):
        for _ in range(3):self.feed([[5,0,0]])
        self.assertEqual(self.labels()[0][(5,0,0)],2)
        for _ in range(4):self.feed([[10,0,0]])
        labels,_=self.labels()
        self.assertEqual(labels[(5,0,0)],3)
        self.assertEqual(labels[(10,0,0)],2)
        for _ in range(3):self.feed([[5,0,0]])
        self.assertEqual(self.labels()[0][(10,0,0)],2)

    def test_missing_return_not_dynamic(self):
        for _ in range(3):self.feed([[5,0,0]])
        for _ in range(4):self.feed([])
        self.assertEqual(self.labels()[0][(5,0,0)],2)
        for _ in range(30):self.feed([])
        # Outside the window the map keeps the last decision it reached.
        self.assertEqual(self.labels()[0][(5,0,0)],2)

    def test_unlatched_labels_expire_with_the_window(self):
        self.cache.close()
        self.cache=SpatialCache(dict(self.CONFIG,latch_labels=False))
        for _ in range(3):self.feed([[5,0,0]])
        self.assertEqual(self.labels()[0][(5,0,0)],2)
        for _ in range(30):self.feed([])
        self.assertEqual(self.labels()[0][(5,0,0)],0)

    def test_dynamic_decision_survives_the_window(self):
        for _ in range(3):self.feed([[5,0,0]])
        for _ in range(4):self.feed([[10,0,0]])
        self.assertEqual(self.labels()[0][(5,0,0)],3)
        for _ in range(40):self.feed([[10,0,0]])
        labels,_=self.labels()
        self.assertEqual(labels[(5,0,0)],3)
        self.assertEqual(labels[(10,0,0)],2)

    def test_window_is_bounded_in_seconds(self):
        self.cache.close()
        self.cache=SpatialCache(dict(history_seconds=10,history_max_scans=120))
        for index in range(60):
            _,metrics=self.feed([[10,0,0]],stamp=100+index*.5)
        # 0.5 s between scans: only the last 10 s (21 scans) are compared.
        self.assertEqual(metrics['window_scans'],21)
        self.assertEqual(metrics['window_s'],10.0)

    def test_window_is_bounded_in_scans(self):
        self.cache.close()
        self.cache=SpatialCache(dict(history_seconds=10,history_max_scans=20))
        for index in range(60):
            _,metrics=self.feed([[10,0,0]],stamp=100+index*.05)
        self.assertEqual(metrics['window_scans'],20)

    def test_old_scans_do_not_vote_on_new_points(self):
        self.cache.close()
        self.cache=SpatialCache(dict(history_seconds=2,history_max_scans=120))
        # A wall seen far behind an empty place, long ago…
        for index in range(5):self.feed([[10,0,0]],stamp=index*.1)
        # …must not count against an object that appears there 60 s later.
        for index in range(3):self.feed([[5,0,0]],stamp=60+index*.1)
        self.assertEqual(self.labels()[0][(5,0,0)],2)

    def test_all_scan_points_are_labeled(self):
        points=np.array([[5.,0,0],[5.01,0,0],[5.02,0,0]])
        labels,metrics=self.feed(points)
        self.assertEqual(len(labels),3)
        self.assertEqual(metrics['map_points'],1)

    def test_no_sixty_thousand_cap(self):
        points=np.column_stack((np.arange(70000)*.06,np.zeros(70000),np.zeros(70000)))
        labels,metrics=self.feed(points,np.ones(70000,dtype=bool))
        self.assertEqual(len(labels),70000)
        self.assertEqual(metrics['map_points'],70000)
        self.assertEqual(len(self.cache.snapshot()[0]),70000)

    def test_distant_tiles_not_used_for_prediction(self):
        self.feed([[500,0,0],[510,0,0]])
        _,metrics=self.feed([[5,0,0]])
        self.assertEqual(metrics['map_points'],3)
        self.assertEqual(metrics['evaluated_points'],0)
        self.assertEqual(metrics['active_tiles'],0)
        self.assertEqual(metrics['total_tiles'],3)

    def test_ego_motion_compensation(self):
        rotation=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
        origin=np.array([3.,-5,2])
        point=np.array([[10.,0,0]]) @ rotation.T+origin
        for _ in range(3):self.feed(point,origin=origin,rotation=rotation)
        self.assertEqual(self.labels()[0][tuple(point[0])],2)

    def test_ground_exempt_from_dynamic_votes(self):
        for _ in range(5):self.feed([[5,0,0]],np.array([True]))
        for _ in range(5):self.feed([[10,0,0]])
        self.assertEqual(self.labels()[0][(5,0,0)],1)

    def test_ground_and_object_share_prediction_cell(self):
        for _ in range(3):
            labels,_=self.feed([[5,0,0],[5.06,0,.01]],np.array([True,False]))
        self.assertEqual(labels.tolist(),[1,2])

    def test_cold_map_is_not_in_active_cache(self):
        geometry=np.array([[5.,0,0,2],[5.3,0,0,3]],dtype=np.float32)
        self.cache.restore(geometry)
        _,metrics=self.feed([[10,0,0]])
        self.assertEqual(metrics['map_points'],3)
        self.assertEqual(metrics['evaluated_points'],0)
        self.assertEqual(self.labels()[0][(5.,0,0)],0)

    def test_active_cells_expire(self):
        self.feed([[5,0,0]])
        for _ in range(31):
            _,metrics=self.feed([[10,0,0]])
        self.assertEqual(metrics['evaluated_points'],1)

    def filtered(self):
        self.cache.close()
        self.cache=SpatialCache(dict(history_max_scans=60,history_seconds=1e6))

    BODY=[[5,0,0],[5,0,.2],[5,0,.4],[5,.2,.2]]   # four adjacent 20 cm cells
    WALL=[[10,0,0],[10,0,.4],[10,0,.8],[10,.4,.4]]

    def test_object_that_leaves_is_dynamic_as_a_whole(self):
        self.filtered()
        for _ in range(4):self.feed(self.BODY)
        for _ in range(6):self.feed(self.WALL)
        labels,_=self.labels()
        self.assertEqual([labels[tuple(map(np.float32,p))] for p in self.BODY],[3,3,3,3])
        self.assertEqual([labels[tuple(map(np.float32,p))] for p in self.WALL],[2,2,2,2])

    def test_isolated_dynamic_cell_is_rejected(self):
        self.filtered()
        for _ in range(4):self.feed([[5,0,0]])
        for _ in range(6):self.feed([[10,0,0]])
        self.assertEqual(self.labels()[0][(5,0,0)],2)

    def test_flickering_evidence_is_not_motion(self):
        # Leaves: hit one scan, crossed the next. The votes alone call it dynamic.
        for cache in (SpatialCache(self.CONFIG),SpatialCache(dict(history_max_scans=60,history_seconds=1e6))):
            self.cache.close();self.cache=cache
            for index in range(40):self.feed(self.BODY if index%2 else self.WALL)
            labels,_=self.labels()
            result={labels[tuple(map(np.float32,p))] for p in self.BODY}
            self.assertEqual(result,{2} if cache.filter else {3})

    def test_ground_flag_needs_repeated_evidence(self):
        # The elevation prior would put this lone point back on the terrain it lies on:
        # this test is about the per-sample hysteresis alone.
        self.cache.close();self.cache=SpatialCache(dict(self.CONFIG,ground_refine=False))
        point=[[5,0,0]]
        for _ in range(4):self.feed(point,np.array([True]))
        self.assertEqual(self.feed(point,np.array([False]))[0].tolist(),[1])  # one odd scan
        for _ in range(4):labels,_=self.feed(point,np.array([False]))
        self.assertNotEqual(labels.tolist(),[1])

    def test_native_angular_matches_reference(self):
        points=np.random.default_rng(9).normal(size=(200,3))
        order=np.argsort(points[:,0])
        for seed in range(10):
            expected=reference.angular_vote(points,order,np.random.default_rng(seed))
            actual=angular_vote(points,order,np.random.default_rng(seed))
            np.testing.assert_array_equal(actual,expected)


if __name__=='__main__':unittest.main()
