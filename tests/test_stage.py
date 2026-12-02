"""Synthetic checks of the report equations and online adaptation."""
import unittest
import numpy as np
from perception.stage.ground import normal_candidates, ground_mask
from perception.stage.motion import depth_image, visibility_votes, WIDTH, HEIGHT
from perception.stage.pipeline import StagePipeline, classify, representatives
from collections import deque


class StageTests(unittest.TestCase):
    def votes(self, points, observation):
        return visibility_votes(np.asarray(points, dtype=float), observation, np.eye(3), np.zeros(3))

    def test_visibility_abcd(self):
        image = depth_image(np.array([[10., 0, 0]]))
        points = [[10, 0, 0], [12, 0, 0], [8, 0, 0], [0, 8, 0]]
        np.testing.assert_array_equal(self.votes(points, image), [[0, 1], [0, 0], [1, 0], [0, 0]])

    def test_no_return_is_not_free_space(self):
        image = depth_image(np.empty((0, 3)))
        np.testing.assert_array_equal(self.votes([[8, 0, 0]], image), [[0, 0]])

    def test_neighbor_static_precedence_and_depth_filter(self):
        image = np.full((HEIGHT, WIDTH), np.inf)
        image[90, 0] = 10.6
        image[90, 1] = 10.0
        np.testing.assert_array_equal(self.votes([[10, 0, 0]], image), [[0, 1]])
        image[90, 0] = 12.0
        # A neighbor 2 m away belongs to another depth surface; it cannot vote A.
        np.testing.assert_array_equal(self.votes([[10, 0, 0]], image), [[1, 0]])

    def test_static_vote_beyond_ten_metres_is_weighted(self):
        image = np.full((HEIGHT, WIDTH), np.inf)
        image[90, 0] = 10.6
        image[90, 1] = 9.7
        # At 10.2 m one neighbor is A; static wins.
        np.testing.assert_allclose(self.votes([[10.2, 0, 0]], image), [[0, (80-10.2)/70]])

    def test_azimuth_seam(self):
        image = np.full((HEIGHT, WIDTH), np.inf)
        image[90, 0] = 10.6
        image[90, WIDTH-1] = 10
        np.testing.assert_array_equal(self.votes([[10, 0, 0]], image), [[0, 1]])

    def test_weight_and_range(self):
        image = depth_image(np.array([[60., 0, 0]]))
        result = self.votes([[45, 0, 0], [80, 0, 0]], image)
        np.testing.assert_allclose(result, [[0.5, 0], [0, 0]])

    def test_sensor_motion_compensation(self):
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
        origin = np.array([3, -5, 2.])
        sensor = np.array([[10., 0, 0]])
        world = sensor @ rotation.T + origin
        np.testing.assert_array_equal(visibility_votes(world, depth_image(sensor), rotation, origin), [[0, 1]])

    def test_normals_floor_wall(self):
        x,y=np.meshgrid(np.linspace(-4,4,30),np.linspace(-4,4,30))
        floor=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,-1.)))
        wall=np.column_stack((np.full(x.size,7.),y.ravel(),x.ravel()))
        mask=normal_candidates(np.vstack((floor,wall)))
        self.assertGreater(mask[:len(floor)].mean(),.98)
        self.assertLess(mask[len(floor):].mean(),.02)

    def test_crossed_angular_ground_and_roof(self):
        theta,rho=np.meshgrid(np.deg2rad(np.arange(.5,360,1)),np.linspace(1,12,30))
        floor=np.column_stack(((rho*np.cos(theta)).ravel(),(rho*np.sin(theta)).ravel(),np.full(rho.size,-1.)))
        mask=ground_mask(floor,np.zeros(3))
        self.assertGreater(mask.mean(),.95)
        # A raised horizontal roof must not pass merely because its normal is vertical.
        elevated=floor.copy()
        region=(elevated[:,0]>3)&(elevated[:,0]<6)&(np.abs(elevated[:,1])<2)
        elevated[region,2]=.5
        mask=ground_mask(elevated,np.zeros(3))
        self.assertLess(mask[region].mean(),.25)
        self.assertGreater(mask[~region].mean(),.75)

    def test_minimum_evidence_and_ratio(self):
        record=dict(ground=False,votes=deque([[1,0],[1,0]]))
        self.assertEqual(classify(record,.25),0)
        record['votes'].append([0,1])
        self.assertEqual(classify(record,.25),3)
        record['ground']=True
        self.assertEqual(classify(record,.25),1)

    def test_voxel_representative_is_real_nearest_centroid(self):
        points=np.array([[.01,0,0],[.02,0,0],[.09,0,0]])
        keys,indices=representatives(points)
        self.assertEqual(indices.tolist(),[1])

    def test_online_object_disappears_and_occlusion(self):
        pipeline=StagePipeline({})
        near=np.array([[5.,0,0]])
        far=np.array([[10.,0,0]])
        for _ in range(3):
            result=pipeline.process(near,near,np.eye(3),np.zeros(3))
        self.assertEqual(result['points_labels'],[2])
        for _ in range(4):
            result=pipeline.process(far,far,np.eye(3),np.zeros(3))
        labels=dict(zip(map(tuple,result['map']),result['map_labels']))
        self.assertEqual(labels[(5.,0.,0.)],3)
        self.assertEqual(labels[(10.,0.,0.)],2)
        # An occluder closer than a static map point adds neither dynamic nor static evidence.
        record=pipeline.records[(100,0,0)]
        before=sum(v[0] for v in record['votes'])
        pipeline.process(near,near,np.eye(3),np.zeros(3))
        self.assertEqual(sum(v[0] for v in record['votes']),before)


if __name__ == '__main__':
    unittest.main()
