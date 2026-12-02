import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from scipy.spatial.transform import Rotation

from wand_calibration import calibrate, camera_matrix, observations


class WandTests(unittest.TestCase):
    def rig(self, noise=0, distorted=False, weak=False):
        rng = np.random.default_rng(42)
        self.ks = [camera_matrix(860, 493, 393), camera_matrix(915, 510, 405)]
        self.ds = [np.array([[-.12, .03, .001, -.002, 0]]) if distorted else np.zeros((1, 5))
                   for _ in range(2)]
        self.rvec = np.array([.04, .14, -.03])
        self.t = np.array([-360., 20., 10.])
        a = rng.uniform([-370, -300, 1350], [370, 300, 2600], (110, 3))
        direction = rng.normal(size=a.shape)
        if weak:
            direction[:, 0] += 20
        b = a + 180*direction/np.linalg.norm(direction, axis=1)[:, None]
        xyz = np.stack((a, b), axis=1)
        obs = [cv.projectPoints(xyz.reshape(-1, 3), rv, t, k, d)[0].reshape(-1, 2, 2)
               for rv, t, k, d in zip([np.zeros(3), self.rvec], [np.zeros(3), self.t], self.ks, self.ds)]
        obs = np.stack(obs, axis=1)
        return obs + rng.normal(scale=noise, size=obs.shape)

    def solve(self, obs, fixed=False):
        return calibrate(obs, np.arange(len(obs)), [(1000, 800)]*2, 180,
                         list(zip(self.ks, self.ds)) if fixed else None)

    def check_geometry(self, result, tol):
        rotation = Rotation.from_matrix(result.rotation @ cv.Rodrigues(self.rvec)[0].T).magnitude()
        translation = np.linalg.norm(result.translation.ravel()-self.t)
        focal = max(abs(k[0, 0]-true[0, 0]) for k, true in zip(result.matrices, self.ks))
        principal = max(np.linalg.norm(k[:2, 2]-true[:2, 2]) for k, true in zip(result.matrices, self.ks))
        length_mae = np.mean(abs(result.validation_lengths-180))
        values = [result.rms, rotation, translation, focal, principal, length_mae]
        self.assertTrue(np.all(np.array(values)<tol), values)
        self.assertEqual(len(result.validation_lengths), 22)

    def test_exact(self):
        self.check_geometry(self.solve(self.rig()), [1e-5, 1e-6, .001, .001, .001, .001])

    def test_noisy(self):
        self.check_geometry(self.solve(self.rig(.3)), [.5, .035, 7.2, 35, 25, 4.5])

    def test_fixed(self):
        result = self.solve(self.rig(.3, True), True)
        self.check_geometry(result, [.5, .004, 3.6, 1e-9, 1e-9, 4.5])
        np.testing.assert_array_equal(result.distortions, self.ds)

    def test_weak_direction(self):
        result = self.solve(self.rig(.1, weak=True), True)
        self.assertIn('little variation', result.report)

    def test_swapped(self):
        obs = self.rig(.25)
        swaps = [2, 7, 13]
        obs[swaps, 1] = obs[swaps, 1, ::-1]
        result = self.solve(obs, True)
        self.assertTrue(set(swaps).issubset(result.rejected))

    def test_holdout_is_independent(self):
        obs = self.rig()
        reference = self.solve(obs, True)
        hold = np.linspace(0, len(obs)-1, len(obs)//5, dtype=int)
        obs[hold, 1, 1, 0] += 15
        changed = self.solve(obs, True)
        np.testing.assert_allclose(reference.translation, changed.translation, atol=1e-9)
        self.assertIn('Large held-out', changed.report)

    def test_small_sample(self):
        obs = self.rig()
        with self.assertRaisesRegex(ValueError, 'at least 10'):
            self.solve(obs[:9])
        result = self.solve(obs[:19], True)
        self.assertIn('validation unavailable', result.report)
        self.assertIn('Fewer than 20', result.report)

    def test_observations(self):
        images = [SimpleNamespace(data=np.ones((2, 3, 40)), w=100, h=100) for _ in range(2)]
        images[0].data[0, 2, 3] = 0
        images[1].data[1, 1, 4] = np.nan
        xy, ids, lines = observations(images, [0, 1], 0)
        self.assertEqual(set(ids), set(range(40))-{3, 4})
        self.assertTrue(np.isnan(xy[3, 0, 0]).all())
        self.assertIn('Frames with incomplete camera correspondence: 2', lines)
        _, subset, _ = observations(images, [0, 1], 8)
        np.testing.assert_array_equal(subset, ids[np.linspace(0, 37, 8, dtype=int)])
