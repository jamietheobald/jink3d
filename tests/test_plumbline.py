import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from jink3d import TDframe, Stereography_window


class PlumblineTests(unittest.TestCase):
    def test_rotation_sign_and_handedness(self):
        td = TDframe.__new__(TDframe)
        top = np.array([2., 3., 7.])
        for down in ([0, 0, -1], [0, 0, 2], [1, 2, 3], [-2, 3, -4],
                     [0.0001, 0, -1], [0.001, 0, 1]):
            with self.subTest(down=down):
                rot = td._rotation_from_vector_to_down(down)
                delta = rot @ (top + down) - rot @ top
                np.testing.assert_allclose(delta, [0, 0, -np.linalg.norm(down)], atol=1e-12)
                np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
                np.testing.assert_allclose(np.cross(rot[:, 0], rot[:, 1]), rot[:, 2], atol=1e-12)

    def test_stereo_to_oriented_display(self):
        td = TDframe.__new__(TDframe)
        k = np.array([[700., 0, 320], [0, 710, 240], [0, 0, 1]])
        td.R = Rotation.from_rotvec([0.02, 0.04, -0.03]).as_matrix()
        center = np.array([1., .2, -.1])
        td.T = (-td.R @ center).reshape(3, 1)
        top = np.array([[.5, -.7, 8.], [.2, -.4, 7.]])
        down = np.array([.2, .8, .3])
        world = np.array([top, top + down])
        td.ims = []
        for r, t in [(np.eye(3), np.zeros((3, 1))), (td.R, td.T)]:
            pixels, _ = cv.projectPoints(world.reshape(-1, 3), r, t, k, None)
            data = np.ones((2, 3, 2))
            data[:, :2] = pixels.reshape(2, 2, 2).transpose(0, 2, 1)
            td.ims.append(SimpleNamespace(data=data, mtx=k, dist=np.zeros(5),
                proj=k @ np.column_stack((r, t)), cal_inds=[0],
                image_corners=[data[:, :2, 0]]))

        td.num_markers = 2
        td.got_cal = True
        td.pbrot = Rotation.from_rotvec([.6, -.25, .3]).as_matrix()
        rmap = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        td.data = np.zeros((2, 3, 2))  # Simulate stale endpoints from before marking.
        td.update_data(0)
        np.testing.assert_allclose(td.data[0], td.pbrot @ rmap @ top.T, atol=1e-5)
        td.points = [Mock(), Mock()]
        td.c2, td.nmarkers, td.show_lines = Mock(), Mock(), Mock()
        window = SimpleNamespace(td=td, frame_slider=Mock(), console_write=Mock(),
                                 set_calibration_indicator=Mock(), change_frame=td.set_frame)
        window.frame_slider.value.return_value = 0
        Stereography_window.get_plumbline(window)
        report = window.console_write.call_args.args[0]
        self.assertIn('frames used: 2', report)
        self.assertIn('marker 2 z minus marker 1 z: -', report)
        expected = np.tile([0, 0, -np.linalg.norm(down)], (2, 1))
        np.testing.assert_allclose((td.data[1] - td.data[0]).T, expected, atol=1e-5)
        np.testing.assert_allclose(td.c2.setData.call_args.kwargs['pos'],
                                   td.pbrot @ rmap @ center)
        np.testing.assert_allclose(td.nmarkers.setData.call_args.kwargs['pos'],
                                   td.data[:, :, 0], atol=1e-5)
        for i, point in enumerate(td.points):
            np.testing.assert_allclose(point.setData.call_args.kwargs['pos'][0], td.data[i, :, 0])
        first = td.pbrot.copy()
        td.get_plumbline()
        np.testing.assert_allclose(first, td.pbrot, atol=1e-12)
        for im in td.ims:
            im.data = im.data[::-1].copy()
        td.get_plumbline()
        # Original physical bottom now has identity 1 and lies above original top.
        np.testing.assert_allclose(td.pbrot @ rmap @ down, -expected[0], atol=1e-5)


    def test_saved_rotation_is_restored_without_composing_again(self):
        rotation = Rotation.from_rotvec([.4, -.2, .1]).as_matrix()
        td = SimpleNamespace(pbrot=rotation.copy(), got_pb=True, got_cal=True,
                             set_camera_markers=Mock())
        window = SimpleNamespace(td=td, fns=['left.avi'], ims=[SimpleNamespace(fn='left.avi')],
                                 set_calibration_indicator=Mock(), console_write=Mock(),
                                 rebuild_3d=Mock())
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / 'orientation.npy')
            dialog = 'jink3d.QtWidgets.QFileDialog'
            with patch(dialog + '.getSaveFileName', return_value=(path, '')):
                Stereography_window.save_plumbline(window)
            td.pbrot = rotation.T.copy()
            with patch(dialog + '.getOpenFileName', return_value=(path, '')):
                Stereography_window.load_plumbline(window)
        np.testing.assert_array_equal(td.pbrot, rotation)
        td.set_camera_markers.assert_called_once()
        window.rebuild_3d.assert_called_once()
