from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from jink3d import Imframe, Stereography_window, TDframe, _checkerboard_coverage


class CheckerboardTests(unittest.TestCase):
    def test_partial_detections_and_stereo_summary(self):
        cameras = []
        points = np.mgrid[0:4, 0:3].T.reshape(-1, 1, 2).astype('float32') * 8 + 20
        for _ in range(2):
            im = Imframe.__new__(Imframe)
            im.w, im.h = 100, 100
            im.update_im, im.show_markers = Mock(), Mock()
            im.cap = Mock()
            im.cap.read.return_value = True, np.zeros((100, 100, 3), np.uint8)
            im.calibration_detection_image = Mock(side_effect=lambda gray, *a, **kw: gray)
            cameras.append(im)
        td = TDframe.__new__(TDframe)
        td.ims, td.set_camera_markers = cameras, Mock()
        window = SimpleNamespace(td=td, ims=cameras, console_write=Mock(), rebuild_3d=Mock(),
            _calibration_frame_indices=lambda settings: [0, 1, 2, 3, 4, 5, 5])
        success = [{0, 1, 2, 3, 5}, {1, 2, 4, 5}]
        detections = [(f in frames, points.copy() if f in frames else None)
                      for frames in success for f in range(6)]
        k, dist = np.eye(3), np.zeros(5)
        with patch.object(cv, 'findChessboardCornersSB', side_effect=detections), \
             patch.object(cv, 'cornerSubPix', side_effect=lambda roi, corners, *args: corners), \
             patch.object(cv, 'calibrateCamera', return_value=(.1, k, dist, [], [])) as mono, \
             patch.object(cv, 'stereoCalibrate', return_value=(
                 .42, k, dist, k, dist, k, np.zeros((3, 1)), k, k)) as stereo:
            Stereography_window.get_checkerboard(window, dict(
                squares_x=5, squares_y=4, square_len=1, use_roi=False, use_display_levels=False))
        self.assertEqual([len(call.args[0]) for call in mono.call_args_list], [5, 4])
        self.assertEqual(td.cal_inds, [1, 2, 5])
        self.assertEqual(len(stereo.call_args.args[0]), 3)
        window.rebuild_3d.assert_called_once()
        summary, title = window.console_write.call_args.args
        self.assertEqual(title, 'Checkerboard calibration')
        for line in ['attempted frames: 6', 'camera 0 detections: 5', 'camera 1 detections: 4',
                     'shared stereo frames: 3', 'frames used for stereo calibration: 3',
                     'stereo RMS: 0.42 px', 'centers span only', 'nearly the same apparent size']:
            self.assertIn(line, summary)

    def test_center_and_size_warnings_are_independent(self):
        square = np.array([[-1,-1], [1,-1], [1,1], [-1,1]], np.float32)
        def warnings(centers, sizes):
            views = [square * size + center for center, size in zip(centers, sizes)]
            return ' '.join(_checkerboard_coverage(views, 100, 100, 0))
        self.assertIn('centers', warnings([50]*3, [2, 4, 8]))
        self.assertNotIn('apparent size', warnings([50]*3, [2, 4, 8]))
        self.assertIn('apparent size', warnings([15, 40, 75], [5]*3))
        self.assertEqual(warnings([15, 40, 75], [2, 4, 8]), '')
