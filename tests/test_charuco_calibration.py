import ast
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import charuco_calibration as cal


def method(name, owner=None, extra=None):
    tree = ast.parse(Path('jink3d.py').read_text())
    scope = tree if owner is None else next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    node = next(n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = dict(vars(cal))
    ns['np'] = np
    ns.update(extra or {})
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'jink3d.py', 'exec'), ns)
    return ns[name]


class CharucoTests(unittest.TestCase):
    def setUp(self):
        self.board, self.detect = cal.make_detector(14, 9, 50, 30, 5)
        self.obj = self.board.getChessboardCorners()
        self.ids = np.arange(len(self.obj), dtype=np.int32)
        self.image = self.obj[:, :2] * .5 + 50

    def normalize(self, ids=None, points=None):
        return cal.normalize_view(self.ids if ids is None else ids,
                                  self.image if points is None else points,
                                  self.obj, (1000, 800))

    def test_full_and_partial_shapes(self):
        for ids in [self.ids, np.array([0, 3, 12, 28, 60, 90])]:
            normalized, points, objects = self.normalize(ids[:, None], self.image[ids, None, :])
            self.assertEqual(points.shape, (len(ids), 2))
            self.assertEqual(objects.shape, (len(ids), 3))
            self.assertEqual(normalized.shape, (len(ids),))

    def test_malformed_views(self):
        for ids in [np.array([-1, 1, 2, 3, 4, 5]), np.array([0, 1, 2, 3, 4, 999]),
                    np.array([0, 1, 2, 3, 4, 4]), np.array([0, 1, 2, 3, 4, 4.5])]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.normalize(ids, self.image[:6])
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            self.normalize(self.ids, self.image[:-1])
        for bad in [np.nan, np.inf, -100, 2000]:
            points = self.image.copy(); points[0, 0] = bad
            with self.subTest(value=bad), self.assertRaises(ValueError):
                self.normalize(points=points)
        with self.assertRaisesRegex(ValueError, 'object/image point count mismatch'):
            cal.validate_geometry(self.obj, self.image[:-1])
        objects = self.obj.copy(); objects[0, 2] = 10
        with self.assertRaisesRegex(ValueError, 'XY plane'):
            cal.validate_geometry(objects, self.image)

    def test_collinear_reproduces_opencv_assertion(self):
        ids = np.arange(10)
        with self.assertRaisesRegex(ValueError, 'collinear'):
            self.normalize(ids, self.image[ids])
        with self.assertRaises(cv.error) as caught:
            cv.calibrateCamera([self.obj[ids]] * 3, [self.image[ids]] * 3, (1000, 800), None, None)
        self.assertIn('matH0', str(caught.exception))
        points = self.image.copy(); points[:, 1] = points[:, 0]
        with self.assertRaisesRegex(ValueError, 'image points are collinear'):
            self.normalize(points=points)

    def test_offsets_and_insufficient_views(self):
        _, points, _ = cal.normalize_view(self.ids, self.image - [10, 20], self.obj,
                                         (1000, 800), (10, 20))
        np.testing.assert_array_equal(points, self.image)
        parent = SimpleNamespace(ims=[], console_write=Mock())
        im = SimpleNamespace(parent=parent, cap=Mock(), w=1000, h=800,
                             update_im=Mock(), show_markers=Mock())
        parent.ims.append(im)
        im.cap.read.return_value = (True, np.zeros((800, 1000, 3), np.uint8))
        im.calibration_detection_image = lambda gray, *a, **kw: gray
        run = method('get_charuco_calibration', extra={
            'make_detector': lambda *a: (self.board, lambda roi: (self.image, self.ids, [], None))})
        with patch.object(cv, 'calibrateCamera') as solve, contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(run(im, [0, 1], use_roi=False))
        solve.assert_not_called()
        self.assertIn('only 2 geometrically valid', parent.console_write.call_args.args[0])

    def test_bad_homography(self):
        for h in [None, np.zeros((2, 3)), np.full((3, 3), np.nan), np.zeros((3, 3))]:
            with patch.object(cal.cv, 'findHomography', return_value=(h, None)):
                with self.assertRaises(ValueError): self.normalize()

    def test_real_intrinsic_solve_full_and_partial(self):
        k = np.array([[800., 0, 500], [0, 810, 400], [0, 0, 1]])
        objects, images = [], []
        for i in range(5):
            ids = self.ids if i % 2 == 0 else np.array([0, 3, 12, 28, 60, 90])
            obj = self.obj[ids]
            points, _ = cv.projectPoints(obj, np.array([.1 + i*.05, -.2+i*.03, .04*i]),
                                         np.array([-250., -150., 1300.+i*100]), k, None)
            _, points, obj = self.normalize(ids, points)
            objects.append(obj); images.append(points)
        result, keep = cal.calibrate_views(objects, images, list(range(5)), (1000, 800))
        self.assertEqual(keep, list(range(5)))
        self.assertLess(result[0], .001)

    def test_fallback_isolation_and_unresolved_failure(self):
        objects = [self.obj] * 4
        images = [self.image + i for i in range(4)]
        result = (0.2, np.eye(3), np.zeros(5), [np.zeros(3)] * 3, [np.zeros(3)] * 3)
        def solve(o, p, *args):
            if any(np.array_equal(x, images[2]) for x in p):
                raise cv.error('matH0.size() == Size(3, 3)')
            return result
        log = []
        with patch.object(cal.cv, 'calibrateCamera', side_effect=solve):
            _, keep = cal.calibrate_views(objects, images, [1039, 1143, 1247, 1351], (1000, 800), log.append)
        self.assertEqual(keep, [0, 1, 3]); self.assertIn('1247', '\n'.join(log))
        with patch.object(cal.cv, 'calibrateCamera', side_effect=cv.error('fail')):
            with self.assertRaises(cv.error):
                cal.calibrate_views(objects, images, list(range(4)), (1000, 800), log.append)
        self.assertIn('No single offending', log[-1])

    def test_camera_zero_failure_does_not_skip_one(self):
        cameras = [SimpleNamespace(get_charuco_calibration=Mock(side_effect=cv.error('matH0'))),
                   SimpleNamespace(get_charuco_calibration=Mock(return_value=True))]
        parent = SimpleNamespace(ims=cameras, _calibration_frame_indices=lambda s: [0, 1, 2],
                                 console_write=Mock(), td=Mock())
        settings = dict(squares_y=9, squares_x=14, square_len=50, marker_len=30, dictionary_id=5)
        with contextlib.redirect_stdout(io.StringIO()):
            method('get_charuco_board')(parent, settings)
        cameras[1].get_charuco_calibration.assert_called_once()
        parent.td.get_calibration.assert_not_called()

    def test_brightness_roi_raw_and_camera_specific_levels(self):
        gray = np.arange(100, dtype=np.uint8).reshape(10, 10)
        original = gray.copy()
        for levels in [(10, 80), (20, 60)]:
            im = SimpleNamespace(imhist=SimpleNamespace(item=SimpleNamespace(getLevels=lambda: levels)),
                imview=Mock(), parent=SimpleNamespace(console_write=Mock()))
            im.imview.getView.return_value.viewRange.return_value = ((2, 8), (1, 9))
            im.calibration_detection_image = lambda *a, **kw: method('calibration_detection_image')(im, *a, **kw)
            for use_roi in [False, True]:
                for adjusted in [False, True]:
                    image, x, y = cal.detection_roi(im, gray, adjusted, use_roi)
                    expected = np.clip((gray.astype(np.float32)-levels[0])*255/(levels[1]-levels[0]),0,255).astype('uint8') if adjusted else gray
                    np.testing.assert_array_equal(image, expected[1:9, 2:8] if use_roi else expected)
                    self.assertEqual((x, y), (2, 1) if use_roi else (0, 0))
        np.testing.assert_array_equal(gray, original)
        source = Path('jink3d.py').read_text()
        tree = ast.parse(source)
        for name in ['get_charuco_calibration', '_detect_charuco_in_imframe']:
            node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
            calls = [n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
            self.assertIn('make_detector', calls); self.assertIn('detection_roi', calls)

    def test_batch_filtering_keeps_parallel_lists_aligned(self):
        detections = []
        k = np.array([[800., 0, 500], [0, 810, 400], [0, 0, 1]])
        for i in range(4):
            ids = self.ids if i != 1 else np.arange(10)
            points, _ = cv.projectPoints(self.obj[ids], np.array([.1+i*.05, -.2, .04*i]),
                                        np.array([-250., -150., 1300.+i*100]), k, None)
            detections.append((points, ids, [], None))
        parent = SimpleNamespace(ims=[], console_write=Mock())
        im = SimpleNamespace(parent=parent, cap=Mock(), w=1000, h=800,
                             update_im=Mock(), show_markers=Mock())
        parent.ims.append(im)
        im.cap.read.return_value = (True, np.zeros((800, 1000, 3), np.uint8))
        im.calibration_detection_image = lambda gray, *a, **kw: gray
        run = method('get_charuco_calibration', extra={
            'make_detector': lambda *a: (self.board, Mock(side_effect=detections))})
        with contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertTrue(run(im, [1039, 1143, 1247, 1351], use_roi=False))
        self.assertEqual(im.cal_inds, [1039, 1247, 1351])
        self.assertEqual([len(getattr(im, n)) for n in
                          ['cal_inds', 'image_corners', 'image_corner_ids', 'board_corners']], [3]*4)
        self.assertIn('1143: rejected', log.getvalue())
        im.show_markers.assert_called()

    def test_stereo_intersection_and_frame_bookkeeping(self):
        cameras = []
        for camera in range(2):
            ids = [np.arange(camera * 10, camera * 10 + 6), self.ids[::-1], self.ids, self.ids]
            cameras.append(SimpleNamespace(cal_inds=[0, 1, 2, 3], image_corner_ids=ids,
                image_corners=[self.image[i] for i in ids], board_corners=[self.obj[i] for i in ids],
                mtx=np.eye(3), dist=np.zeros(5), w=1000, h=800))
        td = SimpleNamespace(ims=cameras, set_camera_markers=Mock())
        result = (0.2, np.eye(3), np.zeros(5), np.eye(3), np.zeros(5),
                  np.eye(3), np.ones((3, 1)), np.eye(3), np.eye(3))
        extra = {name: method(name) for name in ['_opencv_corner_ids', '_opencv_image_points']}
        with patch.object(cv, 'stereoCalibrate', return_value=result) as solve, \
             contextlib.redirect_stdout(io.StringIO()):
            method('get_calibration', 'TDframe', extra)(td)
        self.assertEqual(td.cal_inds, [1, 2, 3])
        self.assertEqual(len(td.board_corners), 3)
        np.testing.assert_array_equal(solve.call_args.args[0][0], self.obj)
        np.testing.assert_array_equal(solve.call_args.args[1][0].reshape(-1, 2), self.image)

    def test_checkerboard_and_circle_paths_keep_non_id_correspondences(self):
        # Exercise existing batch paths; detector outputs and solver are controlled
        # so this regression checks routing/bookkeeping independently of image quality.
        points = self.image[:12].reshape(-1, 1, 2)
        result = (0.2, np.eye(3), np.zeros(5), [], [])
        extra = {'_opencv_image_points': method('_opencv_image_points'),
                 'circle_grid_detection_candidates': Mock(return_value=[]),
                 'find_circle_grid_with_candidates': Mock(return_value=(True, points,
                      {'object_points': self.obj[:12], 'name': 'test'}))}
        for name in ['get_calibration', 'get_circle_calibration']:
            im = SimpleNamespace(cap=Mock(), w=1000, h=800, update_im=Mock(), show_markers=Mock(),
                calibration_detection_image=lambda gray, *a, **kw: gray)
            im.cap.read.return_value = (True, np.zeros((800, 1000, 3), np.uint8))
            with patch.object(cv, 'findChessboardCornersSB', return_value=(True, points)), \
                 patch.object(cv, 'cornerSubPix', return_value=points), \
                 patch.object(cv, 'calibrateCamera', return_value=result), \
                 patch.object(cv, 'getOptimalNewCameraMatrix', return_value=(np.eye(3), (0,0,1000,800))), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(method(name, 'Imframe', extra)(im, [0,1,2], num_rows=3,
                                                            num_cols=4, use_roi=False))
            self.assertEqual(im.cal_inds, [0,1,2])
            self.assertEqual(im.image_corner_ids, [])


if __name__ == '__main__': unittest.main()
