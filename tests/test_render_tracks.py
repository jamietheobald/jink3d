"""Headless data and end-to-end renderer checks."""
import contextlib
import io
import sys
from unittest.mock import patch
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

spec = importlib.util.spec_from_file_location(
    'render_tracks', Path(__file__).resolve().parents[1] / 'scripts/render_tracks.py')
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


class RenderTests(unittest.TestCase):
    def test_camera_cli(self):
        base = ['render_tracks.py', '--data', 'tracks.npy', '--markers', '1', '2',
                '--output', 'out.avi']
        for left in [[], ['15', '75']]:
            for right in [[], ['22', '91']]:
                argv = base + ['--left', 'left.avi'] + left + ['--right', 'right.avi'] + right
                with patch.object(sys, 'argv', argv), patch.object(renderer, 'render') as render:
                    renderer.main()
                args = render.call_args.args[0]
                self.assertEqual((args.left, args.right), ('left.avi', 'right.avi'))
                self.assertEqual(args.left_levels, (15., 75.) if left else None)
                self.assertEqual(args.right_levels, (22., 91.) if right else None)
                self.assertEqual(args.markers, [1, 2])
                self.assertEqual(args.capture_fps, 500.0)
        for invalid in [['15'], ['15', '75', '90'], ['75', '15'], ['foo', 'bar'],
                        ['nan', '75'], ['15', 'inf'], ['15', '15']]:
            with patch.object(sys, 'argv', base + ['--left', 'left.avi'] + invalid +
                              ['--right', 'right.avi']), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as caught:
                    renderer.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('--left', err.getvalue())
            self.assertNotIn('Traceback', err.getvalue())
        self.assertEqual(renderer.parse_camera_arg(['a.avi', '-10', '300'], '--left'),
                         ('a.avi', (-10., 300.)))

    def test_brightness_and_highlights(self):
        gray = np.array([[0, 15, 30, 45, 60, 75, 255]], dtype=np.uint8)
        for image in [gray, np.repeat(gray[:, :, None], 3, axis=2)]:
            self.assertIs(renderer.apply_brightness_levels(image, None), image)
            adjusted = renderer.apply_brightness_levels(image, (15, 75))
            expected = np.array([[0, 0, 64, 128, 191, 255, 255]])
            np.testing.assert_allclose(adjusted if image.ndim == 2 else adjusted[:, :, 0],
                                       expected, atol=1)
        args = SimpleNamespace(highlight='dot', radius=8)
        image = np.full((40, 80, 3), 45, np.uint8)
        for mode in ['dot', 'circle']:
            args.highlight = mode
            before = renderer.camera_panel(image, 80, 40, np.array([[40, 20]]), ['C0'], args)
            after = renderer.camera_panel(image, 80, 40, np.array([[40, 20]]), ['C0'], args, (15, 75))
            y, x = (20, 40) if mode == 'dot' else (20, 48)
            np.testing.assert_array_equal(before[y, x], after[y, x])
            np.testing.assert_array_equal(before[0, 0], [45]*3)
            np.testing.assert_allclose(after[0, 0], [128]*3, atol=1)
        panel = renderer.camera_panel(gray, 7, 1, None, [], args, (15, 75))
        self.assertEqual(panel.shape, (1, 7, 3))

    def test_black_panel_without_legend(self):
        xyz = np.array([[[0., 0, 1], [1, 2, 3]], [[1., 1, 2], [2, 3, 4]]])
        args = SimpleNamespace(ground_z=0, elevation=25, azimuth=-60, units='mm')
        panel = renderer.TrackPanel(xyz, [1, 2], 640, 480, args)
        ax = panel.figure.axes[0]
        self.assertEqual(panel.figure.get_facecolor(), (0., 0., 0., 1.))
        self.assertEqual(ax.get_facecolor(), (0., 0., 0., 1.))
        self.assertIsNone(ax.get_legend())
        self.assertEqual(panel.colors, ['C0', 'C1'])
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            self.assertEqual(axis.pane.get_facecolor()[3], 0)
            self.assertEqual(axis.label.get_color(), '#d0d0d0')
        image = panel.draw(xyz, 1, 0, 0, 12)
        np.testing.assert_array_equal(image[0, 0], [0, 0, 0])
        self.assertEqual(image.shape, (480, 640, 3))

    def test_capture_time(self):
        xyz = np.ones((1, 1001, 3))
        args = SimpleNamespace(ground_z=0, elevation=25, azimuth=-60, units='mm')
        panel = renderer.TrackPanel(xyz, [1], 640, 480, args)
        for frame, seconds in [(0, '0.000'), (250, '0.500'), (500, '1.000'), (1000, '2.000')]:
            panel.draw(xyz, frame, 0, 0, 500)
            self.assertEqual(panel.title.get_text(), f'Frame {frame}  ·  {seconds} s')
        panel.draw(xyz, 250, 200, 0, 250)
        self.assertEqual(panel.title.get_text(), 'Frame 250  ·  1.000 s')
        for invalid in [0, -1, float('nan'), float('inf')]:
            with self.assertRaisesRegex(ValueError, '--capture-fps'):
                renderer.render(SimpleNamespace(capture_fps=invalid))

    def test_mask_and_interpolation(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / '3d.npy'
            obs = Path(directory) / '2d.npy'
            np.save(data, np.zeros((1, 3, 6)))
            observations = np.zeros((2, 1, 3, 6))
            observations[0, 0, :, 1] = [10, 20, 1]
            observations[0, 0, :, 4] = [40, 50, 1]
            observations[1, 0, :, 2] = [20, 30, 1]
            observations[1, 0, :, 5] = [50, 60, 1]
            np.save(obs, observations)
            xyz, xy = renderer.load_tracks(data, obs, [1])
            np.testing.assert_array_equal(np.isfinite(xyz[0]).all(axis=1),
                                          [False, False, True, True, True, False])
            np.testing.assert_allclose(xy[0, 0, 2], [20, 30])
            self.assertTrue(np.isnan(xy[0, 0, 5]).all())

    def test_video_and_equal_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('left', 'right'):
                writer = cv2.VideoWriter(str(root / f'{name}.avi'),
                                         cv2.VideoWriter_fourcc(*'MJPG'), 12, (80, 40))
                self.assertTrue(writer.isOpened())
                for i in range(6):
                    writer.write(np.full((40, 80, 3), 30 + i * 20, np.uint8))
                writer.release()
            source = cv2.VideoCapture(str(root / 'left.avi'))
            source_values = [source.read()[1][20, 40, 0] for _ in range(6)]
            source.release()
            xyz = np.array([[[1, 2, 3, 4, 5, 6], [0, 2, 4, 6, 8, 10],
                             [2, 3, 4, 5, 6, 7]]], dtype=float)
            np.save(root / 'data.npy', xyz)
            args = SimpleNamespace(left=root / 'left.avi', right=root / 'right.avi',
                data=root / 'data.npy', observations=None, markers=[1],
                output=root / 'out.avi', width=640, height=480, trail=2, radius=10,
                highlight='none', fps=None, start=1, end=4, ground_z=0,
                elevation=25, azimuth=-60, units='mm')
            panel = renderer.TrackPanel(xyz.transpose(0, 2, 1), [1], 640, 240, args)
            ax = panel.figure.axes[0]
            spans = np.array([np.diff(ax.get_xlim())[0], np.diff(ax.get_ylim())[0],
                              np.diff(ax.get_zlim())[0]])
            ratios = ax.get_box_aspect() / spans
            np.testing.assert_allclose(ratios, np.repeat(ratios[0], 3))
            for index, (left, right) in enumerate([(None, None), ((15,75), None),
                                                      (None, (22,91)), ((15,75), (22,91))]):
                args.left_levels, args.right_levels = left, right
                args.output = root / f'out{index}.avi'
                args.capture_fps = 500.0 if index % 2 == 0 else 250.0
                with patch.object(renderer.TrackPanel, 'draw', autospec=True,
                                  side_effect=renderer.TrackPanel.draw) as draw:
                    renderer.render(args)
                self.assertEqual(draw.call_args.args[-1], args.capture_fps)
                cap = cv2.VideoCapture(str(args.output))
                try:
                    self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 4)
                    self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 12)
                    for i in range(4):
                        ok, frame = cap.read()
                        self.assertTrue(ok)
                        self.assertEqual(frame.shape, (480, 640, 3))
                        for x, levels in [(100, left), (420, right)]:
                            expected = renderer.apply_brightness_levels(
                                np.array([source_values[i + 1]], dtype=np.uint8), levels)[0]
                            self.assertAlmostEqual(float(frame[100, x].mean()), float(expected), delta=3)
                finally:
                    cap.release()
                with self.assertRaisesRegex(ValueError, 'already exists'):
                    renderer.render(args)



if __name__ == '__main__':
    unittest.main()
