import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from video_io import (default_recording_output, find_stereo_pair, open_video,
                      parse_canonical_recording, prepare_video)


class RecordingFilenameTests(unittest.TestCase):
    def test_canonical_fields_and_stems(self):
        for stem, extension, fields in [
            ('2025_03_01-R0004-DATA-C0', '.avi', ('2025_03_01', 'R0004', 'DATA', 'C0')),
            ('2025_03_01-R0001-CAL-C1', '.avi', ('2025_03_01', 'R0001', 'CAL', 'C1')),
            ('2025_03_01-R0012-ORI-C0', '.mp4', ('2025_03_01', 'R0012', 'ORI', 'C0')),
            ('2025_03_01-R10000-DATA-C3', '.AVI', ('2025_03_01', 'R10000', 'DATA', 'C3')),
        ]:
            with self.subTest(stem=stem):
                recording = parse_canonical_recording(Path('recordings') / (stem + extension))
                self.assertEqual(tuple(recording), (*fields, extension))
                self.assertEqual(recording.recording_stem, '-'.join(fields[:3]))
                self.assertEqual(recording.camera_stem, stem)

    def test_noncanonical_names(self):
        for filename in [
            'foo-C0.avi', '2025_03_01-R0004-DATA-C0-extra.avi',
            '2025_03_01-R0004-DATA-C0.cfg', '2025_03_01-R0004-DATA-C4.avi',
            '2025_03_01-R004-DATA-C0.avi', '2025_03_01-R0004-OTHER-C0.avi',
            '2025_02_30-R0004-DATA-C0.avi',
        ]:
            with self.subTest(filename=filename):
                self.assertIsNone(parse_canonical_recording(filename))

    def test_canonical_stereo_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, extension in [('DATA', '.avi'), ('CAL', '.AVI'), ('ORI', '.mp4')]:
                pair = tuple(root / f'2025_03_01-R0004-{kind}-C{i}{extension}' for i in (0, 1))
                for path in pair:
                    path.touch()
                for path in pair:
                    self.assertEqual(find_stereo_pair(path), tuple(map(str, pair)))

    def test_no_partner_for_other_recordings_or_cameras(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = root / '2025_03_01-R0004-DATA-C0.avi'
            selected.touch()
            for name in ['2025_03_01-R0005-DATA-C1.avi', '2025_03_01-R0004-CAL-C1.avi',
                         '2025_03_02-R0004-DATA-C1.avi', '2025_03_01-R0004-DATA-C1.mp4']:
                (root / name).touch()
            self.assertIsNone(find_stereo_pair(selected))
            for camera in ('C2', 'C3'):
                (root / f'2025_03_01-R0004-DATA-{camera}.avi').touch()
            for camera in ('C2', 'C3'):
                self.assertIsNone(find_stereo_pair(root / f'2025_03_01-R0004-DATA-{camera}.avi'))

    def test_product_defaults_preserve_directory_and_kind(self):
        for source, product, extension, expected in [
            ('2025_03_01-R0004-DATA-C0.avi', '2D', '.npy', '2025_03_01-R0004-DATA-2D.npy'),
            ('2025_03_01-R0004-DATA-C0.avi', '3D', '.npy', '2025_03_01-R0004-DATA-3D.npy'),
            ('2025_03_01-R0004-DATA-C0.avi', '3D', '.csv', '2025_03_01-R0004-DATA-3D.csv'),
            ('2025_03_01-R0001-CAL-C0.avi', 'camera-geometry', '.npy', '2025_03_01-R0001-CAL-camera-geometry.npy'),
            ('2025_03_01-R0002-ORI-C0.avi', 'orientation', '.npy', '2025_03_01-R0002-ORI-orientation.npy'),
            ('2025_03_01-R0004-DATA-C1.avi', 'camera-geometry', '.npy', '2025_03_01-R0004-DATA-camera-geometry.npy'),
            ('2025_03_01-R0004-DATA-C1.avi', 'orientation', '.npy', '2025_03_01-R0004-DATA-orientation.npy'),
            ('2025_03_01-R0004-DATA-C0.avi', 'rendered', '.avi', '2025_03_01-R0004-DATA-rendered.avi'),
            ('Ltrial.avi', '2D', '.npy', '2Dtrial.npy'),
            ('Rtrial.avi', '3D', '.npy', '3Dtrial.npy'),
            ('Ltrial.avi', '3D', '.csv', '3Dtrial.csv'),
            ('Rtrial.avi', 'camera-geometry', '.npy', 'Ctrial.npy'),
            ('Ltrial.avi', 'orientation', '.npy', 'Ptrial.npy'),
            ('Ltrial.avi', 'rendered', '.avi', 'Ltrial_render.avi'),
            ('C0trial.mp4', '2D', '.npy', '2DC0trial.npy'),
        ]:
            with self.subTest(source=source, product=product, extension=extension):
                folder = Path('recordings')
                self.assertEqual(default_recording_output(folder / source, product, extension),
                                 str(folder / expected))


class VideoInputTests(unittest.TestCase):
    def test_decoding_and_seeking(self):
        with tempfile.TemporaryDirectory() as directory:
            for extension, codec in [('.mp4', 'mp4v'), ('.MP4', 'mp4v'),
                                     ('.avi', 'MJPG'), ('.AVI', 'MJPG')]:
                with self.subTest(extension=extension):
                    filename = str(Path(directory) / ('video' + extension))
                    frames = []
                    for index in range(20):
                        frame = np.full((64, 96, 3), 20 + index * 10, np.uint8)
                        frame[16:48, 24:72] = (index * 10, 100, 200)
                        frames.append(frame)
                    writer = cv.VideoWriter(filename, cv.VideoWriter_fourcc(*codec),
                                            25., (96, 64))
                    self.assertTrue(writer.isOpened(), f'{codec} encoder unavailable')
                    for frame in frames:
                        writer.write(frame)
                    writer.release()
                    capture, count, first = prepare_video(filename)
                    try:
                        self.assertEqual(count, len(frames))
                        self.assertAlmostEqual(capture.get(cv.CAP_PROP_FPS), 25., places=2)
                        np.testing.assert_allclose(first, cv.cvtColor(frames[0], cv.COLOR_BGR2GRAY), atol=12)
                        capture.set(cv.CAP_PROP_POS_FRAMES, 0)
                        for expected in frames:
                            ok, actual = capture.read()
                            self.assertTrue(ok)
                            self.assertLess(np.abs(actual.astype(float) - expected).mean(), 5)
                        self.assertFalse(capture.read()[0])
                        for index in [19, 0, 11, 10, 11, 3, 18, 1]:
                            self.assertTrue(capture.set(cv.CAP_PROP_POS_FRAMES, index))
                            ok, actual = capture.read()
                            self.assertTrue(ok)
                            self.assertEqual(round(capture.get(cv.CAP_PROP_POS_FRAMES)), index + 1)
                            self.assertLess(np.abs(actual.astype(float) - frames[index]).mean(), 5)
                    finally:
                        capture.release()

    def test_two_camera_views_use_decoded_frames(self):
        # Extract the camera methods without starting the application's GUI.
        source = Path(__file__).resolve().parents[1] / 'jink3d.py'
        tree = ast.parse(source.read_text())
        camera = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == 'Imframe')
        methods = [node for node in camera.body if isinstance(node, ast.FunctionDef)
                   and node.name in ('load_avi', 'set_frame')]
        namespace = {'cv': cv, 'prepare_video': prepare_video}
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), 'exec'), namespace)
        with tempfile.TemporaryDirectory() as directory:
            views = []
            for camera_index in range(2):
                filename = str(Path(directory) / f'camera{camera_index}.mp4')
                writer = cv.VideoWriter(filename, cv.VideoWriter_fourcc(*'mp4v'),
                                        30., (64, 48))
                self.assertTrue(writer.isOpened())
                for index in range(12):
                    writer.write(np.full((48, 64, 3), 20 + index * 15 + camera_index * 5,
                                         dtype=np.uint8))
                writer.release()
                view = type('CameraView', (), {})()
                view.parent = Mock()
                view.update_im = Mock()
                view.show_markers = Mock()
                namespace['load_avi'](view, filename)
                views.append(view)
            try:
                for index in [0, 1, 8, 7, 11, 2]:
                    for camera_index, view in enumerate(views):
                        namespace['set_frame'](view, index)
                        self.assertEqual(view.frame_ind, index)
                        self.assertEqual(view.num_frames, 12)
                        self.assertEqual(view.image.shape, (48, 64))
                        self.assertAlmostEqual(float(view.image.mean()),
                                               20 + index * 15 + camera_index * 5, delta=5)
                namespace['set_frame'](views[0], 100)
                self.assertEqual(views[0].frame_ind, 2)
                views[0].parent.console_write.assert_called_once()
            finally:
                for view in views:
                    view.cap.release()

    def test_backend_fallback_and_avi_default(self):
        failed = Mock()
        failed.isOpened.return_value = False
        opened = Mock()
        opened.isOpened.return_value = True
        with patch('video_io.cv.VideoCapture', side_effect=[failed, opened]) as factory:
            self.assertIs(open_video('camera.MP4'), opened)
            self.assertEqual(factory.call_args_list[0].args, ('camera.MP4', cv.CAP_FFMPEG))
            self.assertEqual(factory.call_args_list[1].args, ('camera.MP4',))
            failed.release.assert_called_once()
        with patch('video_io.cv.VideoCapture', return_value=opened) as factory:
            self.assertIs(open_video('camera.AVI'), opened)
            factory.assert_called_once_with('camera.AVI')

    def test_open_and_decode_errors(self):
        failed = Mock()
        failed.isOpened.return_value = False
        with patch('video_io.cv.VideoCapture', return_value=failed):
            with self.assertRaisesRegex(ValueError, 'Could not open.*missing.mp4'):
                open_video('missing.mp4')
        capture = Mock()
        capture.read.return_value = (False, None)
        with patch('video_io.open_video', return_value=capture):
            with self.assertRaisesRegex(ValueError, 'decode frame 0.*broken.mp4'):
                prepare_video('broken.mp4')
        capture.release.assert_called_once()


if __name__ == '__main__':
    unittest.main()
