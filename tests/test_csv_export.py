import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from jink3d import Stereography_window


class CsvTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'tracks.csv'
        data = np.arange(24, dtype=float).reshape(2, 3, 4) / 7
        data[1, 1, 3] = np.nan
        self.win = SimpleNamespace(ims=[SimpleNamespace(fn='left'), SimpleNamespace(fn='right')],
            td=SimpleNamespace(data=data, got_cal=True, get_valid_inds=lambda m: [0, 1, 2]),
            num_markers=2, num_frames=4, csv_fn=str(self.path), get_csv_fn=False,
            console_write=Mock())

    def test_round_trip(self):
        Stereography_window.export_csv(self.win)
        with self.path.open() as stream:
            header, *rows = csv.reader(stream)
        self.assertEqual(header, ['frame', 'marker1_x', 'marker1_y', 'marker1_z',
                                  'marker2_x', 'marker2_y', 'marker2_z'])
        self.assertEqual(len(rows), 4)
        for f, row in enumerate(rows):
            self.assertEqual(row[0], str(f))
            np.testing.assert_array_equal(np.array(row[1:], dtype=float),
                                          self.win.td.data[:, :, f].flatten())
        self.assertIn('6 coordinate columns', self.win.console_write.call_args.args[0])

    def test_failures_before_writing(self):
        def assert_failure(reason):
            Stereography_window.export_csv(self.win)
            self.assertIn(reason, self.win.console_write.call_args.args[0])
            self.assertFalse(self.path.exists())

        self.win.ims[0].fn = ''
        assert_failure('videos')
        self.win.ims[0].fn = 'left'
        self.win.td.got_cal = False
        assert_failure('calibration')
        self.win.td.got_cal = True
        self.win.td.get_valid_inds = lambda m: []
        assert_failure('No frames')
        self.win.td.data = np.zeros((2, 4, 3))
        assert_failure('shape')

    def test_cancel_save_as_preserves_previous_destination(self):
        self.path.write_text('previous')
        self.win.get_csv_fn = True
        self.win.fns = ['left.avi', 'right.avi']
        with patch('jink3d.QtWidgets.QFileDialog.getSaveFileName', return_value=('', '')):
            Stereography_window.export_csv(self.win)
        self.assertEqual(self.path.read_text(), 'previous')
        self.win.console_write.assert_not_called()

    def test_partial_write_does_not_publish(self):
        def fail(file, *args, **kwargs):
            file.write('partial')
            raise OSError('disk full')

        with patch.object(np, 'savetxt', side_effect=fail):
            Stereography_window.export_csv(self.win)
            self.assertEqual(list(self.path.parent.iterdir()), [])
            self.path.write_text('previous')
            Stereography_window.export_csv(self.win)
            self.assertEqual(self.path.read_text(), 'previous')
            self.assertEqual(list(self.path.parent.iterdir()), [self.path])
            self.win.console_write.assert_called_with('CSV export failed: disk full')
