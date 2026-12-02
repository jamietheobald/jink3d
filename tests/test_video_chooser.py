import ast
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2 as cv
import numpy as np
from PyQt5 import QtWidgets as W, QtCore
from video_io import find_stereo_pair, VIDEO_FILTER


def methods():
    source = Path('jink3d.py')
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Stereography_window')
    names = ['recent_video_directories', 'update_recent_video_menu', 'clear_recent_video_folders',
             'remember_video_directories', 'choose_video_file', 'load_avis', 'run', 'toggle_fullscreen']
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(os=os, np=np, cv=cv, QtWidgets=W, QtCore=QtCore, VIDEO_FILTER=VIDEO_FILTER,
                     find_stereo_pair=find_stereo_pair, prepare_video=Mock(),
                     pg=SimpleNamespace(QtWidgets=SimpleNamespace(QApplication=SimpleNamespace(exec=Mock()))))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


class ChooserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ns = methods()
        self.window = W.QMainWindow()
        self.addCleanup(self.window.deleteLater)
        self.window.qsettings = QtCore.QSettings(str(self.root/'prefs.ini'), QtCore.QSettings.IniFormat)
        self.window.recent_video_menu = W.QMenu(self.window)
        for name in ['recent_video_directories','update_recent_video_menu','clear_recent_video_folders',
                     'remember_video_directories','choose_video_file','load_avis','run','toggle_fullscreen']:
            setattr(self.window,name,self.ns[name].__get__(self.window))

    def pair(self, folder, names):
        folder.mkdir(exist_ok=True)
        paths = [folder/name for name in names]
        for p in paths: p.touch()
        return [str(p) for p in paths]

    def test_pairing_both_orders_and_prefix_only(self):
        for names in [('Lfoo.avi','Rfoo.avi'),('C0foo.avi','C1foo.avi'),
                      ('C0_test_C0.avi','C1_test_C0.avi'),('C0foo.MP4','C1foo.MP4')]:
            paths = self.pair(self.root,names)
            for selected in paths:
                self.assertEqual(find_stereo_pair(selected),tuple(paths))
        self.assertIsNone(find_stereo_pair(self.root/'C0missing.avi'))
        path = self.pair(self.root,['calibration_trial.avi'])[0]
        self.assertIsNone(find_stereo_pair(path))

    def test_mru_persistence_pruning_order_limit_and_menu(self):
        a = self.pair(self.root/'A',['Lfoo.avi','Rfoo.avi'])
        b = self.pair(self.root/'B',['C0foo.avi','C1foo.avi'])
        w = self.window
        w.remember_video_directories(a[0],a)
        w.remember_video_directories(b[1],b)
        self.assertEqual(w.recent_video_directories(),[str(self.root/'B'),str(self.root/'A')])
        w.remember_video_directories(a[0],a)
        self.assertEqual(w.recent_video_directories(),[str(self.root/'A'),str(self.root/'B')])
        w.qsettings.sync()
        restarted = QtCore.QSettings(str(self.root/'prefs.ini'),QtCore.QSettings.IniFormat)
        self.assertEqual(restarted.value('video/recent_directories'),w.recent_video_directories())
        w.load_avis=Mock()
        w.recent_video_menu.actions()[0].trigger()
        w.load_avis.assert_called_once_with(initial_directory=str(self.root/'A'))
        (self.root/'A').rename(self.root/'renamed')
        w.update_recent_video_menu()
        self.assertEqual(w.recent_video_directories(),[str(self.root/'B')])
        for i in range(7):
            paths=self.pair(self.root/str(i),['C0.avi','C1.avi'])
            w.remember_video_directories(paths[0],paths)
        self.assertEqual(len(w.recent_video_directories()),5)
        w.remember_video_directories(b[0],[b[0],paths[0]])
        self.assertEqual(w.recent_video_directories()[:2],[str(self.root/'B'),str(self.root/'6')])
        w.clear_recent_video_folders()
        self.assertFalse(w.recent_video_menu.isEnabled())
        self.assertEqual(w.qsettings.value('video/last_directory'),str(self.root/'B'))

    def test_manual_fallback_and_cancel_leave_session_unchanged(self):
        w=self.window; w.fns=['existing-left','existing-right']
        w.remember_video_directories=Mock()
        for name in ['C0_unpaired.avi', 'calibration_trial.avi',
                     '2025_03_01-R0004-DATA-C0.avi', '2025_03_01-R0004-DATA-C2.avi']:
            first=self.pair(self.root,[name])[0]
            w.choose_video_file=Mock(return_value='')
            w.load_avis(first)
            w.choose_video_file.assert_called_once_with('Select other video',str(self.root))
            self.assertEqual(w.fns,['existing-left','existing-right'])
        self.ns['prepare_video'].assert_not_called()
        w.remember_video_directories.assert_not_called()
        w.choose_video_file=Mock(return_value='')
        w.load_avis()
        w.remember_video_directories.assert_not_called()

    def test_loading_records_folders_only_after_success(self):
        w=self.window
        paths=self.pair(self.root,['C0foo.avi','C1foo.avi'])
        w.ims=[Mock(num_frames=5),Mock(num_frames=5)]
        w.frame_slider=Mock();w.change_frame=Mock();w.td=Mock()
        w.window_title='Jink';w.curr_marker=0;w.num_markers=9
        w.timeline_marker_selector=Mock();w.refresh_marker_timeline=Mock();w.console_write=Mock()
        self.ns['prepare_video'].return_value=(Mock(),5,np.zeros((10,10),np.uint8))
        w.load_avis(paths[1])
        self.assertEqual(w.fns,paths)
        self.assertEqual(w.qsettings.value('video/last_directory'),str(self.root))
        previous=w.fns.copy()
        other=self.pair(self.root/'bad',['Lfoo.avi','Rfoo.avi'])
        capture=Mock()
        self.ns['prepare_video'].side_effect=[(capture,5,np.zeros((10,10))),ValueError('bad video')]
        with patch.object(W.QMessageBox,'warning'):
            w.load_avis(other[0])
        capture.release.assert_called_once()
        self.assertEqual(w.fns,previous)
        self.assertEqual(w.qsettings.value('video/last_directory'),str(self.root))

    def test_large_chooser_size_restore_directory_and_cancel(self):
        w=self.window
        w.qsettings.setValue('video/last_directory',str(self.root))
        observed=[]
        def close_dialog(dialog):
            observed.append((dialog.size(),dialog.directory().absolutePath()))
            self.assertTrue(dialog.testOption(W.QFileDialog.DontUseNativeDialog))
            self.assertEqual(dialog.fileMode(),W.QFileDialog.ExistingFile)
            dialog.resize(520,350)
            return W.QDialog.Rejected
        with patch.object(W.QFileDialog,'exec_',close_dialog):
            self.assertEqual(w.choose_video_file('Choose'),'')
        available=w.screen().availableGeometry()
        self.assertLessEqual(observed[0][0].width(),available.width()*.9)
        self.assertGreaterEqual(observed[0][0].width(),available.width()*.75)
        self.assertEqual(observed[0][1],str(self.root))
        with patch.object(W.QFileDialog,'exec_',close_dialog): w.choose_video_file('Choose')
        self.assertEqual(observed[1][0],QtCore.QSize(520,350))
        w.qsettings.setValue('video/chooser_size',QtCore.QSize(100000,100000))
        w.qsettings.setValue('video/last_directory',str(self.root/'missing'))
        with patch.object(W.QFileDialog,'exec_',close_dialog): w.choose_video_file('Choose')
        self.assertLessEqual(observed[-1][0].height(),available.height()*.9)
        self.assertEqual(observed[-1][1],os.getcwd())

    def test_maximized_start_and_existing_fullscreen_toggle(self):
        w=self.window;w.fullscreen=False
        w.run();self.app.processEvents()
        self.assertTrue(w.isMaximized());self.assertFalse(w.isFullScreen())
        self.assertFalse(w.windowFlags() & QtCore.Qt.FramelessWindowHint)
        w.toggle_fullscreen();self.assertTrue(w.isFullScreen())
        w.toggle_fullscreen();self.assertFalse(w.isFullScreen())
        self.assertFalse(w.fullscreen)
        w.hide()


if __name__=='__main__': unittest.main()
