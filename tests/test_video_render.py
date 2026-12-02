"""Shared engine and Qt front-end regression tests with real tiny source videos."""
import ast
import contextlib
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
from PyQt5 import QtWidgets, QtCore
import video_render as vr
from video_export_dialog import VideoExportDialog, session_data, preset_panels
from scripts import render_tracks as cli


class ExportFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = []
        self.frames = 6
        for camera in range(2):
            path = self.root / f'camera{camera}.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 24, (80, 60))
            self.assertTrue(writer.isOpened())
            for frame in range(self.frames):
                image = np.full((60, 80, 3), 30 + camera*10 + frame*4, np.uint8)
                image[20:30, 30:40] = [80, 50, 20]
                writer.write(image)
            writer.release()
            self.paths.append(str(path))
        xy = np.zeros((2, 2, self.frames, 2), dtype=float)
        for camera in range(2):
            xy[camera, 0, :, 0] = np.linspace(2, 70, self.frames)
            xy[camera, 0, :, 1] = 30
            xy[camera, 1] = [40, 25]
        xyz = np.stack([np.column_stack((np.arange(self.frames)+1, np.arange(self.frames)*2, np.arange(self.frames)+3)),
                        np.column_stack((np.arange(self.frames)+2, np.arange(self.frames), np.arange(self.frames)+4))])
        self.data = vr.RenderData(self.paths, self.frames, [1, 2], xyz.astype(float), xy)
        self.config = vr.RenderConfig(output=str(self.root/'out.avi'), end=self.frames-1, fps=24,
                                      width=642, height=482, panels=[vr.PanelSpec(), vr.PanelSpec(camera=1,column=1)])

    def source_frames(self):
        images = {}
        for i, path in enumerate(self.paths):
            cap = cv2.VideoCapture(path)
            images[i] = cap.read()[1]
            cap.release()
        return images

    def fake_session(self):
        ims = []
        for camera in range(2):
            index = camera
            ims.append(SimpleNamespace(
                get_data=lambda m, f, c=index: (*self.data.xy[c, m, f], int(f in (0, self.frames-1))),
                imhist=SimpleNamespace(item=SimpleNamespace(getLevels=lambda c=index: [(15,75),(22,91)][c])),
                cap=Mock(), frame_ind=3, data=np.zeros((2,3,self.frames))))
        return SimpleNamespace(num_frames=self.frames, num_markers=2, fns=self.paths,
                               ims=ims, curr_marker=0, frame_slider=SimpleNamespace(value=lambda: 3),
                               td=SimpleNamespace(got_cal=True, data=self.data.xyz.transpose(0,2,1).copy(),
                                                  get_valid_inds=lambda marker: np.arange(self.frames)),
                               console_write=Mock())


class EngineTests(ExportFixture):
    def test_grids_exact_rectangles_gaps_and_spans(self):
        layouts = [(1,1),(1,2),(2,1),(2,2),(2,3)]
        for rows, cols in layouts:
            config = replace(self.config, rows=rows, columns=cols, gap=3,
                             panels=[vr.PanelSpec(row=r,column=c,camera=(r+c)%2)
                                     for r in range(rows) for c in range(cols)])
            compositor = vr.Compositor(config, self.data)
            try:
                canvas = compositor.draw(0, self.source_frames())
                self.assertEqual(canvas.shape, (482,642,3))
                rects = compositor.prepared['rectangles']
                self.assertEqual(rects[-1][0]+rects[-1][2], 642)
                self.assertEqual(rects[-1][1]+rects[-1][3], 482)
                if cols > 1:
                    gap_x = rects[0][2]
                    self.assertFalse(canvas[:,gap_x:gap_x+3].any())
            finally: compositor.close()
        config = replace(self.config, rows=2, columns=3, gap=5,
                         panels=[vr.PanelSpec(rowspan=2),vr.PanelSpec(column=1,colspan=2)])
        compositor = vr.Compositor(config,self.data)
        try:
            canvas = compositor.draw(0,self.source_frames())
            self.assertFalse(canvas[300:,250:].any())  # unoccupied bottom cells
        finally: compositor.close()

    def test_invalid_preflight_collects_errors(self):
        for panels in [[], [vr.PanelSpec(row=2)], [vr.PanelSpec(column=2)],
                       [vr.PanelSpec(colspan=3)], [vr.PanelSpec(),vr.PanelSpec()]]:
            with self.subTest(panels=panels), self.assertRaises(ValueError):
                vr.preflight(replace(self.config, panels=panels), self.data)
        config = replace(self.config, start=-1, fps=0, width=321,
                         camera_levels=[(80,20),None], panels=[vr.PanelSpec(crop_size=0,kind='crop')])
        with self.assertRaises(ValueError) as error: vr.preflight(config,self.data)
        for word in ['Frames','FPS','dimensions','brightness','crop size']:
            self.assertIn(word,str(error.exception))
        with self.assertRaisesRegex(ValueError,'source video'):
            vr.preflight(replace(self.config,output=self.paths[0],overwrite=True),self.data)

    def test_crop_padding_fixed_center_and_marker_validity(self):
        image = np.ones((5,5,3),np.uint8)*100
        crop = vr.crop_square_with_padding(image,np.array([0.,0.]),5)
        self.assertFalse(crop[:2].any()); self.assertFalse(crop[:,:2].any())
        np.testing.assert_array_equal(crop[2:,2:],image[:3,:3])
        config = replace(self.config, panels=[vr.PanelSpec(kind='crop',crop_mode='fixed',crop_size=20),
                                              vr.PanelSpec(kind='crop',camera=1,marker=2,column=1,crop_size=30)])
        prepared=vr.preflight(config,self.data)
        self.assertEqual(prepared['crops'][0][0],75)
        np.testing.assert_allclose(prepared['crops'][0][1],[36,30])
        compositor=vr.Compositor(config,self.data,prepared)
        with patch.object(vr,'crop_square_with_padding',wraps=vr.crop_square_with_padding) as cropping:
            compositor.draw(0,self.source_frames()); compositor.draw(4,self.source_frames())
            np.testing.assert_array_equal(cropping.call_args_list[0].args[1],cropping.call_args_list[2].args[1])
        compositor.close()
        missing=replace(self.data,xy=self.data.xy.copy()); missing.xy[0,0,2]=np.nan
        with self.assertRaisesRegex(ValueError,'valid range'):
            vr.preflight(config,missing)
        # Partial 3D data is allowed and never extrapolated.
        partial=replace(self.data,xyz=self.data.xyz.copy()); partial.xyz[0,0]=np.nan
        vr.preflight(replace(config,panels=[vr.PanelSpec(kind='3d')]),partial)

    def test_multiple_3d_views_colors_and_history(self):
        config=replace(self.config,panels=[vr.PanelSpec(kind='3d',markers=[2,1],trail=2),
                                          vr.PanelSpec(kind='3d',column=1,markers=[1],elevation=90,azimuth=-90),
                                          vr.PanelSpec(row=1,camera=0,highlight='circle',highlight_markers=[1,2])])
        compositor=vr.Compositor(config,self.data)
        try:
            canvas=compositor.draw(3,self.source_frames())
            self.assertEqual(canvas.shape,(482,642,3))
            first=compositor.tracks[0][0]; second=compositor.tracks[1][0]
            self.assertEqual(first.colors,['C0','C1']); self.assertEqual(second.colors,['C1'])
            np.testing.assert_array_equal(first.artists[0][0].get_data_3d()[0],self.data.xyz[1,2:4,0])
            self.assertEqual(second.figure.axes[0].elev,90)
            self.assertIsNone(first.figure.axes[0].get_legend())
            self.assertEqual(first.ground,self.data.xyz[:,:,2].min())
        finally: compositor.close()

    def test_codecs_reuse_cancel_and_release(self):
        real_open=vr.open_video
        for extension in ['avi','mp4']:
            opened=[]
            def open_counted(path):
                cap=Mock(wraps=real_open(path)); opened.append(cap); return cap
            config=replace(self.config,output=str(self.root/f'output.{extension}'),fps=17.5,
                           panels=[vr.PanelSpec(),vr.PanelSpec(column=1,camera=0),
                                   vr.PanelSpec(kind='crop',row=1,camera=0,crop_size=24)])
            with patch.object(vr,'open_video',side_effect=open_counted):
                result=vr.render_video(config,self.data)
            self.assertEqual(result.frames_written,self.frames)
            self.assertEqual(len(opened),1)
            self.assertEqual(opened[0].read.call_count,self.frames)
            opened[0].release.assert_called_once()
            cap=cv2.VideoCapture(config.output)
            try:
                self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),self.frames)
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS),17.5,places=2)
                self.assertEqual(cap.read()[1].shape,(482,642,3))
            finally: cap.release()
        opened=[]
        writers=[]
        real_writer=cv2.VideoWriter
        def writer_counted(*args):
            writer=Mock(wraps=real_writer(*args)); writers.append(writer); return writer
        with patch.object(vr,'open_video',side_effect=open_counted), \
             patch.object(vr.cv2,'VideoWriter',side_effect=writer_counted):
            result=vr.render_video(self.config,self.data,lambda done,*_: done<2)
        self.assertTrue(result.canceled); self.assertEqual(result.frames_written,2)
        for cap in opened: cap.release.assert_called_once()
        writers[0].release.assert_called_once()
        cap=cv2.VideoCapture(self.config.output)
        self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),2); cap.release()

    def test_five_panel_layout_and_3d_only(self):
        config=replace(self.config,rows=2,columns=3,gap=3,panels=[
            vr.PanelSpec(),vr.PanelSpec(camera=1,column=1),
            vr.PanelSpec(kind='crop',camera=0,column=2,crop_size=32),
            vr.PanelSpec(kind='3d',row=1,colspan=2,markers=[1,2]),
            vr.PanelSpec(kind='crop',camera=1,row=1,column=2,crop_size=32)])
        compositor=vr.Compositor(config,self.data)
        try:
            for frame in range(self.frames):
                canvas=compositor.draw(frame,self.source_frames())
                self.assertEqual(canvas.shape,(482,642,3))
        finally: compositor.close()
        only=replace(config,rows=1,columns=1,panels=[vr.PanelSpec(kind='3d')])
        with patch.object(vr,'open_video') as opening:
            result=vr.render_video(only,self.data)
        opening.assert_not_called()
        self.assertEqual(result.frames_written,self.frames)

    def test_failure_closes_captures_and_writer(self):
        captures=[]; writers=[]
        real_open=vr.open_video; real_writer=cv2.VideoWriter
        def open_counted(path):
            capture=Mock(wraps=real_open(path)); captures.append(capture); return capture
        def writer_counted(*args):
            writer=Mock(wraps=real_writer(*args)); writers.append(writer); return writer
        with patch.object(vr,'open_video',side_effect=open_counted), \
             patch.object(vr.cv2,'VideoWriter',side_effect=writer_counted), \
             patch.object(vr.Compositor,'draw',side_effect=ValueError('injected failure')):
            with self.assertRaisesRegex(ValueError,'injected'):
                vr.render_video(self.config,self.data)
        for cap in captures: cap.release.assert_called_once()
        writers[0].release.assert_called_once()


class DialogTests(ExportFixture):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def dialog(self):
        settings=QtCore.QSettings(str(self.root/'settings.ini'),QtCore.QSettings.IniFormat)
        with patch('video_export_dialog.QtCore.QSettings',return_value=settings):
            dialog=VideoExportDialog(self.fake_session())
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_presets_brightness_validation_and_layout_roundtrip(self):
        dialog=self.dialog()
        self.assertEqual(dialog.config().camera_levels,[(15,75),(22,91)])
        for preset in ['Cameras side by side','Cameras above 3D','Marker crops above 3D','3D only']:
            dialog.preset.setCurrentText(preset)
            vr.preflight(dialog.config(),dialog.data)
            self.assertTrue(dialog.export_button.isEnabled())
        dialog.preset.setCurrentText('Cameras above 3D')
        for camera,(mode,low,high) in enumerate(dialog.level_controls):
            mode.setCurrentText('Raw'); self.assertIsNone(dialog.config().camera_levels[camera])
            mode.setCurrentText('Custom'); low.setValue(5+camera); high.setValue(80+camera)
            self.assertEqual(dialog.config().camera_levels[camera],(5+camera,80+camera))
        saved=json.loads(json.dumps(dialog.presentation()))
        dialog.rows.setValue(3); dialog.restore_layout(saved)
        self.assertEqual(dialog.presentation(),saved)
        self.assertNotIn('paths',saved); self.assertNotIn('output',saved)
        dialog.panel_list.setCurrentRow(1); dialog.place[1].setValue(1)
        self.assertFalse(dialog.export_button.isEnabled())
        self.assertIn('overlap',dialog.summary.text())
        self.assertEqual(dialog.preset.currentText(),'Custom')
        dialog.show(); self.app.processEvents()
        dialog.grab().save('/tmp/jink-export-dialog.png')
        dialog.hide()

    def test_session_snapshot_and_cli_gui_equivalent_movie(self):
        dialog=self.dialog()
        snapshot=dialog.data
        np.testing.assert_array_equal(snapshot.xy,self.data.xy)
        np.testing.assert_array_equal(snapshot.xyz,self.data.xyz)
        st=dialog.st_win
        st.ims[0].cap.set.assert_not_called(); st.ims[1].cap.set.assert_not_called()
        dialog.width.setValue(640); dialog.height.setValue(480)
        dialog.playback_fps.setValue(24); dialog.preset.setCurrentText('Cameras above 3D')
        dialog.panel_list.setCurrentRow(2)
        dialog.markers.item(1).setCheckState(QtCore.Qt.Checked)
        dialog.trail.setValue(2)
        dialog.output_file.setText(str(self.root/'gui.avi'))
        np.save(self.root/'3d.npy',self.data.xyz.transpose(0,2,1))
        raw=np.zeros((2,2,3,self.frames))
        for camera in range(2):
            raw[camera,:,:2,:]=self.data.xy[camera].transpose(0,2,1)
            raw[camera,:,2,:]=1
        np.save(self.root/'2d.npy',raw)
        args=SimpleNamespace(left=self.paths[0],right=self.paths[1],left_levels=(15,75),right_levels=(22,91),
            data=self.root/'3d.npy',observations=self.root/'2d.npy',markers=[1,2],start=0,end=5,
            fps=24,capture_fps=500,width=640,height=480,trail=2,ground_z=None,elevation=25,azimuth=-60,
            units='calibration units',highlight='none',radius=20,output=self.root/'cli.avi')
        with contextlib.redirect_stdout(io.StringIO()): cli.render(args)
        dialog.export()
        self.assertIn('Saved 6 frames',dialog.summary.text())
        c1=cv2.VideoCapture(str(args.output)); c2=cv2.VideoCapture(dialog.output_file.text())
        try:
            for _ in range(self.frames):
                ok1,f1=c1.read();ok2,f2=c2.read()
                self.assertTrue(ok1 and ok2)
                np.testing.assert_array_equal(f1,f2)
        finally: c1.release(); c2.release()
        self.assertEqual(st.frame_slider.value(),3)
        self.assertEqual(st.ims[0].imhist.item.getLevels(),(15,75))
        np.testing.assert_array_equal(st.td.data,self.data.xyz.transpose(0,2,1))

    def test_snapshot_uses_jink_interpolation_without_extrapolation(self):
        from scipy.interpolate import InterpolatedUnivariateSpline
        st=self.fake_session()
        tree=ast.parse(Path('jink3d.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Imframe')
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_data')
        namespace={'np':np}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'jink3d.py','exec'),namespace)
        for im in st.ims:
            im.data[:,0,1]=10; im.data[:,0,4]=40
            im.data[:,1,1]=20; im.data[:,1,4]=50
            im.data[:,2,[1,4]]=1
            im.interp=[[InterpolatedUnivariateSpline([1,4],[10,40],k=1,ext='raise'),
                        InterpolatedUnivariateSpline([1,4],[20,50],k=1,ext='raise')] for _ in range(2)]
            im.get_data=lambda m,f,view=im: namespace['get_data'](view,m,f)
        st.td.get_valid_inds=lambda marker: np.arange(1,5)
        data=session_data(st)
        np.testing.assert_allclose(data.xy[:,:,2],np.tile([20,30],(2,2,1)))
        self.assertTrue(np.isnan(data.xy[:,:,[0,5]]).all())
        self.assertTrue(np.isnan(data.xyz[:,[0,5]]).all())
        self.assertEqual(st.ims[0].data[0,0,2],0)  # snapshot did not fill or mutate data
        with self.assertRaisesRegex(ValueError,'valid range: 1–4'):
            vr.preflight(replace(self.config,panels=[vr.PanelSpec(kind='crop')]),data)

    def test_malformed_layout_is_transactional(self):
        dialog=self.dialog()
        original=dialog.presentation()
        for field,value in [('kind','unsupported'),('camera',5),('row',2.5),('radius',-1),('markers',[99])]:
            invalid=json.loads(json.dumps(original))
            invalid['panels'][0][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                dialog.restore_layout(invalid)
            self.assertEqual(dialog.presentation(),original)

    def test_dialog_cancel_preserves_live_state(self):
        dialog=self.dialog()
        original=dialog.st_win.td.data.copy()
        class CancelProgress:
            def __init__(self,*args): self.done=0
            def setWindowTitle(self,*a): pass
            def setWindowModality(self,*a): pass
            def setMinimumDuration(self,*a): pass
            def setLabelText(self,*a): pass
            def setValue(self,value): self.done=value
            def wasCanceled(self): return self.done>=2
            def close(self): pass
        with patch('video_export_dialog.W.QProgressDialog',CancelProgress): dialog.export()
        self.assertIn('canceled after 2',dialog.summary.text())
        self.assertFalse(dialog.rendering)
        self.assertTrue(dialog.export_button.isEnabled())
        self.assertEqual(dialog.st_win.frame_slider.value(),3)
        for im in dialog.st_win.ims: im.cap.set.assert_not_called()
        np.testing.assert_array_equal(dialog.st_win.td.data,original)


if __name__ == '__main__': unittest.main()
