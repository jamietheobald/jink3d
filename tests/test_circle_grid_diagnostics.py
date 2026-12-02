import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2 as cv
import numpy as np
from PyQt5 import QtWidgets, QtCore, QtGui
import circle_grid_diagnostics as diag


def source_functions(*names, extra=None):
    tree=ast.parse(Path('jink3d.py').read_text())
    nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
    ns=dict(vars(diag),QtWidgets=QtWidgets,QtCore=QtCore,QtGui=QtGui)
    ns.update(extra or {})
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'jink3d.py','exec'),ns)
    return ns


def candidates():
    names=['circle_grid_detection_candidates','_circle_grid_points_symmetric',
           '_circle_grid_points_asymmetric_equal','_circle_grid_points_alternating']
    return source_functions(*names)['circle_grid_detection_candidates']


def board(ellipse=False, light=False):
    image=np.full((220,280),0 if light else 255,np.uint8)
    for y in range(40,200,40):
        for x in range(40,240,40):
            color=255 if light else 0
            if ellipse: cv.ellipse(image,(x,y),(14,2),0,0,360,color,-1)
            else: cv.circle(image,(x,y),9,color,-1)
    return image


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.candidates=candidates()(5,4,10,grid_type='symmetric')

    def test_transposed_topology_ordering_and_spacing(self):
        helpers=source_functions('_circle_grid_points_asymmetric_equal','_circle_grid_points_alternating')
        for first,second in [(5,6),(6,5)]:
            options=candidates()(5,8,10,grid_type='asymmetric',first_row_count=first,second_row_count=second)
            self.assertEqual(options[0]['pattern_size'],(4,11))
            self.assertEqual(options[1]['pattern_size'],(4,11))
            self.assertFalse(options[0]['flags'] & cv.CALIB_CB_CLUSTERING)
            self.assertTrue(options[1]['flags'] & cv.CALIB_CB_CLUSTERING)
            obj=options[0]['object_points']
            self.assertEqual(obj.shape,(44,3))
            step = 10 / np.sqrt(2)
            np.testing.assert_array_equal(obj,helpers['_circle_grid_points_asymmetric_equal'](4,11,step))
            # A rigid 90-degree rotation and translation recover the physical
            # alternating rows, but their array ordering must not be substituted.
            physical=helpers['_circle_grid_points_alternating'](first,second,8,step)
            rotated=np.column_stack((obj[:,1],7*step-obj[:,0],obj[:,2])) if first==5 else np.column_stack((10*step-obj[:,1],obj[:,0],obj[:,2]))
            self.assertEqual(set(map(tuple,np.rint(rotated/step))),set(map(tuple,np.rint(physical/step))))
            np.testing.assert_allclose(np.linalg.norm(obj[1]-obj[0]),2*step)
            np.testing.assert_allclose(np.linalg.norm(obj[4]-obj[0]),10)
            self.assertTrue(any(c['pattern_size']==(11,4) and 'row pairs' in c['name'] for c in options))
        for rows,first,second in [(7,5,6),(8,5,5),(8,4,6)]:
            options=candidates()(5,rows,10,grid_type='asymmetric',first_row_count=first,second_row_count=second)
            self.assertFalse(any('transpose' in c['name'] for c in options))

    def test_transposed_grid_succeeds_and_diagnostics_cover_each_scale(self):
        options=candidates()(5,8,20,grid_type='asymmetric',first_row_count=5,second_row_count=6)
        physical=source_functions('_circle_grid_points_alternating')['_circle_grid_points_alternating'](5,6,8,20)
        image=np.full((220,280),255,np.uint8)
        for point in physical[:,:2]+[40,40]:
            cv.circle(image,tuple(point.astype(int)),6,0,-1)
        result=diag.detect_circle_grid_diagnostics(image,options)
        self.assertEqual(result['best']['pattern_size'],(4,11))
        self.assertEqual(result['best']['centers'],44)
        self.assertEqual(result['best']['scale'],1)
        for scale in [1,2,4]:
            for clustering in [False,True]:
                matches=[a for a in result['attempts'] if a['pattern_size']==(4,11) and
                         a['scale']==scale and a['clustering']==clustering and a['detector']=='default']
                self.assertEqual(len(matches),1)
                self.assertIsNone(matches[0]['error'])
                self.assertEqual(matches[0]['expected'],44)

    def test_synthetic_native_counts_stats_and_complete_grid(self):
        image=board()
        result=diag.detect_circle_grid_diagnostics(image,self.candidates,offset=(12,23))
        self.assertEqual(len(result['passes']),9)
        self.assertEqual(len(result['attempts']),18)
        for p in result['passes']:
            self.assertEqual(p['count'],20 if p['detector']!='light' else 0)
            if p['count']:
                self.assertTrue(15 < p['source_diameter'][1] < 22)
                np.testing.assert_allclose(p['extent'],[160,120],atol=1)
        self.assertTrue(result['best']['found'])
        self.assertEqual(result['best']['expected'],20)
        np.testing.assert_array_equal(result['detection_image'],image)
        np.testing.assert_allclose(result['source_centers'],result['best']['image_centers']+[12,23])
        text=diag.summarize_circle_diagnostics(result)
        for term in ['not guaranteed','diameter','extent','clustering=yes','expected 20','FOUND 20']:
            self.assertIn(term,text)
        np.testing.assert_array_equal(image,board())

    def test_ellipses_and_light_polarity(self):
        elliptical=board(ellipse=True)
        self.assertEqual(len(diag.make_circle_blob_detector('default').detect(elliptical)),0)
        self.assertEqual(len(diag.make_circle_blob_detector('dark').detect(elliptical)),20)
        self.assertEqual(len(diag.make_circle_blob_detector('light').detect(board(light=True))),20)
        result=diag.detect_circle_grid_diagnostics(elliptical,self.candidates)
        self.assertTrue(any(p['count']==20 and p['detector']=='dark' for p in result['passes']))
        self.assertIn('default detector may reject',diag.interpret_circle_diagnostics(result))

    def test_perspective_distortion_reports_without_crashing(self):
        src=np.float32([[0,0],[279,0],[279,219],[0,219]])
        for height in [160,60,20]:
            dst=np.float32([[60,20],[220,20],[279,height+20],[0,height+20]])
            warped=cv.warpPerspective(board(),cv.getPerspectiveTransform(src,dst),(280,220),borderValue=255)
            result=diag.detect_circle_grid_diagnostics(warped,self.candidates)
            self.assertEqual(len(result['passes']),9)
            self.assertEqual(len(result['attempts']),18)
            self.assertIn('Candidate results',diag.summarize_circle_diagnostics(result))

    def test_permissive_parameters_scale_in_source_units(self):
        with patch.object(cv,'SimpleBlobDetector_create') as create:
            for scale in [1,2,4]:
                diag.make_circle_blob_detector('dark',scale)
                p=create.call_args.args[0]
                self.assertEqual(p.minArea,5*scale**2)
                self.assertEqual(p.maxArea,50000*scale**2)
                self.assertEqual(p.minDistBetweenBlobs,3*scale)
                self.assertFalse(p.filterByCircularity)
                self.assertFalse(p.filterByConvexity)
                self.assertFalse(p.filterByInertia)

    def test_all_candidates_scales_and_coordinate_mapping(self):
        options=candidates()(5,8,10,grid_type='asymmetric',first_row_count=5,second_row_count=6)
        for target_scale in (1,2,4):
            def grid(image,pattern_size,flags,**kwargs):
                n=len(options[0]['object_points'])
                if image.shape[0]==20*target_scale and 'blobDetector' in kwargs and flags & cv.CALIB_CB_CLUSTERING:
                    return True,np.full((n,1,2),[4*target_scale,6*target_scale],np.float32)
                return False,None
            with patch.object(cv,'findCirclesGrid',side_effect=grid) as find, \
                 patch.object(diag,'make_circle_blob_detector',return_value=Mock(detect=Mock(return_value=[]))):
                result=diag.detect_circle_grid_diagnostics(np.zeros((20,30),np.uint8),options,offset=(10,15))
            self.assertEqual(find.call_count,9*len(options))
            self.assertEqual(result['best']['scale'],target_scale)
            np.testing.assert_array_equal(result['source_centers'][0,0],[14,21])
            # Default grid calls omit blobDetector altogether.
            self.assertNotIn('blobDetector',find.call_args_list[0].kwargs)
            if target_scale>1: self.assertIn('upsampling',diag.interpret_circle_diagnostics(result))
            self.assertEqual({a['expected'] for a in result['attempts']},{44,48,88})

    def test_failure_stages_and_blob_overlay(self):
        with patch.object(cv,'findCirclesGrid',return_value=(False,None)):
            result=diag.detect_circle_grid_diagnostics(board(ellipse=True),self.candidates)
        self.assertIsNone(result['best']);self.assertIsNone(result['source_centers'])
        self.assertEqual(result['preview_pass']['detector'],'dark')
        self.assertEqual(result['preview_pass']['count'],20)
        self.assertIn('grid organization or pattern geometry',diag.interpret_circle_diagnostics(result))
        rgb=cv.cvtColor(result['detection_image'],cv.COLOR_GRAY2BGR)
        self.assertTrue(np.any(result['annotated']!=rgb))
        # Magenta rings have red and blue components and no green.
        colored=result['annotated']
        self.assertTrue(np.any((colored[:,:,0]>150)&(colored[:,:,2]>150)&(colored[:,:,1]<100)))
        empty=diag.detect_circle_grid_diagnostics(np.full((100,100),255,np.uint8),self.candidates)
        self.assertIn('blob detection or ROI clipping',diag.interpret_circle_diagnostics(empty))

    def test_opencv_error_and_wrong_center_count_are_recorded(self):
        with patch.object(cv,'findCirclesGrid',side_effect=cv.error('test error')):
            result=diag.detect_circle_grid_diagnostics(board(),self.candidates)
        self.assertEqual(sum(a['error'] is not None for a in result['attempts']),18)
        with patch.object(cv,'findCirclesGrid',return_value=(True,np.zeros((19,1,2),np.float32))):
            result=diag.detect_circle_grid_diagnostics(board(),self.candidates)
        self.assertIsNone(result['best'])
        self.assertIn('returned 19, expected 20',result['attempts'][0]['error'])

    def test_roi_margins_clipping_and_full_image(self):
        image=board()
        full,rect=diag.diagnostic_roi(image)
        self.assertIs(full,image);self.assertEqual(rect,(0,0,280,220))
        for bounds,margin,expected in [(((31,210),(31,170)),False,(31,31,210,170)),
                                       (((31,210),(31,170)),True,(16,16,225,185)),
                                       (((0,210),(0,170)),True,(0,0,225,185)),
                                       (((-100,500),(-100,500)),True,(0,0,280,220))]:
            roi,rect=diag.diagnostic_roi(image,bounds,margin)
            self.assertEqual(rect,expected)
            x0,y0,x1,y1=rect
            np.testing.assert_array_equal(roi,image[y0:y1,x0:x1])
        with self.assertRaises(ValueError):diag.diagnostic_roi(image,((300,400),(0,100)))

    def test_test_preprocessing_matches_selected_mode_and_returns_source_coordinates(self):
        function_names=['_detect_circle_grid_in_imframe','calibration_detection_image','_opencv_image_points']
        base=dict(circle_grid_detection_candidates=candidates(),find_circle_grid_with_candidates=Mock(return_value=(False,None,None)))
        ns=source_functions(*function_names,extra=base)
        frame=np.full((80,100,3),45,np.uint8)
        im=SimpleNamespace(cap=Mock(),imhist=SimpleNamespace(item=SimpleNamespace(getLevels=lambda:(15,75))),
                           imview=Mock(),parent=Mock())
        im.parent.ims=[im]
        im.cap.read.return_value=(True,frame)
        im.imview.getView.return_value.viewRange.return_value=((20,80),(20,60))
        im.calibration_detection_image=lambda *a,**kw: ns['calibration_detection_image'](im,*a,**kw)
        dialog=SimpleNamespace(_pixmap_from_bgr=lambda image:image,detection_preview=SimpleNamespace(summary=Mock()))
        for adjusted in (True,False):
            for use_roi in (True,False):
                for detailed in (True,False):
                    settings=dict(squares_x=5,squares_y=4,square_len=10,circle_grid_type='symmetric',
                                  use_roi=use_roi,use_display_levels=adjusted,circle_diagnostics=detailed)
                    with patch.object(cv,'findCirclesGrid',return_value=(False,None)), \
                         patch.object(diag,'make_circle_blob_detector',return_value=Mock(detect=Mock(return_value=[]))), \
                         patch.object(QtWidgets.QApplication,'processEvents'):
                        result=ns['_detect_circle_grid_in_imframe'](dialog,im,0,12,settings)
                    image=result['pixmap']
                    self.assertTrue(result['ok'])
                    expected=127 if adjusted else 45
                    np.testing.assert_array_equal(image,np.full_like(image,expected))
                    shape=(70,90,3) if use_roi and detailed else (40,60,3) if use_roi else (80,100,3)
                    self.assertEqual(image.shape,shape)
        np.testing.assert_array_equal(frame,np.full((80,100,3),45,np.uint8))

    def test_preview_displays_diagnostics_and_second_camera_survives_error(self):
        app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        tree=ast.parse(Path('jink3d.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CharucoDetectionPreview')
        ns=dict(QtWidgets=QtWidgets,QtCore=QtCore,QtGui=QtGui)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'jink3d.py','exec'),ns)
        preview=ns['CharucoDetectionPreview']()
        result=diag.detect_circle_grid_diagnostics(board(),self.candidates)
        convert=source_functions('_pixmap_from_bgr')['_pixmap_from_bgr']
        results=[dict(camera=i,ok=True,found=True,corner_count=20,expected_corners=20,
                      preview_description='1× default; symmetric',
                      diagnostics=f'Camera {i}\n'+diag.summarize_circle_diagnostics(result),
                      pixmap=convert(None,result['annotated'])) for i in range(2)]
        preview.set_results(results,board_type='circle_grid')
        self.assertFalse(preview.diagnostics_title.isHidden())
        self.assertIn('Camera 1',preview.details.toPlainText())
        self.assertIn('expected 20',preview.details.toPlainText())
        preview.resize(1000,700);preview.show();app.processEvents()
        preview.grab().save('/tmp/circle-diagnostic-widget.png')
        preview.close();preview.deleteLater()
        run=source_functions('_test_current_frame')['_test_current_frame']
        dialog=SimpleNamespace(_save_settings=Mock(), settings=lambda: {'board_type':'circle_grid'},
            circle_diagnostics=Mock(),circle_roi_margin=Mock(),
            st_win=SimpleNamespace(frame_slider=SimpleNamespace(value=lambda: 42),ims=[Mock(),Mock()]),
            _detect_circle_grid_in_imframe=Mock(side_effect=[cv.error('failure'),results[1]]),
            detection_preview=Mock())
        run(dialog)
        self.assertEqual(dialog._detect_circle_grid_in_imframe.call_count,2)
        shown=dialog.detection_preview.set_results.call_args.args[0]
        self.assertFalse(shown[0]['ok']);self.assertTrue(shown[1]['ok'])

    def test_run_still_uses_production_detector_only(self):
        tree=ast.parse(Path('jink3d.py').read_text())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='get_circle_calibration')
        calls=[n.func.id for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
        self.assertIn('find_circle_grid_with_candidates',calls)
        self.assertNotIn('detect_circle_grid_diagnostics',calls)
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='find_circle_grid_with_candidates')
        self.assertNotIn('blobDetector',ast.unparse(node))


if __name__=='__main__': unittest.main()
