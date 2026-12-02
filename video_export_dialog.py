"""Jink's grid video-export dialog. Rendering lives in video_render, not Qt."""
import configparser
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as W

from video_io import default_recording_output
from video_render import PanelSpec, RenderConfig, RenderData, preflight, render_video


def session_data(st):
    """Snapshot current interpolations and reconstruction without seeking live videos."""
    count, frames = st.num_markers, st.num_frames
    xy = np.full((len(st.ims), count, frames, 2), np.nan)
    for camera, im in enumerate(st.ims):
        for marker in range(count):
            for frame in range(frames):
                xy[camera, marker, frame] = im.get_data(marker, frame)[:2]
    xyz = None
    if st.td.got_cal:
        xyz = np.full((count, frames, 3), np.nan)
        for marker in range(count):
            valid = np.asarray(st.td.get_valid_inds(marker), dtype=int)
            valid = valid[(valid >= 0) & (valid < frames)]
            xyz[marker, valid] = st.td.data[marker][:, valid].T
        xyz[~np.isfinite(xyz).all(axis=2)] = np.nan
    return RenderData(list(st.fns), frames, list(range(1, count + 1)), xyz, xy)


def current_levels(im):
    low, high = map(float, im.imhist.item.getLevels())
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError('Current Jink brightness levels require finite lower < upper.')
    return low, high


def acquisition_fps(paths):
    values = []
    for path in paths:
        parser = configparser.ConfigParser()
        try:
            parser.read(Path(path).with_suffix('.cfg'))
            values.append(parser.getfloat('Record', 'fps'))
        except (ValueError, configparser.Error, OSError):
            return None
    if values and np.isfinite(values).all() and min(values) > 0 and np.allclose(values, values[0]):
        return values[0]
    return None


def preset_panels(name, marker=1, defaults=None, crop_size=256):
    settings = dict(defaults or {})
    def track(**placement):
        return PanelSpec(kind='3d', markers=[marker], **settings, **placement)
    if name == '3D only':
        return 1, 1, [track()]
    if name == 'Cameras side by side':
        return 1, 2, [PanelSpec(camera=0), PanelSpec(camera=1, column=1)]
    cropped = name == 'Marker crops above 3D'
    cameras = [PanelSpec(kind='crop' if cropped else 'camera', camera=i, column=i,
                         marker=marker, crop_size=crop_size) for i in range(2)]
    return 2, 2, cameras + [track(row=1, colspan=2)]


class LayoutPreview(W.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(160)
        self.rows, self.columns, self.panels, self.selected = 2, 2, [], -1

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor('#15191e'))
        area = QtCore.QRectF(self.rect().adjusted(8, 8, -8, -8))
        w, h = area.width() / self.columns, area.height() / self.rows
        painter.setPen(QtGui.QColor('#555d65'))
        for r in range(self.rows):
            for c in range(self.columns):
                painter.drawRect(QtCore.QRectF(area.x()+c*w, area.y()+r*h, w, h))
        for index, panel in enumerate(self.panels):
            rect = QtCore.QRectF(area.x()+panel.column*w, area.y()+panel.row*h,
                                 panel.colspan*w, panel.rowspan*h).intersected(area)
            if rect.isEmpty():
                continue
            painter.fillRect(rect.adjusted(2, 2, -2, -2), QtGui.QColor('#315c80' if index == self.selected else '#29333e'))
            painter.setPen(QtGui.QColor('#d9e5ef'))
            label = '3D' if panel.kind == '3d' else f'C{panel.camera + 1}'
            if panel.kind == 'crop':
                label += f' M{panel.marker}'
            painter.drawText(rect, QtCore.Qt.AlignCenter, label)


class VideoExportDialog(W.QDialog):
    def __init__(self, st_win, parent=None):
        super().__init__(parent)
        self.st_win = st_win
        self.data = session_data(st_win)
        self.qsettings = QtCore.QSettings('TheobaldLab', 'Jink3D')
        self.updating = True
        self.rendering = False
        self.panels = []
        self.setWindowTitle('Export video')
        self.resize(1080, 860)
        outer = W.QVBoxLayout(self)
        columns = W.QHBoxLayout()
        outer.addLayout(columns, 1)
        left_widget = W.QWidget()
        left = W.QVBoxLayout(left_widget)
        left.setContentsMargins(0, 0, 6, 0)
        left_scroll = W.QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_widget)
        left_scroll.setMinimumWidth(380)
        left_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        columns.addWidget(left_scroll, 2)
        right = W.QVBoxLayout()
        columns.addLayout(right, 3)

        output, form = self.group('OUTPUT', left)
        source = Path(st_win.fns[0]).absolute()
        self.output_file = W.QLineEdit(default_recording_output(source, 'rendered', '.avi'))
        self.output_file.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        self.output_file.setMinimumWidth(100)
        self.output_file.setToolTip(self.output_file.text())
        self.output_file.textChanged.connect(self.output_file.setToolTip)
        browse = W.QPushButton('Browse…')
        browse.clicked.connect(self.browse)
        form.addRow('Output file', self.row(self.output_file, browse))
        full_path = W.QLabel(self.output_file.text())
        full_path.setTextFormat(QtCore.Qt.PlainText)
        full_path.setWordWrap(True)
        full_path.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.output_file.textChanged.connect(full_path.setText)
        form.addRow(full_path)
        self.start_frame = self.integer(0, self.data.num_frames-1, 0)
        self.end_frame = self.integer(0, self.data.num_frames-1, self.data.num_frames-1)
        form.addRow('Frames (inclusive)', self.row(self.start_frame, W.QLabel('to'), self.end_frame))
        acquired = acquisition_fps(st_win.fns)
        self.playback_fps = self.number(.000001, 1e9, acquired or 30, 6)
        self.capture_fps = self.number(.000001, 1e9, acquired or 500, 6)
        form.addRow('Playback FPS', self.playback_fps)
        form.addRow('Capture FPS', self.capture_fps)
        self.capture_fps.setToolTip('Original recording rate; elapsed time = source frame / Capture FPS.')
        self.width = self.integer(320, 16384, 1280)
        self.height = self.integer(320, 16384, 960)
        self.width.setSingleStep(2); self.height.setSingleStep(2)
        form.addRow('Width × height', self.row(self.width, W.QLabel('×'), self.height))
        self.gap = self.integer(0, 1000, 0)
        form.addRow('Panel gap (px)', self.gap)

        _, form = self.group('CAMERA DISPLAY', left)
        self.level_controls = []
        for camera, im in enumerate(st_win.ims):
            mode = self.combo(['Raw', 'Current Jink levels', 'Custom'])
            mode.setCurrentIndex(1)
            try:
                low, high = current_levels(im)
            except ValueError:
                low, high = 0, 255
                mode.setCurrentIndex(0)
            lower = self.number(-1e12, 1e12, low, 4)
            upper = self.number(-1e12, 1e12, high, 4)
            form.addRow(f'Camera {camera + 1}', mode)
            form.addRow('Lower / upper', self.row(lower, upper))
            self.level_controls.append((mode, lower, upper))
            mode.currentIndexChanged.connect(lambda _, c=camera: self.level_mode_changed(c))

        _, form = self.group('3D DEFAULTS (new panels)', left)
        self.default_elevation = self.number(-360, 360, 25)
        self.default_azimuth = self.number(-360, 360, -60)
        self.default_trail = self.integer(0, 1000000000, 0)
        self.default_units = W.QLineEdit('calibration units')
        form.addRow('Elevation / azimuth', self.row(self.default_elevation, self.default_azimuth))
        form.addRow('Trail (0 = all)', self.default_trail)
        form.addRow('Units', self.default_units)
        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        left.addWidget(self.summary)
        left.addStretch()

        preset_row = W.QHBoxLayout()
        self.preset = self.combo(['Custom', 'Cameras side by side', 'Cameras above 3D',
                                  'Marker crops above 3D', '3D only'])
        preset_row.addWidget(W.QLabel('Preset'))
        preset_row.addWidget(self.preset, 1)
        save = W.QPushButton('Save layout…'); load = W.QPushButton('Load layout…')
        save.clicked.connect(self.save_layout); load.clicked.connect(self.load_layout)
        preset_row.addWidget(save); preset_row.addWidget(load)
        right.addLayout(preset_row)
        self.rows = self.integer(1, 6, 2); self.columns = self.integer(1, 6, 2)
        right.addWidget(self.row(W.QLabel('Rows'), self.rows, W.QLabel('Columns'), self.columns))
        self.preview = LayoutPreview()
        right.addWidget(self.preview)
        self.panel_list = W.QListWidget()
        self.panel_list.setMaximumHeight(130)
        right.addWidget(self.panel_list)
        add = W.QPushButton('Add panel'); remove = W.QPushButton('Remove panel')
        add.clicked.connect(self.add_panel); remove.clicked.connect(self.remove_panel)
        right.addWidget(self.row(add, remove))

        editor_widget = W.QWidget()
        editor_layout = W.QVBoxLayout(editor_widget)
        editor_layout.setContentsMargins(0, 0, 0, 0)
        self.editor, form = self.group('SELECTED PANEL', editor_layout)
        self.kind = self.combo(['Camera view', 'Marker-centered camera view', '3D reconstruction'])
        form.addRow('Content', self.kind)
        self.place = [self.integer(1, 6, 1) for _ in range(4)]
        form.addRow('Row / column', self.row(*self.place[:2]))
        form.addRow('Row span / col span', self.row(*self.place[2:]))
        self.camera_group, camera_form = self.group('Camera', editor_layout)
        self.camera = self.combo(['Camera 1', 'Camera 2'])
        camera_form.addRow('Source', self.camera)
        self.crop_group, crop_form = self.group('Marker crop', editor_layout)
        self.marker = self.integer(1, st_win.num_markers, 1)
        self.crop_mode = self.combo(['Follow marker', 'Fixed trajectory view'])
        self.crop_size = self.integer(1, 16384, 256)
        crop_form.addRow('Marker', self.marker)
        crop_form.addRow('Behavior', self.crop_mode)
        crop_form.addRow('Source crop (px)', self.crop_size)
        self.highlight_group, highlight_form = self.group('Camera highlighting', editor_layout)
        self.highlight = self.combo(['None', 'Dot', 'Circle'])
        self.radius = self.integer(1, 4096, 20)
        self.highlight_markers = self.marker_list()
        highlight_form.addRow('Highlight', self.highlight)
        highlight_form.addRow('Markers', self.highlight_markers)
        highlight_form.addRow('Circle radius (output px)', self.radius)
        self.three_d_group, three_d_form = self.group('3D reconstruction', editor_layout)
        self.markers = self.marker_list()
        self.elevation = self.number(-360, 360, 25)
        self.azimuth = self.number(-360, 360, -60)
        self.trail = self.integer(0, 1000000000, 0)
        self.ground_mode = self.combo(['Automatic (lowest selected Z)', 'Custom'])
        self.ground = self.number(-1e12, 1e12, 0, 6)
        self.units = W.QLineEdit('calibration units')
        three_d_form.addRow('Markers', self.markers)
        three_d_form.addRow('Elevation / azimuth', self.row(self.elevation, self.azimuth))
        three_d_form.addRow('Trail (0 = all history)', self.trail)
        three_d_form.addRow('Ground Z', self.ground_mode)
        three_d_form.addRow('Custom Z', self.ground)
        three_d_form.addRow('Units', self.units)
        self.panel_summary = W.QLabel()
        self.panel_summary.setWordWrap(True)
        editor_layout.addWidget(self.panel_summary)
        editor_layout.addStretch()
        scroll = W.QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(editor_widget)
        right.addWidget(scroll, 1)

        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Close)
        self.export_button = buttons.addButton('Export', W.QDialogButtonBox.ActionRole)
        self.export_button.clicked.connect(self.export)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        self.panel_list.currentRowChanged.connect(self.select_panel)
        self.preset.currentIndexChanged.connect(self.apply_preset)
        self.property_controls = [self.kind, *self.place, self.camera, self.marker, self.crop_mode,
                                  self.crop_size, self.highlight, self.radius, self.highlight_markers,
                                  self.markers, self.elevation, self.azimuth, self.trail,
                                  self.ground_mode, self.ground, self.units]
        for control in self.property_controls:
            self.connect_change(control, self.edit_panel)
        globals_ = [self.output_file, self.start_frame, self.end_frame, self.playback_fps,
                    self.capture_fps, self.width, self.height, self.rows, self.columns, self.gap]
        for mode, low, high in self.level_controls:
            globals_.extend([mode, low, high])
        for control in globals_:
            self.connect_change(control, self.refresh)
        self.rows.valueChanged.connect(self.mark_custom)
        self.columns.valueChanged.connect(self.mark_custom)
        self.updating = False
        self.preset.setCurrentText('Cameras above 3D' if self.data.xyz is not None else 'Cameras side by side')
        try:
            stored = self.qsettings.value('video_export/layout_v1', '')
            if stored:
                self.restore_layout(json.loads(stored))
        except (ValueError, TypeError, KeyError):
            pass  # Ignore stale preferences; the built-in preset remains usable.
        for camera in range(len(self.level_controls)):
            self.level_mode_changed(camera)
        self.refresh()

    @staticmethod
    def integer(low, high, value):
        widget = W.QSpinBox(); widget.setRange(low, high); widget.setValue(value)
        widget.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        widget.setMinimumWidth(65)
        return widget

    @staticmethod
    def number(low, high, value, decimals=2):
        widget = W.QDoubleSpinBox(); widget.setDecimals(decimals); widget.setRange(low, high); widget.setValue(value)
        widget.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        widget.setMinimumWidth(65)
        return widget

    @staticmethod
    def combo(items):
        widget = W.QComboBox(); widget.addItems(items)
        return widget

    @staticmethod
    def row(*widgets):
        widget = W.QWidget(); layout = W.QHBoxLayout(widget); layout.setContentsMargins(0, 0, 0, 0)
        for item in widgets:
            layout.addWidget(item)
        return widget

    @staticmethod
    def group(title, layout):
        box = W.QGroupBox(title); form = W.QFormLayout(box); layout.addWidget(box)
        return box, form

    @staticmethod
    def connect_change(widget, slot):
        for signal in ('valueChanged', 'currentIndexChanged', 'textChanged', 'itemChanged'):
            if hasattr(widget, signal):
                getattr(widget, signal).connect(slot)
                return

    def marker_list(self):
        widget = W.QListWidget(); widget.setMaximumHeight(85)
        for marker in self.data.marker_ids:
            item = W.QListWidgetItem(f'Marker {marker}', widget)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked if marker == 1 else QtCore.Qt.Unchecked)
        return widget

    def checked(self, widget):
        return [i+1 for i in range(widget.count()) if widget.item(i).checkState() == QtCore.Qt.Checked]

    def set_checked(self, widget, markers):
        for i in range(widget.count()):
            widget.item(i).setCheckState(QtCore.Qt.Checked if i+1 in markers else QtCore.Qt.Unchecked)

    def defaults(self):
        return dict(elevation=self.default_elevation.value(), azimuth=self.default_azimuth.value(),
                    trail=self.default_trail.value(), units=self.default_units.text())

    def mark_custom(self, *args):
        if not self.updating:
            self.preset.blockSignals(True); self.preset.setCurrentIndex(0); self.preset.blockSignals(False)

    def apply_preset(self, *args):
        if self.updating or self.preset.currentIndex() == 0:
            return
        name = self.preset.currentText()
        rows, cols, panels = preset_panels(name, self.marker.value(), self.defaults(), self.crop_size.value())
        self.updating = True
        self.rows.setValue(rows); self.columns.setValue(cols)
        self.panels = panels
        self.updating = False
        self.rebuild_list(0)

    def rebuild_list(self, selected):
        self.panel_list.blockSignals(True)
        self.panel_list.clear()
        for panel in self.panels:
            self.panel_list.addItem(panel.label)
        self.panel_list.setCurrentRow(selected)
        self.panel_list.blockSignals(False)
        self.select_panel(selected)
        self.refresh()

    def select_panel(self, index):
        if self.updating:
            return
        self.updating = True
        valid = 0 <= index < len(self.panels)
        self.editor.setEnabled(valid)
        if valid:
            p = self.panels[index]
            self.kind.setCurrentIndex(['camera', 'crop', '3d'].index(p.kind))
            for widget, value in zip(self.place, [p.row+1, p.column+1, p.rowspan, p.colspan]):
                widget.setValue(value)
            self.camera.setCurrentIndex(p.camera); self.marker.setValue(p.marker)
            self.crop_mode.setCurrentIndex(0 if p.crop_mode == 'follow' else 1)
            self.crop_size.setValue(p.crop_size)
            self.highlight.setCurrentIndex(['none', 'dot', 'circle'].index(p.highlight))
            self.radius.setValue(p.radius)
            self.set_checked(self.highlight_markers, p.highlight_markers)
            self.set_checked(self.markers, p.markers)
            self.elevation.setValue(p.elevation); self.azimuth.setValue(p.azimuth)
            self.trail.setValue(p.trail); self.units.setText(p.units)
            self.ground_mode.setCurrentIndex(0 if p.ground_z is None else 1)
            self.ground.setValue(p.ground_z or 0)
        self.updating = False
        self.visibility()
        self.refresh()

    def visibility(self):
        valid = 0 <= self.panel_list.currentRow() < len(self.panels)
        camera = self.kind.currentIndex() != 2
        self.camera_group.setVisible(valid and camera)
        self.crop_group.setVisible(valid and self.kind.currentIndex() == 1)
        self.highlight_group.setVisible(valid and camera)
        self.three_d_group.setVisible(valid and not camera)
        self.highlight_markers.setEnabled(self.highlight.currentIndex() != 0)
        self.radius.setEnabled(self.highlight.currentIndex() == 2)
        self.ground.setEnabled(self.ground_mode.currentIndex() == 1)

    def edit_panel(self, *args):
        index = self.panel_list.currentRow()
        if self.updating or not 0 <= index < len(self.panels):
            return
        self.panels[index] = PanelSpec(
            kind=['camera', 'crop', '3d'][self.kind.currentIndex()],
            row=self.place[0].value()-1, column=self.place[1].value()-1,
            rowspan=self.place[2].value(), colspan=self.place[3].value(),
            camera=self.camera.currentIndex(), marker=self.marker.value(),
            crop_mode=['follow', 'fixed'][self.crop_mode.currentIndex()], crop_size=self.crop_size.value(),
            highlight=['none', 'dot', 'circle'][self.highlight.currentIndex()],
            highlight_markers=self.checked(self.highlight_markers), radius=self.radius.value(),
            markers=self.checked(self.markers), elevation=self.elevation.value(), azimuth=self.azimuth.value(),
            trail=self.trail.value(), ground_z=None if self.ground_mode.currentIndex() == 0 else self.ground.value(),
            units=self.units.text())
        self.panel_list.item(index).setText(self.panels[index].label)
        self.mark_custom(); self.visibility(); self.refresh()

    def add_panel(self):
        # Prefer the first free cell; a full grid yields a visible validation error.
        occupied = {(r, c) for p in self.panels for r in range(p.row, p.row+p.rowspan)
                    for c in range(p.column, p.column+p.colspan)}
        free = next(((r,c) for r in range(self.rows.value()) for c in range(self.columns.value())
                     if (r,c) not in occupied), (0,0))
        self.panels.append(PanelSpec(row=free[0], column=free[1], crop_size=self.crop_size.value(), **self.defaults()))
        self.mark_custom(); self.rebuild_list(len(self.panels)-1)

    def remove_panel(self):
        index = self.panel_list.currentRow()
        if 0 <= index < len(self.panels):
            del self.panels[index]
            self.mark_custom(); self.rebuild_list(min(index, len(self.panels)-1))

    def level_mode_changed(self, camera):
        mode, low, high = self.level_controls[camera]
        if mode.currentIndex() == 1:
            try:
                values = current_levels(self.st_win.ims[camera])
                low.setValue(values[0]); high.setValue(values[1])
            except ValueError:
                pass  # config() supplies the validation message.
        low.setEnabled(mode.currentIndex() == 2); high.setEnabled(mode.currentIndex() == 2)
        self.refresh()

    def config(self):
        levels = []
        for camera, (mode, low, high) in enumerate(self.level_controls):
            levels.append(None if mode.currentIndex() == 0 else
                          current_levels(self.st_win.ims[camera]) if mode.currentIndex() == 1 else
                          (low.value(), high.value()))
        return RenderConfig(output=self.output_file.text().strip(), start=self.start_frame.value(),
                            end=self.end_frame.value(), fps=self.playback_fps.value(),
                            capture_fps=self.capture_fps.value(), width=self.width.value(), height=self.height.value(),
                            rows=self.rows.value(), columns=self.columns.value(), gap=self.gap.value(),
                            camera_levels=levels, panels=self.panels.copy())

    def refresh(self, *args):
        if self.updating or self.rendering:
            return
        self.preview.rows, self.preview.columns = self.rows.value(), self.columns.value()
        self.preview.panels, self.preview.selected = self.panels, self.panel_list.currentRow()
        self.preview.update()
        prepared = None
        try:
            config = self.config()
            count = config.end-config.start+1
            summary = (f'Frames: {config.start}–{config.end} · Output frames: {count}\n'
                       f'Playback: {config.fps:g} fps · Duration: {count/config.fps:.2f} s\n'
                       f'Size: {config.width} × {config.height} · Grid: {config.rows} × {config.columns}\n'
                       f'Panels: {len(config.panels)} · Capture: {config.capture_fps:g} fps')
            self.summary.setText(summary)
            prepared = preflight(config, self.data, check_existing=False)
            self.export_button.setEnabled(True)
        except (ValueError, OSError) as error:
            self.summary.setText(str(error))
            self.export_button.setEnabled(False)
        index = self.panel_list.currentRow()
        if 0 <= index < len(self.panels):
            p = self.panels[index]
            if p.kind == '3d':
                text = (f'{p.label}\nElevation {p.elevation:g}° · Azimuth {p.azimuth:g}°\n'
                        + ('Full history' if p.trail == 0 else f'Trail: {p.trail} frames')
                        + (' · Automatic ground' if p.ground_z is None else f' · Ground Z: {p.ground_z:g}'))
            else:
                mode, low, high = self.level_controls[p.camera]
                text = p.label + '\n' + mode.currentText()
                if mode.currentIndex():
                    text += f': {low.value():g}–{high.value():g}'
                if p.kind == 'crop':
                    size = prepared['crops'][index][0] if prepared else p.crop_size
                    text += f'\n{p.crop_mode.title()} · Source crop: {size} × {size} px'
                    if size > p.crop_size:
                        text += f' (enlarged from {p.crop_size})'
                text += '\nNo marker overlay' if p.highlight == 'none' else f'\n{p.highlight.title()}: markers {", ".join(map(str, p.highlight_markers))}'
            self.panel_summary.setText(text)
        else:
            self.panel_summary.clear()

    def browse(self):
        filename, selected = W.QFileDialog.getSaveFileName(self, 'Export video', self.output_file.text(),
                                                           'AVI (*.avi);;MP4 (*.mp4)')
        if filename:
            if Path(filename).suffix.lower() not in ('.avi', '.mp4'):
                filename += '.mp4' if 'mp4' in selected else '.avi'
            self.output_file.setText(str(Path(filename).absolute()))

    def presentation(self):
        return dict(version=1, width=self.width.value(), height=self.height.value(),
                    fps=self.playback_fps.value(), capture_fps=self.capture_fps.value(),
                    rows=self.rows.value(), columns=self.columns.value(), gap=self.gap.value(),
                    defaults=self.defaults(), crop_size=self.crop_size.value(),
                    cameras=[dict(mode=m.currentText(), low=l.value(), high=h.value())
                             for m,l,h in self.level_controls], panels=[asdict(p) for p in self.panels])

    def restore_layout(self, payload):
        # Validate JSON types/ranges before touching widgets or the live layout.
        if not isinstance(payload, dict) or payload.get('version') != 1:
            raise ValueError('Unsupported layout file version.')
        panels = [PanelSpec(**p) for p in payload['panels']]
        for p in panels:
            if p.kind not in ('camera','crop','3d') or p.camera not in (0,1) or p.highlight not in ('none','dot','circle'):
                raise ValueError('Invalid panel type, camera or highlight.')
            for name in ('row','column','rowspan','colspan','marker','crop_size','radius','trail'):
                if type(getattr(p, name)) is not int:
                    raise ValueError(f'Panel {name} must be an integer.')
            if not (0 <= p.row < 6 and 0 <= p.column < 6 and 1 <= p.rowspan <= 6 and 1 <= p.colspan <= 6):
                raise ValueError('Panel placement outside supported range.')
            if not 1 <= p.marker <= self.st_win.num_markers or p.crop_mode not in ('follow','fixed'):
                raise ValueError('Invalid crop marker or behavior.')
            for markers in (p.markers, p.highlight_markers):
                if not isinstance(markers, list) or any(type(m) is not int or m not in self.data.marker_ids for m in markers) or len(set(markers)) != len(markers):
                    raise ValueError('Layout references unavailable markers.')
            if (not np.isfinite([p.elevation, p.azimuth, p.ground_z or 0]).all() or not isinstance(p.units, str)
                    or not -360 <= p.elevation <= 360 or not -360 <= p.azimuth <= 360
                    or not 1 <= p.crop_size <= 16384 or not 1 <= p.radius <= 4096
                    or not 0 <= p.trail <= 1000000000
                    or (p.ground_z is not None and not -1e12 <= p.ground_z <= 1e12)):
                raise ValueError('Invalid 3D settings.')
        controls = dict(width=self.width, height=self.height, fps=self.playback_fps,
                        capture_fps=self.capture_fps, rows=self.rows, columns=self.columns, gap=self.gap,
                        crop_size=self.crop_size)
        for key, control in controls.items():
            value = payload[key]
            if not isinstance(value, (int,float)) or not np.isfinite(value) or not control.minimum() <= value <= control.maximum():
                raise ValueError(f'Invalid layout {key}.')
            if isinstance(control, W.QSpinBox) and type(value) is not int:
                raise ValueError(f'Layout {key} must be an integer.')
        cameras = payload['cameras']
        if len(cameras) != 2 or any(c['mode'] not in ('Raw','Current Jink levels','Custom') or
                                   (not np.isfinite([c['low'], c['high']]).all() or not -1e12 <= c['low'] < c['high'] <= 1e12) for c in cameras):
            raise ValueError('Invalid camera brightness settings.')
        defaults = payload['defaults']
        if (not np.isfinite([defaults['elevation'],defaults['azimuth'],defaults['trail']]).all()
                or type(defaults['trail']) is not int or not 0 <= defaults['trail'] <= 1000000000
                or not -360 <= defaults['elevation'] <= 360 or not -360 <= defaults['azimuth'] <= 360
                or not isinstance(defaults['units'],str)):
            raise ValueError('Invalid 3D defaults.')
        self.updating = True
        try:
            for key, control in controls.items():
                control.setValue(payload[key])
            self.default_elevation.setValue(defaults['elevation']); self.default_azimuth.setValue(defaults['azimuth'])
            self.default_trail.setValue(defaults['trail']); self.default_units.setText(defaults['units'])
            for values, (mode, low, high) in zip(cameras, self.level_controls):
                mode.setCurrentText(values['mode']); low.setValue(values['low']); high.setValue(values['high'])
            self.panels = panels
        finally:
            self.updating = False
        self.mark_custom(); self.rebuild_list(0 if panels else -1)
        for camera in range(2):
            self.level_mode_changed(camera)

    def save_layout(self):
        filename, _ = W.QFileDialog.getSaveFileName(self, 'Save layout', '', 'JSON (*.json)')
        if filename:
            if not filename.lower().endswith('.json'):
                filename += '.json'
            try:
                Path(filename).write_text(json.dumps(self.presentation(), indent=2))
            except OSError as error:
                W.QMessageBox.warning(self, 'Save layout', str(error))

    def load_layout(self):
        filename, _ = W.QFileDialog.getOpenFileName(self, 'Load layout', '', 'JSON (*.json)')
        if filename:
            try:
                self.restore_layout(json.loads(Path(filename).read_text()))
            except (ValueError, TypeError, KeyError, OSError) as error:
                W.QMessageBox.warning(self, 'Load layout', str(error))

    def export(self):
        try:
            config = self.config()
            preflight(config, self.data, check_existing=False)
            if Path(config.output).exists():
                answer = W.QMessageBox.question(self, 'Replace existing video?',
                    f'{config.output} already exists. Replace it?', W.QMessageBox.Yes | W.QMessageBox.No,
                    W.QMessageBox.No)
                if answer != W.QMessageBox.Yes:
                    return
                config.overwrite = True
            self.qsettings.setValue('video_export/layout_v1', json.dumps(self.presentation()))
            total = config.end-config.start+1
            progress = W.QProgressDialog('Preparing video export…', 'Cancel', 0, total, self)
            progress.setWindowTitle('Export video')
            progress.setWindowModality(QtCore.Qt.ApplicationModal)
            progress.setMinimumDuration(0)
            self.rendering = True
            self.export_button.setEnabled(False)
            def update(done, count, frame):
                progress.setLabelText(f'Rendering frame {min(done+1,count)} / {count} (source {frame})')
                progress.setValue(done)
                W.QApplication.processEvents()
                return not progress.wasCanceled()
            try:
                result = render_video(config, self.data, update)
            finally:
                progress.close()
                self.rendering = False
                self.refresh()
            message = (f'Export canceled after {result.frames_written} frames. Partial file: {config.output}'
                       if result.canceled else f'Saved {result.frames_written} frames: {config.output}')
            self.summary.setText(message)
            self.st_win.console_write(message, 'video export')
        except (ValueError, OSError, RuntimeError, cv2.error) as error:
            self.summary.setText(f'Video export failed: {error}')
            self.st_win.console_write(str(error), 'video export failed')

    def reject(self):
        if self.rendering:
            return
        self.qsettings.setValue('video_export/layout_v1', json.dumps(self.presentation()))
        super().reject()
