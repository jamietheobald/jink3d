"""Video composition shared by Jink's dialog and the standalone CLI.

This module has no Qt or live-view dependency. Marker IDs are one-based;
array axes are (marker, frame, coordinate), with NaN for unavailable samples.
Grid placement is zero-based internally.
"""
from dataclasses import dataclass, field
from pathlib import Path
import os

import cv2
import numpy as np
from scipy.interpolate import InterpolatedUnivariateSpline
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.colors import to_rgb
from video_io import open_video

def apply_brightness_levels(image, levels):
    """Map all source channels equally; retain the original array when disabled."""
    if levels is None:
        return image
    low, high = levels
    return np.clip((image.astype(np.float32) - low) * 255.0 / (high - low),
                   0, 255).astype(np.uint8)


def load_tracks(path, observations, markers):
    xyz = np.load(path, allow_pickle=False).astype(float)
    if xyz.ndim != 3 or xyz.shape[1] != 3 or xyz.shape[2] == 0:
        raise ValueError('3D data must have shape (markers, 3, frames).')
    marker_count = len(xyz)
    ids = np.asarray(markers) - 1
    if len(set(markers)) != len(markers) or np.any(ids < 0) or np.any(ids >= len(xyz)):
        raise ValueError('Markers must be distinct, available, one-based marker numbers.')
    xyz = xyz[ids].transpose(0, 2, 1).copy()
    xy = None
    if observations:
        raw = np.load(observations, allow_pickle=False)
        if raw.shape != (2, marker_count, 3, xyz.shape[1]):
            raise ValueError('2D data must have shape (2, markers, 3, frames), matching 3D data.')
        xy = np.full((2, len(ids), xyz.shape[1], 2), np.nan)
        for camera in range(2):
            for j, marker in enumerate(ids):
                data = raw[camera, marker]
                ts = np.flatnonzero((data[2] == 1) & np.isfinite(data[:2]).all(axis=0))
                if len(ts):
                    xy[camera, j, ts] = data[:2, ts].T
                if len(ts) >= 2:
                    frames = np.arange(ts[0], ts[-1] + 1)
                    for axis in range(2):
                        xy[camera, j, frames, axis] = InterpolatedUnivariateSpline(
                            ts, data[axis, ts], k=min(3, len(ts) - 1))(frames)
        valid = np.isfinite(xy).all(axis=(0, 3))
        xyz[~valid] = np.nan
    else:
        # Jink's 3D export uses (0,0,0) outside reconstructed intervals.
        xyz[np.all(xyz == 0, axis=2)] = np.nan
    xyz[~np.isfinite(xyz).all(axis=2)] = np.nan
    return xyz, xy


def plot_limits(xyz, ground):
    points = np.asarray(xyz, dtype=float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError('No valid 3D points in the selected markers/frame range.')
    low, high = points.min(axis=0), points.max(axis=0)
    ground = float(low[2]) if ground is None else ground
    if ground > low[2]:
        raise ValueError('--ground-z must be at or below all selected trajectory points.')
    span = max(float(np.max(high - low)), float(high[2] - ground), 1e-6)
    low[:2] -= span * .08
    high[:2] += span * .08
    low[2] = ground
    high[2] = max(high[2] + span * .08, ground + span * .16)
    return low, high


class TrackPanel:
    """All Matplotlib styling lives here; axes stay fixed throughout the movie."""
    def __init__(self, xyz, markers, width, height, args, colors=None):
        self.figure = Figure(figsize=np.nextafter([width / 100, height / 100], np.inf), dpi=100,
                             facecolor='black')
        self.canvas = FigureCanvasAgg(self.figure)
        ax = self.figure.add_subplot(111, projection='3d', proj_type='ortho')
        self.figure.subplots_adjust(left=0, right=1, bottom=.08, top=.93)
        ax.set_facecolor('black')
        low, high = plot_limits(xyz, args.ground_z)
        self.ground = low[2]
        for setter, lo, hi in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), low, high):
            setter(lo, hi)
        # Box dimensions proportional to data ranges give equal world-unit scales.
        ax.set_box_aspect(high - low)
        ax.view_init(elev=args.elevation, azim=args.azimuth)
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0, 0, 0, 0))
            axis.label.set_color('#d0d0d0')
            axis.line.set_color('#808080')
            axis.set_tick_params(colors='#b0b0b0')
            axis.get_offset_text().set_color('#b0b0b0')
        for x in np.linspace(low[0], high[0], 9):
            ax.plot([x, x], [low[1], high[1]], [self.ground] * 2,
                    color='#555555', lw=.6, zorder=0)
        for y in np.linspace(low[1], high[1], 9):
            ax.plot([low[0], high[0]], [y, y], [self.ground] * 2,
                    color='#555555', lw=.6, zorder=0)
        for axis, name in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), 'XYZ'):
            axis(f'{name} ({args.units})')
        self.colors = colors if colors is not None else [f'C{i % 10}' for i in range(len(markers))]
        self.artists = []
        for marker, color in zip(markers, self.colors):
            track, = ax.plot([], [], [], color=color, lw=2, label=f'Marker {marker}')
            shadow, = ax.plot([], [], [], color=color, alpha=.23, lw=2)
            head, = ax.plot([], [], [], 'o', color=color, ms=6)
            self.artists.append((track, shadow, head))
        self.title = self.figure.suptitle('', color='#d0d0d0')

    def draw(self, xyz, frame, start, trail, capture_fps):
        first = max(start, frame - trail + 1) if trail else start
        for points, (track, shadow, head) in zip(xyz, self.artists):
            segment = points[first:frame + 1]
            track.set_data_3d(*segment.T)
            shadow.set_data_3d(segment[:, 0], segment[:, 1],
                               np.full(len(segment), self.ground))
            head.set_data_3d(*points[frame:frame + 1].T)
        self.title.set_text(f'Frame {frame}  ·  {frame / capture_fps:.3f} s')
        self.canvas.draw()
        return cv2.cvtColor(np.asarray(self.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)


def camera_panel(frame, width, height, positions, colors, args, levels=None):
    frame = apply_brightness_levels(frame, levels)
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    scale = min(width / frame.shape[1], height / frame.shape[0])
    size = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
    resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    panel = np.zeros((height, width, 3), np.uint8)
    x, y = (width - size[0]) // 2, (height - size[1]) // 2
    panel[y:y + size[1], x:x + size[0]] = resized
    if positions is not None and args.highlight != 'none':
        for point, color in zip(positions, colors):
            if not np.isfinite(point).all():
                continue
            center = tuple(np.rint(point * scale + [x, y]).astype(int))
            bgr = tuple(round(c * 255) for c in to_rgb(color)[::-1])
            cv2.circle(panel, center, args.radius if args.highlight == 'circle' else 4,
                       bgr, 2 if args.highlight == 'circle' else -1, cv2.LINE_AA)
    return panel


def crop_square_with_padding(frame, center, size):
    """Return a fixed-size square centered on an image point, black-padded."""
    frame = np.asarray(frame)
    size = int(size)
    if size < 1 or frame.ndim not in (2, 3):
        raise ValueError(f'Cannot crop frame shape {frame.shape} to size {size}.')
    center = np.asarray(center, dtype=float)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError(f'Invalid crop center: {center}.')

    x0 = int(np.rint(center[0] - (size - 1) / 2.))
    y0 = int(np.rint(center[1] - (size - 1) / 2.))
    x1, y1 = x0 + size, y0 + size
    source_x0, source_x1 = max(0, x0), min(frame.shape[1], x1)
    source_y0, source_y1 = max(0, y0), min(frame.shape[0], y1)

    output_shape = (size, size) if frame.ndim == 2 else (size, size, frame.shape[2])
    output = np.zeros(output_shape, dtype=frame.dtype)
    if source_x0 < source_x1 and source_y0 < source_y1:
        destination_x0 = source_x0 - x0
        destination_y0 = source_y0 - y0
        output[
            destination_y0:destination_y0 + source_y1 - source_y0,
            destination_x0:destination_x0 + source_x1 - source_x0,
        ] = frame[source_y0:source_y1, source_x0:source_x1]
    return output


@dataclass
class PanelSpec:
    kind: str = 'camera'
    row: int = 0
    column: int = 0
    rowspan: int = 1
    colspan: int = 1
    camera: int = 0
    marker: int = 1
    crop_mode: str = 'follow'
    crop_size: int = 256
    highlight: str = 'none'
    highlight_markers: list = field(default_factory=lambda: [1])
    radius: int = 20
    markers: list = field(default_factory=lambda: [1])
    elevation: float = 25.0
    azimuth: float = -60.0
    trail: int = 0
    ground_z: float | None = None
    units: str = 'calibration units'

    @property
    def label(self):
        if self.kind == '3d':
            return '3D – markers ' + ', '.join(map(str, self.markers))
        suffix = f' – marker {self.marker} crop' if self.kind == 'crop' else ''
        return f'Camera {self.camera + 1}{suffix}'


@dataclass
class RenderConfig:
    output: str = ''
    start: int = 0
    end: int = 0
    fps: float = 30.0
    capture_fps: float = 500.0
    width: int = 1280
    height: int = 960
    rows: int = 2
    columns: int = 2
    gap: int = 0
    camera_levels: list = field(default_factory=lambda: [None, None])
    panels: list = field(default_factory=list)
    overwrite: bool = False


@dataclass
class RenderData:
    paths: list
    num_frames: int
    marker_ids: list
    xyz: np.ndarray | None = None
    xy: np.ndarray | None = None


@dataclass
class RenderResult:
    frames_written: int
    canceled: bool


def grid_rectangles(config):
    """Validate cell occupancy and return exact pixel (x, y, width, height) rectangles."""
    errors = []
    if not 1 <= config.rows <= 6 or not 1 <= config.columns <= 6:
        raise ValueError('Grid rows and columns must be between 1 and 6.')
    if config.gap < 0:
        raise ValueError('Panel gap must be nonnegative.')
    usable_w = config.width - (config.columns - 1) * config.gap
    usable_h = config.height - (config.rows - 1) * config.gap
    if usable_w < config.columns or usable_h < config.rows:
        raise ValueError('Panel gap leaves no space for grid cells.')
    if not config.panels:
        errors.append('Add at least one panel.')
    occupied = {}
    rectangles = []
    for index, panel in enumerate(config.panels):
        r, c, rs, cs = panel.row, panel.column, panel.rowspan, panel.colspan
        if (min(r, c) < 0 or min(rs, cs) < 1 or
                r + rs > config.rows or c + cs > config.columns):
            errors.append(f'Panel {index + 1}: placement/span lies outside the grid.')
            continue
        for cell_r in range(r, r + rs):
            for cell_c in range(c, c + cs):
                cell = (cell_r, cell_c)
                if cell in occupied:
                    errors.append(f'Panels {occupied[cell] + 1} and {index + 1} overlap at '
                                  f'row {cell_r + 1}, column {cell_c + 1}.')
                occupied[cell] = index
        x = c * usable_w // config.columns + c * config.gap
        y = r * usable_h // config.rows + r * config.gap
        right = (c + cs) * usable_w // config.columns + (c + cs - 1) * config.gap
        bottom = (r + rs) * usable_h // config.rows + (r + rs - 1) * config.gap
        rectangles.append((x, y, right - x, bottom - y))
    if errors:
        raise ValueError('\n'.join(dict.fromkeys(errors)))
    return rectangles


def preflight(config, data, check_existing=True):
    """Collect configuration errors before opening a writer; prepare fixed crops."""
    errors = []
    output = Path(config.output).expanduser()
    if not config.output.strip():
        errors.append('Choose an output filename.')
    elif output.suffix.lower() not in ('.avi', '.mp4'):
        errors.append('Output must end in .avi or .mp4.')
    if output.exists() and (output.is_dir() or (check_existing and not config.overwrite)):
        errors.append(f'Output already exists: {output}. Choose a new filename or confirm replacement.')
    if not output.parent.is_dir() or not os.access(output.parent, os.W_OK):
        errors.append(f'Output directory is missing or not writable: {output.parent}')
    for path in data.paths:
        if path and (output.resolve() == Path(path).resolve() or
                     (output.exists() and Path(path).exists() and os.path.samefile(output, path))):
            errors.append('Output must not overwrite a source video.')
    valid_range = 0 <= config.start <= config.end < data.num_frames
    if not valid_range:
        errors.append(f'Frames must satisfy 0 ≤ start ≤ end < {data.num_frames}.')
    for name, value in [('Playback FPS', config.fps), ('Capture FPS (--capture-fps)', config.capture_fps)]:
        if not np.isfinite(value) or value <= 0:
            errors.append(f'{name} must be positive and finite.')
    if min(config.width, config.height) < 320 or config.width % 2 or config.height % 2:
        errors.append('Output dimensions must be even and at least 320 pixels.')
    try:
        rectangles = grid_rectangles(config)
    except ValueError as error:
        errors.append(str(error))
        rectangles = []
    if len(config.camera_levels) != len(data.paths):
        errors.append('Provide one brightness setting per camera.')
    for camera, levels in enumerate(config.camera_levels):
        if levels is not None and (len(levels) != 2 or not np.isfinite(levels).all() or levels[0] >= levels[1]):
            errors.append(f'Camera {camera + 1} brightness requires finite lower < upper.')
    count = len(data.marker_ids)
    if len(set(data.marker_ids)) != count:
        errors.append('Marker identities must be unique.')
    if data.xy is not None and data.xy.shape != (len(data.paths), count, data.num_frames, 2):
        errors.append('2D position array shape does not match cameras/markers/frames.')
    if data.xyz is not None and data.xyz.shape != (count, data.num_frames, 3):
        errors.append('3D position array shape does not match markers/frames.')
    # Do not index malformed arrays; still report global errors together.
    if errors and any('array shape' in e for e in errors):
        raise ValueError('\n'.join(errors))
    crops = {}
    required_cameras = set()
    for index, p in enumerate(config.panels):
        prefix = f'Panel {index + 1} ({p.label}): '
        if p.kind not in ('camera', 'crop', '3d'):
            errors.append(prefix + 'unknown panel type.')
            continue
        if p.kind in ('camera', 'crop'):
            if not 0 <= p.camera < len(data.paths):
                errors.append(prefix + 'invalid camera.')
                continue
            required_cameras.add(p.camera)
            if p.highlight not in ('none', 'dot', 'circle') or p.radius <= 0:
                errors.append(prefix + 'choose a valid highlight and positive radius.')
            if p.highlight != 'none':
                if not p.highlight_markers or any(m not in data.marker_ids for m in p.highlight_markers):
                    errors.append(prefix + 'select available highlight markers.')
                elif data.xy is None:
                    errors.append(prefix + 'highlights require 2D observations.')
                elif valid_range:
                    for marker in p.highlight_markers:
                        points = data.xy[p.camera, data.marker_ids.index(marker), config.start:config.end + 1]
                        if not np.isfinite(points).all(axis=1).any():
                            errors.append(prefix + f'no valid 2D positions for highlight marker {marker}.')
            if p.kind == 'crop':
                if p.crop_size <= 0 or p.crop_mode not in ('follow', 'fixed'):
                    errors.append(prefix + 'crop size must be positive; choose follow or fixed.')
                if data.xy is None or p.marker not in data.marker_ids:
                    errors.append(prefix + 'crop requires an available 2D marker.')
                elif valid_range:
                    all_points = data.xy[p.camera, data.marker_ids.index(p.marker)]
                    points = all_points[config.start:config.end + 1]
                    if not np.isfinite(points).all():
                        valid = np.flatnonzero(np.isfinite(all_points).all(axis=1))
                        bounds = f'{valid[0]}–{valid[-1]} (may contain gaps)' if len(valid) else 'none'
                        errors.append(prefix + f'crop needs valid positions in every requested frame; valid range: {bounds}.')
                    else:
                        size = p.crop_size
                        center = None
                        if p.crop_mode == 'fixed':
                            lo, hi = points.min(axis=0), points.max(axis=0)
                            center = (lo + hi) / 2
                            size = max(size, int(np.ceil(np.max(hi - lo) * 1.10)), 1)
                        crops[index] = (size, center)
        else:
            if p.trail < 0 or not np.isfinite([p.elevation, p.azimuth]).all():
                errors.append(prefix + 'trail must be nonnegative and angles finite.')
            if p.ground_z is not None and not np.isfinite(p.ground_z):
                errors.append(prefix + 'ground height must be finite.')
            if not p.markers or any(m not in data.marker_ids for m in p.markers):
                errors.append(prefix + 'select available 3D markers.')
            elif data.xyz is None:
                errors.append(prefix + '3D output requires calibrated, reconstructed data.')
            elif valid_range:
                for marker in p.markers:
                    points = data.xyz[data.marker_ids.index(marker), config.start:config.end + 1]
                    try:
                        plot_limits(points, p.ground_z)
                    except ValueError as error:
                        errors.append(prefix + f'marker {marker}: {error}')
    for camera in required_cameras:
        if not Path(data.paths[camera]).is_file():
            errors.append(f'Camera {camera + 1} source video does not exist: {data.paths[camera]}')
    if errors:
        raise ValueError('\n'.join(dict.fromkeys(errors)))
    return {'rectangles': rectangles, 'crops': crops, 'cameras': sorted(required_cameras)}


def panel_colors(config):
    """Use the CLI cycle in first-3D-selection order, shared by all panels."""
    order = []
    groups = [p.markers for p in config.panels if p.kind == '3d']
    groups += [p.highlight_markers for p in config.panels if p.kind != '3d' and p.highlight != 'none']
    for group in groups:
        for marker in group:
            if marker not in order:
                order.append(marker)
    return {marker: f'C{i % 10}' for i, marker in enumerate(order)}


class Compositor:
    """Reusable per-frame compositor. Input camera frames are decoded once by the caller."""
    def __init__(self, config, data, prepared=None):
        self.config, self.data = config, data
        self.prepared = prepared if prepared is not None else preflight(config, data)
        self.colors = panel_colors(config)
        self.tracks = {}
        try:
            for index, (p, rect) in enumerate(zip(config.panels, self.prepared['rectangles'])):
                if p.kind == '3d':
                    xyz = data.xyz[[data.marker_ids.index(m) for m in p.markers]]
                    track = TrackPanel(xyz[:, config.start:config.end + 1], p.markers,
                                       rect[2], rect[3], p, [self.colors[m] for m in p.markers])
                    self.tracks[index] = (track, xyz)
        except Exception:
            self.close()
            raise

    def draw(self, frame_index, frames):
        cfg, data = self.config, self.data
        canvas = np.zeros((cfg.height, cfg.width, 3), np.uint8)
        adjusted = {camera: apply_brightness_levels(image, cfg.camera_levels[camera])
                    for camera, image in frames.items()}
        for index, (p, rect) in enumerate(zip(cfg.panels, self.prepared['rectangles'])):
            x, y, w, h = rect
            if p.kind == '3d':
                track, xyz = self.tracks[index]
                image = track.draw(xyz, frame_index, cfg.start, p.trail, cfg.capture_fps)
            else:
                source = adjusted[p.camera]
                positions = None
                colors = []
                if p.highlight != 'none':
                    positions = data.xy[p.camera, [data.marker_ids.index(m) for m in p.highlight_markers], frame_index].copy()
                    colors = [self.colors[m] for m in p.highlight_markers]
                if p.kind == 'crop':
                    size, fixed_center = self.prepared['crops'][index]
                    center = fixed_center if fixed_center is not None else data.xy[p.camera, data.marker_ids.index(p.marker), frame_index]
                    source = crop_square_with_padding(source, center, size)
                    if positions is not None:
                        origin = np.rint(center - (size - 1) / 2)
                        positions -= origin
                image = camera_panel(source, w, h, positions, colors, p)
            canvas[y:y + h, x:x + w] = image
        return canvas

    def close(self):
        for track, _ in self.tracks.values():
            track.figure.clear()
        self.tracks.clear()


def render_video(config, data, progress=None):
    """Write one frame per source frame. Callback returning False cancels cleanly.

    No Qt/live captures are touched. All resources close on success, cancel or error.
    An interrupted export retains the partial file for inspection.
    """
    prepared = preflight(config, data)
    captures = {}
    writer = None
    compositor = None
    written = 0
    total = config.end - config.start + 1
    try:
        if progress is not None and progress(0, total, config.start) is False:
            return RenderResult(0, True)
        for camera in prepared['cameras']:
            cap = open_video(data.paths[camera])
            captures[camera] = cap
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != data.num_frames:
                raise ValueError(f'Camera {camera + 1} and marker data frame counts differ.')
            cap.set(cv2.CAP_PROP_POS_FRAMES, config.start)
        compositor = Compositor(config, data, prepared)
        codec = 'MJPG' if Path(config.output).suffix.lower() == '.avi' else 'mp4v'
        writer = cv2.VideoWriter(str(Path(config.output).expanduser()), cv2.VideoWriter_fourcc(*codec),
                                 config.fps, (config.width, config.height))
        if not writer.isOpened():
            raise ValueError(f'Cannot create {config.output} using {codec}.')
        for frame_index in range(config.start, config.end + 1):
            if frame_index != config.start and progress is not None and progress(written, total, frame_index) is False:
                return RenderResult(written, True)
            frames = {}
            for camera, cap in captures.items():
                ok, image = cap.read()
                if not ok or image is None:
                    raise ValueError(f'Cannot decode Camera {camera + 1}, frame {frame_index}; output is partial.')
                frames[camera] = image
            writer.write(compositor.draw(frame_index, frames))
            written += 1
        if progress is not None:
            progress(written, total, config.end)
        return RenderResult(written, False)
    finally:
        if writer is not None:
            writer.release()
        for capture in captures.values():
            capture.release()
        if compositor is not None:
            compositor.close()
