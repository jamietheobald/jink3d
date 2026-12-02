"""OpenCV input shared by camera views and tracked-video export."""

import os
import re
from datetime import date
from typing import NamedTuple

import cv2 as cv
import numpy as np

VIDEO_FILTER = 'Video files (*.avi *.AVI *.mp4 *.MP4)'

_CANONICAL_RECORDING = re.compile(
    r'(?P<date>[0-9]{4}_[0-9]{2}_[0-9]{2})-(?P<recording>R[0-9]{4,})-'
    r'(?P<kind>DATA|CAL|ORI)-(?P<camera>C[0-3])(?P<extension>\.(?i:avi|mp4))'
)


class CanonicalRecording(NamedTuple):
    date: str
    recording: str
    kind: str
    camera: str
    extension: str

    @property
    def recording_stem(self):
        return f'{self.date}-{self.recording}-{self.kind}'

    @property
    def camera_stem(self):
        return f'{self.recording_stem}-{self.camera}'

    def product_name(self, product, extension):
        return f'{self.recording_stem}-{product}{extension}'


def parse_canonical_recording(filename):
    """Recognize a raw camera basename, including a valid calendar date."""
    match = _CANONICAL_RECORDING.fullmatch(os.path.basename(filename))
    if match is None:
        return None
    try:
        date.fromisoformat(match['date'].replace('_', '-'))
    except ValueError:
        return None
    return CanonicalRecording(**match.groupdict())


def default_recording_output(filename, product, extension):
    """Propose a recording product beside its source, preserving legacy defaults."""
    directory, basename = os.path.split(filename)
    recording = parse_canonical_recording(basename)
    if recording is not None:
        name = recording.product_name(product, extension)
    elif product == 'rendered':
        name = f'{os.path.splitext(basename)[0]}_render{extension}'
    else:
        if basename.startswith(('L', 'R')):
            basename = basename[1:]
        if product in ('2D', '3D'):
            # The legacy export replaces the last three characters only.
            name = f'{product}{basename[:-3]}{extension[1:]}'
        else:
            prefix = {'camera-geometry': 'C', 'orientation': 'P'}[product]
            name = f"{prefix}{basename.rsplit('.', 1)[0]}{extension}"
    return os.path.join(directory, name)


def find_stereo_pair(filename):
    """Return an existing stereo pair in camera order, or None."""
    filename = os.path.abspath(os.fspath(filename))
    directory, basename = os.path.split(filename)
    recording = parse_canonical_recording(basename)
    if recording is not None:
        if recording.camera not in ('C0', 'C1'):
            return None
        pair = tuple(
            os.path.join(directory, camera.camera_stem + camera.extension)
            for camera in (recording._replace(camera='C0'), recording._replace(camera='C1'))
        )
        return pair if all(os.path.isfile(path) for path in pair) else None

    for camera0, camera1 in (('C0', 'C1'), ('L', 'R')):
        if basename.startswith((camera0, camera1)):
            suffix = basename[len(camera0):]
            pair = tuple(os.path.join(directory, prefix + suffix) for prefix in (camera0, camera1))
            return pair if all(os.path.isfile(path) for path in pair) else None
    return None


def open_video(filename):
    """Prefer FFmpeg for MP4; retain automatic backend selection for AVI."""
    filename = os.fspath(filename)
    backends = [None]
    if os.path.splitext(filename)[1].lower() == '.mp4' and hasattr(cv, 'CAP_FFMPEG'):
        backends.insert(0, cv.CAP_FFMPEG)
    for backend in backends:
        capture = None
        try:
            capture = (cv.VideoCapture(filename) if backend is None
                       else cv.VideoCapture(filename, backend))
            if capture.isOpened():
                return capture
        except cv.error:
            pass
        if capture is not None:
            capture.release()
    raise ValueError(f'Could not open video "{filename}". Check the file and installed video codecs.')


def prepare_video(filename):
    """Validate a camera input before replacing the currently loaded videos."""
    capture = open_video(filename)
    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError(f'Could not decode frame 0 of "{filename}".')
        count = capture.get(cv.CAP_PROP_FRAME_COUNT)
        if not np.isfinite(count) or count < 1:
            raise ValueError(f'Could not determine the frame count of "{filename}".')
        return capture, int(count), cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    except Exception:
        capture.release()
        raise
