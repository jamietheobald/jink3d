#!/usr/bin/env python3
"""Render Jink NumPy exports without importing Jink or starting Qt.

Dependencies: numpy, scipy, matplotlib, opencv-python-headless.
Run with --help for inputs and visual controls. Edit TrackPanel in video_render.py for custom styles.
Camera brightness example: --left left.avi 15 75 --right right.avi 15 75
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import sys

# Support direct execution from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_render import (TrackPanel, camera_panel, apply_brightness_levels,
                          load_tracks, plot_limits, RenderConfig, RenderData,
                          PanelSpec, render_video)
from video_io import open_video


def parse_camera_arg(values, option):
    """Normalize FILE [LOW HIGH] once, before opening either video."""
    if len(values) not in (1, 3):
        raise ValueError(f'{option} must be FILE or FILE LOW HIGH.')
    if len(values) == 1:
        return values[0], None
    try:
        low, high = map(float, values[1:])
    except ValueError:
        raise ValueError(f'{option} brightness levels must be numeric LOW HIGH.') from None
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError(f'{option} brightness levels require finite LOW < HIGH.')
    return values[0], (low, high)


def render(args):
    capture_fps = getattr(args, 'capture_fps', 500.0)
    if not np.isfinite(capture_fps) or capture_fps <= 0:
        raise ValueError('Specify a positive finite --capture-fps.')
    if args.highlight != 'none' and not args.observations:
        raise ValueError('Camera highlights require --observations (Jink 2D export).')
    xyz, xy = load_tracks(args.data, args.observations, args.markers)
    rates = []
    for path in (args.left, args.right):
        cap = open_video(path)
        try:
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != xyz.shape[1]:
                raise ValueError('Camera and data frame counts must match.')
            rates.append(cap.get(cv2.CAP_PROP_FPS))
        finally:
            cap.release()
    if args.fps is None and not np.isclose(*rates):
        raise ValueError('Camera frame rates differ; specify --fps for synchronized playback.')
    panels = [PanelSpec(kind='camera', row=0, column=i, camera=i,
                        highlight=args.highlight, highlight_markers=list(args.markers), radius=args.radius)
              for i in range(2)]
    panels.append(PanelSpec(kind='3d', row=1, column=0, colspan=2,
                            markers=list(args.markers), trail=args.trail,
                            ground_z=args.ground_z, elevation=args.elevation,
                            azimuth=args.azimuth, units=args.units))
    config = RenderConfig(output=str(args.output), start=args.start,
                          end=xyz.shape[1] - 1 if args.end is None else args.end,
                          fps=rates[0] if args.fps is None else args.fps,
                          capture_fps=capture_fps, width=args.width, height=args.height,
                          panels=panels, camera_levels=[getattr(args, 'left_levels', None),
                                                       getattr(args, 'right_levels', None)])
    data = RenderData(paths=[str(args.left), str(args.right)], num_frames=xyz.shape[1],
                      marker_ids=list(args.markers), xyz=xyz, xy=xy)

    def progress(done, total, frame):
        if done % 100 == 0:
            print(f'Rendering frame {frame}/{config.end}', flush=True)
        return True

    render_video(config, data, progress)
    print(f'Saved {config.output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('left', 'right'):
        parser.add_argument('--' + name, required=True, nargs='+', metavar='FILE_OR_LEVEL',
                            help=f'{name.title()} camera: FILE [LOW HIGH], optionally followed '
                                 'by display brightness limits')
    for name in ('data', 'output'):
        parser.add_argument('--' + name, required=True, help={
            'data': 'Jink exported 3D .npy file', 'output': 'New .mp4 or .avi file'}[name])
    parser.add_argument('--markers', type=int, nargs='+', required=True, help='One-based marker numbers')
    parser.add_argument('--observations', help='Jink saved 2D .npy file for validity and highlights')
    parser.add_argument('--highlight', choices=('none', 'dot', 'circle'), default='none')
    parser.add_argument('--radius', type=int, default=20, help='Circle radius in output pixels')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=960)
    parser.add_argument('--start', type=int, default=0, help='First frame, zero-based')
    parser.add_argument('--end', type=int, help='Last frame, inclusive')
    parser.add_argument('--fps', type=float, help='Playback FPS override; no frame resampling')
    parser.add_argument('--capture-fps', type=float, default=500.0,
                        help='Capture FPS for displayed recording time (default: 500); independent of --fps')
    parser.add_argument('--trail', type=int, default=0, help='Trail length in frames; 0 keeps all history')
    parser.add_argument('--ground-z', type=float, help='Ground height; default: lowest selected Z')
    parser.add_argument('--elevation', type=float, default=25)
    parser.add_argument('--azimuth', type=float, default=-60)
    parser.add_argument('--units', default='calibration units')
    args = parser.parse_args()
    try:
        args.left, args.left_levels = parse_camera_arg(args.left, '--left')
        args.right, args.right_levels = parse_camera_arg(args.right, '--right')
    except ValueError as error:
        parser.error(str(error))
    try:
        render(args)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
