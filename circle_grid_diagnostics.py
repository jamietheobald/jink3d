"""Circle-grid Test diagnostics only; never used by multi-frame calibration Run."""
import cv2 as cv
import numpy as np


def make_circle_blob_detector(kind='default', scale=1):
    """Default baseline or permissive ellipse-tolerant dark/light detector.

    A separately constructed default detector is an observational baseline;
    this does not guarantee equivalence to findCirclesGrid's internal detector.
    Default parameters remain untouched at every scale. Only the permissive
    detector's area and separation thresholds scale to preserve source units.
    """
    params = cv.SimpleBlobDetector_Params()
    if kind != 'default':
        if kind not in ('dark', 'light'):
            raise ValueError(f'Unknown blob detector: {kind}')
        params.filterByColor = True
        params.blobColor = 0 if kind == 'dark' else 255
        params.filterByArea = True
        params.minArea = 5.0 * scale**2
        params.maxArea = 50000.0 * scale**2
        params.filterByCircularity = False
        params.filterByConvexity = False
        params.filterByInertia = False
        params.minDistBetweenBlobs = 3.0 * scale
        params.minThreshold = 5
        params.maxThreshold = 255
        params.thresholdStep = 10
    return cv.SimpleBlobDetector_create(params)


def diagnostic_roi(image, bounds=None, margin=True):
    """Crop the already-preprocessed image; bounds and offsets are source pixels."""
    h, w = image.shape[:2]
    if bounds is None:
        return image, (0, 0, w, h)
    (x0, x1), (y0, y1) = bounds
    if not np.isfinite([x0,x1,y0,y1]).all() or x1 <= x0 or y1 <= y0:
        raise ValueError('Invalid visible-region bounds.')
    # Add margin to the visible intersection, not to an arbitrarily large zoom-out.
    x0, x1 = np.clip([x0,x1], 0, w)
    y0, y1 = np.clip([y0,y1], 0, h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Visible region does not intersect the image.')
    dx = max(15, (x1-x0)*.05) if margin else 0
    dy = max(15, (y1-y0)*.05) if margin else 0
    x0, x1 = int(max(0,np.floor(x0-dx))), int(min(w,np.ceil(x1+dx)))
    y0, y1 = int(max(0,np.floor(y0-dy))), int(min(h,np.ceil(y1+dy)))
    return image[y0:y1, x0:x1], (x0,y0,x1,y1)


def blob_statistics(keypoints, scale):
    if not keypoints:
        return dict(count=0, diameter=None, source_diameter=None, extent=None)
    sizes = np.array([k.size for k in keypoints], dtype=float)
    positions = np.array([k.pt for k in keypoints], dtype=float)
    diameter = (float(sizes.min()), float(np.median(sizes)), float(sizes.max()))
    return dict(count=len(keypoints), diameter=diameter,
                source_diameter=tuple(value/scale for value in diameter),
                extent=tuple(np.ptp(positions, axis=0)/scale))


def detect_circle_grid_diagnostics(image, candidates, offset=(0,0), progress=None):
    """Try all candidates at 1x/2x/4x; return observations and a preview-only result.

    Every default grid attempt omits blobDetector, just like production. No
    inferred object geometry is altered, and a 'success' must have the exact
    candidate object-point count. Returned centers use full-frame source pixels.
    """
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError('Diagnostics require a nonempty uint8 grayscale detection image.')
    if not candidates:
        raise ValueError('No circle-grid candidates configured.')
    passes, attempts = [], []
    best_success = None
    best_blob = None
    best_score = None
    best_image = None
    expectations = [len(c['object_points']) for c in candidates]
    total = 9 * len(candidates)
    done = 0
    for scale in (1,2,4):
        scaled = image if scale == 1 else cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
        for kind in ('default','dark','light'):
            detector = make_circle_blob_detector(kind, scale)
            blob_error = None
            try:
                keypoints = detector.detect(scaled)
            except cv.error as error:
                keypoints = []
                blob_error = error.err or str(error)
            stats = blob_statistics(keypoints, scale)
            observation = dict(scale=scale, detector=kind, polarity=kind if kind != 'default' else 'default parameters',
                               keypoints=keypoints, blob_error=blob_error, **stats)
            passes.append(observation)
            score = (blob_error is not None, min(abs(stats['count']-n)/max(n,1) for n in expectations))
            if best_blob is None or score < best_score:
                best_blob, best_score = observation, score
                if best_success is None:
                    best_image = scaled.copy()
            for candidate in candidates:
                if progress is not None:
                    progress(done, total)
                done += 1
                error_text = None
                centers = None
                found = False
                try:
                    kwargs = {} if kind == 'default' else {'blobDetector': detector}
                    found, centers = cv.findCirclesGrid(scaled, candidate['pattern_size'],
                                                       flags=candidate['flags'], **kwargs)
                except cv.error as error:
                    error_text = error.err or str(error)
                returned_count = 0 if centers is None else len(centers)
                expected = len(candidate['object_points'])
                complete = bool(found and centers is not None and
                                np.asarray(centers).shape in ((expected,1,2),(expected,2)) and
                                np.isfinite(centers).all())
                if found and not complete:
                    error_text = f'invalid centers/count: returned {returned_count}, expected {expected}'
                attempt = dict(scale=scale, detector=kind, polarity=observation['polarity'],
                               blobs=stats['count'], candidate=candidate['name'],
                               pattern_size=candidate['pattern_size'],
                               clustering=bool(candidate['flags'] & cv.CALIB_CB_CLUSTERING),
                               expected=expected, found=complete,
                               centers=returned_count if complete else 0, error=error_text)
                attempts.append(attempt)
                if complete and best_success is None:
                    normalized = np.asarray(centers,dtype=np.float32).reshape(-1,1,2)
                    best_success = dict(attempt, image_centers=normalized.copy(),
                                        source_centers=normalized/scale + np.asarray(offset,dtype=np.float32),
                                        candidate_spec=candidate)
                    best_image = scaled.copy()
    best_pass = (next(p for p in passes if p['scale'] == best_success['scale'] and
                      p['detector'] == best_success['detector']) if best_success else best_blob)
    annotated = cv.cvtColor(best_image,cv.COLOR_GRAY2BGR)
    if best_success:
        # Uniform cyan dots and links expose ordering without obscuring the circles.
        points = np.rint(best_success['image_centers'].reshape(-1,2)).astype(np.int32)
        cv.polylines(annotated,[points],False,(150,160,0),1,cv.LINE_AA)
        for point in points:
            cv.circle(annotated,tuple(point),max(2, best_success['scale']), (255,255,0),-1,cv.LINE_AA)
    else:
        for keypoint in best_pass['keypoints']:
            cv.circle(annotated,tuple(np.rint(keypoint.pt).astype(int)),max(2,round(keypoint.size/2)),
                      (255,0,255),1,cv.LINE_AA)
    return dict(passes=passes,attempts=attempts,best=best_success,preview_pass=best_pass,
                detection_image=best_image,annotated=annotated,
                source_centers=None if best_success is None else best_success['source_centers'])


def interpret_circle_diagnostics(result):
    successful = [a for a in result['attempts'] if a['found']]
    if successful:
        best = result['best']
        lines = []
        if best['scale'] > 1:
            lines.append(f"Detection succeeds after {best['scale']}× upsampling; native-resolution blob size may be limiting detection. Upsampling adds no source information.")
        else:
            lines.append('A complete grid was found at native resolution.')
        if best['detector'] != 'default' and not any(a['detector']=='default' and a['scale']==best['scale'] for a in successful):
            lines.append('Permissive detection succeeds where defaults fail at the same scale; the default detector may reject valid candidates.')
        return '\n'.join(lines)
    if all(a['error'] for a in result['attempts']):
        return 'Failure stage unresolved: all grid attempts returned errors or invalid centers; see candidate results.'
    usable = [p for p in result['passes'] if p['blob_error'] is None]
    if not usable:
        return 'Failure stage unresolved: all blob-detector passes raised errors.'
    expectations = sorted({a['expected'] for a in result['attempts']})
    plausible = [p['count'] for p in usable if any(abs(p['count']-n)<=max(2,n*.1) for n in expectations)]
    expected_text = ', '.join(map(str,expectations))
    if plausible:
        return (f'Likely failure stage: grid organization or pattern geometry. '
                f'{min(plausible)}–{max(plausible)} candidate blobs were found, but no configured candidate '
                f'was accepted (expected counts: {expected_text}). Counts alone do not identify the board.')
    largest = max(p['count'] for p in usable)
    if largest < min(expectations)*.75:
        return (f'Likely failure stage: blob detection or ROI clipping. At most {largest} candidate blobs '
                f'were found; candidates expect {expected_text}. Check polarity, brightness, ROI and dot size.')
    return (f'Failure stage unresolved: blob counts do not closely match the configured expectations '
            f'({expected_text}); clutter, missing blobs, cropping or geometry may be involved.')


def summarize_circle_diagnostics(result):
    """Compact pass statistics followed by the complete candidate matrix for scrolling."""
    lines = [interpret_circle_diagnostics(result), '', 'Scale overview:']
    for scale in (1,2,4):
        observed = [p for p in result['passes'] if p['scale'] == scale]
        counts = ', '.join(f"{p['detector']}: {p['count']} blobs" for p in observed)
        found = any(a['found'] for a in result['attempts'] if a['scale'] == scale)
        lines.append(f"{scale}× — {counts}; grid {'FOUND' if found else 'not found'}")
    lines += ['', 'Default blob counts use a separate SimpleBlobDetector; equivalence to the internal '
             'findCirclesGrid detector is not guaranteed.',
             'Default thresholds stay unchanged. Permissive areas scale by s²; separation by s.',
             'Preview: actual detection ROI at the chosen scale, with overlays. Display is fitted to the preview box.',
             'Magenta rings = candidate blobs; cyan dots/links = complete ordered grid.', '']
    for p in result['passes']:
        label = 'default' if p['detector']=='default' else 'permissive '+p['detector']
        line = f"{p['scale']}× {label}: {p['count']} blobs"
        if p['diameter']:
            line += '; diameter min/median/max: ' + '/'.join(f'{n:.1f}' for n in p['diameter']) + ' input px'
            line += ' (' + '/'.join(f'{n:.1f}' for n in p['source_diameter']) + ' source px)'
            line += f"; extent {p['extent'][0]:.1f} × {p['extent'][1]:.1f} source px"
        if p['blob_error']:
            line += '; ERROR: '+p['blob_error']
        successes = [a for a in result['attempts'] if a['scale']==p['scale'] and a['detector']==p['detector'] and a['found']]
        line += f'; grid: FOUND ({len(successes)} candidates)' if successes else '; grid: not found'
        lines.append(line)
    lines.extend(['','Candidate results:'])
    for a in result['attempts']:
        outcome = f"FOUND {a['centers']} centers" if a['found'] else 'FAIL'
        if a['error']:
            outcome += ' — '+a['error']
        lines.append(f"{a['scale']}× {a['detector']} [{a['polarity']}], {a['blobs']} blobs | "
                     f"{a['candidate']} | {a['pattern_size'][0]} × {a['pattern_size'][1]}, "
                     f"clustering={'yes' if a['clustering'] else 'no'}, expected {a['expected']} | {outcome}")
    return '\n'.join(lines)
