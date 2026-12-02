"""Shared ChArUco detection and intrinsic-calibration preflight (no GUI)."""
import cv2 as cv
import numpy as np


def make_detector(cols, rows, square, marker, dictionary_id, legacy=False):
    dictionary = cv.aruco.getPredefinedDictionary(dictionary_id)
    board = cv.aruco.CharucoBoard((int(cols), int(rows)), float(square), float(marker), dictionary)
    if hasattr(board, 'setLegacyPattern'):
        board.setLegacyPattern(bool(legacy))
    if hasattr(cv.aruco, 'CharucoDetector'):
        detect = cv.aruco.CharucoDetector(board).detectBoard
    else:
        params = cv.aruco.DetectorParameters()

        def detect(image):
            corners, ids, _ = cv.aruco.detectMarkers(image, dictionary, parameters=params)
            cc, ci = None, None
            if ids is not None and len(ids):
                _, cc, ci = cv.aruco.interpolateCornersCharuco(corners, ids, image, board)
            return cc, ci, corners, ids
    return board, detect


def detection_roi(im, gray, use_levels, use_roi, report=False):
    image = im.calibration_detection_image(gray, use_levels, report=report)
    x, y = 0, 0
    if use_roi:
        (x0, x1), (y0, y1) = im.imview.getView().viewRange()
        x = int(np.clip(np.floor(x0), 0, gray.shape[1]))
        y = int(np.clip(np.floor(y0), 0, gray.shape[0]))
        xmax = int(np.clip(np.ceil(x1), 0, gray.shape[1]))
        ymax = int(np.clip(np.ceil(y1), 0, gray.shape[0]))
        image = image[y:ymax, x:xmax]
    return image, x, y


def validate_geometry(objects, images, minimum=6):
    objects = np.asarray(objects, dtype=np.float32)
    images = np.asarray(images, dtype=np.float32)
    if objects.ndim != 2 or objects.shape[1] != 3:
        raise ValueError(f'object points must be (N,3), got {objects.shape}')
    if images.ndim != 2 or images.shape[1] != 2:
        raise ValueError(f'image points must be (N,2), got {images.shape}')
    if len(objects) != len(images):
        raise ValueError('object/image point count mismatch')
    if len(objects) < minimum:
        raise ValueError(f'only {len(objects)} correspondences; need {minimum}')
    if not np.isfinite(objects).all() or not np.isfinite(images).all():
        raise ValueError('non-finite coordinates')
    if not np.allclose(objects[:, 2], 0, atol=1e-6):
        raise ValueError('object points are not in the board XY plane')
    for name, points in [('object', objects[:, :2]), ('image', images)]:
        singular = np.linalg.svd(points.astype(float) - points.mean(axis=0), compute_uv=False)
        if singular[0] == 0 or singular[1] <= singular[0] * 1e-6:
            raise ValueError(f'degenerate ChArUco geometry: {name} points are collinear')
    try:
        homography, _ = cv.findHomography(objects[:, :2], images, method=0)
    except cv.error as error:
        raise ValueError(f'homography FAILED: {error.err}') from error
    if homography is None or homography.shape != (3, 3) or not np.isfinite(homography).all():
        raise ValueError('degenerate ChArUco geometry: homography FAILED')
    if np.linalg.matrix_rank(homography) < 3:
        raise ValueError('degenerate ChArUco geometry: singular homography')
    return np.ascontiguousarray(objects), np.ascontiguousarray(images)


def normalize_view(ids, corners, board_corners, size, offset=(0, 0), minimum=6):
    raw_ids = np.asarray(ids)
    if not (raw_ids.ndim == 1 or (raw_ids.ndim == 2 and raw_ids.shape[1] == 1)):
        raise ValueError(f'invalid ID shape {raw_ids.shape}')
    raw_ids = raw_ids.reshape(-1)
    if not np.isfinite(raw_ids).all() or not np.equal(raw_ids, np.floor(raw_ids)).all():
        raise ValueError('IDs must be finite integers')
    if np.any(raw_ids < 0) or np.any(raw_ids >= len(board_corners)):
        raise ValueError('IDs outside board-corner range')
    ids = raw_ids.astype(np.int32)
    if len(np.unique(ids)) != len(ids):
        raise ValueError('duplicate ChArUco IDs')
    points = np.asarray(corners, dtype=np.float32)
    if not (points.ndim == 2 and points.shape[1] == 2 or
            points.ndim == 3 and points.shape[1:] == (1, 2)):
        raise ValueError(f'invalid image-point shape {points.shape}')
    points = points.reshape(-1, 2).copy()
    if len(ids) != len(points):
        raise ValueError('corner/ID count mismatch')
    points += offset
    if not np.isfinite(points).all():
        raise ValueError('non-finite image coordinates')
    tolerance = 1e-3
    if np.any(points < -tolerance) or np.any(points >= np.asarray(size) + tolerance):
        raise ValueError(f'image coordinates outside image bounds {size}')
    objects = np.asarray(board_corners, dtype=np.float32)[ids].reshape(-1, 3)
    objects, points = validate_geometry(objects, points, minimum)
    return ids, points, objects


def calibrate_views(objects, images, frames, size, report=print):
    """Return result and retained indices; diagnose only after a normal failure."""
    pairs = [validate_geometry(o, p) for o, p in zip(objects, images)]
    if len(objects) != len(images) or len(objects) != len(frames):
        raise ValueError('calibration view lists are misaligned')

    def attempt(indices):
        result = cv.calibrateCamera([pairs[i][0] for i in indices],
                                    [pairs[i][1] for i in indices], size, None, None)
        if not all(np.isfinite(value).all() for value in result):
            raise ValueError('intrinsic calibration returned non-finite results')
        return result

    indices = list(range(len(frames)))
    try:
        return attempt(indices), indices
    except cv.error as original:
        report(f'Calibration failed with all {len(frames)} validated views: {original}')
        # Only discard a view when a leave-one-out experiment proves recovery.
        if len(indices) > 3:
            for omitted in indices:
                keep = [i for i in indices if i != omitted]
                try:
                    result = attempt(keep)
                except (cv.error, ValueError):
                    continue
                report(f'Calibration succeeds when frame {frames[omitted]} is omitted. '
                       f'Rejecting frame {frames[omitted]} and using the successful retry.')
                return result, keep
        report('No single offending view could be isolated; calibration data left unchanged.')
        raise
