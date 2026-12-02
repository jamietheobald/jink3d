"""Stereo bundle adjustment from synchronized observations of a rigid segment."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def observations(images, markers, maximum):
    """Return frame × camera × endpoint × xy, with missing observations as NaN."""
    if len(images) != 2 or len(markers) != 2 or len(set(markers)) != 2 or maximum < 0:
        raise ValueError('Choose two distinct endpoint markers and a nonnegative frame limit.')
    n = min(im.data.shape[-1] for im in images)
    if any(min(markers) < 0 or max(markers) >= im.data.shape[0] for im in images):
        raise ValueError('Both endpoint markers must exist in both cameras.')
    # Jink stores marker × (x, y, observed) × frame. Spline fills do not set observed.
    data = np.stack([im.data[list(markers), :, :n].transpose(2, 0, 1) for im in images], axis=1)
    xy = data[..., :2].astype(float)
    valid = (data[..., 2] == 1) & np.isfinite(xy).all(axis=-1)
    xy[~valid] = np.nan
    ids = np.flatnonzero(valid.all(axis=(1, 2)))
    selected = ids
    if 0 < maximum < len(ids):
        selected = ids[np.linspace(0, len(ids) - 1, maximum, dtype=int)]
    lines = [f'Valid synchronized frames: {len(ids)}',
             *(f'Frames missing {label} in either camera: {(~valid[:, :, j].all(axis=1)).sum()}'
               for j, label in enumerate('AB')),
             f'Frames with incomplete camera correspondence: {(valid[:, 0] != valid[:, 1]).any(axis=1).sum()}',
             f'Frames selected: {len(selected)}']
    if len(selected) < 20:
        lines.append('Fewer than 20 selected frames. More varied poses are preferable.')
    if len(ids):
        for c, im in enumerate(images):
            p = xy[ids, c].reshape(-1, 2)
            lo, hi = p.min(axis=0), p.max(axis=0)
            area = cv.contourArea(cv.convexHull(p.astype('float32')))
            lines.append(f'Camera {c}: x {lo[0]:.1f}–{hi[0]:.1f}, y {lo[1]:.1f}–{hi[1]:.1f} px, '
                         f'hull {100*area/(im.w*im.h):.1f}% of image')
    return xy, selected, lines


def valid_intrinsics(k, d):
    return (np.shape(k) == (3, 3) and np.all(np.isfinite(k)) and min(k[0, 0], k[1, 1]) > 0
            and np.allclose(k[2], [0, 0, 1]) and np.allclose([k[0, 1], k[1, 0]], 0)
            and np.size(d) == 5 and np.all(np.isfinite(d)))


def camera_matrix(f, x, y):
    return np.array([[f, 0., x], [0., f, y], [0., 0., 1.]])


def triangulate(obs, ks, ds, r, t):
    rays = [cv.undistortPoints(np.ascontiguousarray(obs[:, i].reshape(-1, 1, 2)), ks[i], ds[i])
            .reshape(-1, 2).T for i in range(2)]
    h = cv.triangulatePoints(np.eye(3, 4), np.column_stack((r, t)), *rays)
    with np.errstate(divide='ignore', invalid='ignore'):
        return (h[:3] / h[3]).T.reshape(-1, 2, 3)


def in_front(points, r, t):
    return (np.isfinite(points).all(axis=2) & (points[:, :, 2] > 0)
            & ((points @ r[2] + t[2]) > 0)).all(axis=1)


@dataclass
class WandResult:
    matrices: list
    distortions: list
    rotation: np.ndarray
    translation: np.ndarray
    frames: np.ndarray
    rejected: np.ndarray
    camera_rms: np.ndarray
    rms: float
    validation_lengths: np.ndarray
    report: str


def calibrate(obs, frame_ids, sizes, length, fixed=None):
    """Fit only training frames. Camera 0 defines the world; X1 = R X0 + T."""
    obs = np.asarray(obs, dtype=float)
    ids = np.asarray(frame_ids, dtype=int)
    if obs.shape != (len(ids), 2, 2, 2) or not np.isfinite(obs).all():
        raise ValueError('Expected finite A and B observations in both cameras for each frame.')
    if not np.isfinite(length) or length <= 0 or len(ids) < 10:
        raise ValueError('Need a positive wand length and at least 10 complete wand frames.')
    sizes = np.asarray(sizes)
    if sizes.shape != (2, 2) or not np.isfinite(sizes).all() or np.min(sizes) <= 0:
        raise ValueError('Invalid camera image dimensions.')
    if fixed is None:
        # Start at the image center with focal length equal to the longer image dimension.
        ks = [camera_matrix(max(w, h), w/2, h/2) for w, h in sizes]
        # Distortion requires more independent constraints than this first wand model fits.
        ds = [np.zeros((1, 5)) for _ in sizes]
    else:
        if len(fixed) != 2 or not all(valid_intrinsics(k, d) for k, d in fixed):
            raise ValueError('Both cameras need valid Jink intrinsics and distortion.')
        ks, ds = map(list, zip(*fixed))

    hold = np.zeros(len(ids), bool)
    if len(ids) >= 25:
        hold[np.linspace(0, len(ids)-1, len(ids)//5, dtype=int)] = True
    training = ids[~hold]
    pixels = obs[~hold]
    warnings = []
    for c in range(2):
        p = pixels[:, c]
        if np.min(np.ptp(p.reshape(-1, 2), axis=0)/sizes[c]) < .12:
            warnings.append(f'Camera {c} has limited image coverage.')
        v = p[:, 1]-p[:, 0]
        angles = np.arctan2(v[:, 1], v[:, 0])
        if abs(np.mean(np.exp(2j*angles))) > .95:
            warnings.append(f'Camera {c} shows little variation in wand direction.')

    use, local, global_params, exclusions = initialize_pose(pixels, training, ks, ds)
    initialized = use.copy()
    ks, r, t, errors = refine_pose(pixels, training, sizes, ks, ds, fixed is None,
                                   use, local, global_params)
    if use.sum() < len(training)/2:
        warnings.append('More than half the fit frames were excluded. Check synchronization and endpoint identity.')
    if use.sum() < 20:
        warnings.append('Fewer than 20 fit frames.')
    rms = np.sqrt(np.mean(errors**2))
    camera_rms = np.sqrt(np.mean(errors**2, axis=(0, 2)))
    if rms > 3:
        warnings.append('Large fit reprojection error. Check endpoint marks and synchronization.')
    for c, (k, (w, h)) in enumerate(zip(ks, sizes)):
        if fixed is None and (not (.3*max(w, h)<k[0, 0]<5*max(w, h)) or
                              not (0<k[0, 2]<w and 0<k[1, 2]<h)):
            warnings.append(f'Camera {c} has unusual estimated intrinsics.')
    exclusions['Gross reprojection outliers'] = training[initialized & ~use]
    rejected = training[~use]
    t = t*length
    report = [f'Fit frames: {use.sum()}. Validation frames: {hold.sum()}. Wand length: {length:g} calibration units.',
              'Intrinsics and distortion: fixed from existing calibration.' if fixed is not None else
              'Intrinsics estimated from wand. Lens distortion fixed at zero (assumes negligible distortion).',
              f'Excluded fit frames: {len(rejected)} ({4*len(rejected)} image observations).',
              *(f'{cause}: {frames.tolist()}' for cause, frames in exclusions.items() if len(frames)),
              *(f'Camera {c} reprojection RMS: {e:.5g} px' for c, e in enumerate(camera_rms)),
              f'Combined reprojection RMS: {rms:.5g} px']
    lengths = validate_lengths(obs[hold], ids[hold], ks, ds, r, t, length, report, warnings)
    report.extend(f'Warning: {w}' for w in warnings)
    return WandResult(ks, ds, r, t.reshape(3, 1), training[use], rejected, camera_rms, rms, lengths, '\n'.join(report))


def require_fit_frames(training, use):
    if use.sum() < 10:
        raise ValueError(f'Only {use.sum()} usable fit frames. Excluded frames: {training[~use].tolist()}')


def initialize_pose(pixels, training, ks, ds):
    # Estimate F in undistorted pixel coordinates so the robust threshold is in pixels.
    clean = [cv.undistortPoints(np.ascontiguousarray(pixels[:, c].reshape(-1, 1, 2)),
                                ks[c], ds[c], P=ks[c]).reshape(-1, 2) for c in range(2)]
    F, mask = cv.findFundamentalMat(*clean, cv.USAC_MAGSAC, 2., .999)
    if F is None or F.shape != (3, 3) or mask is None:
        raise ValueError('Fundamental matrix estimation failed. Vary wand position and direction.')
    use = mask.reshape(-1, 2).all(axis=1)
    require_fit_frames(training, use)
    exclusions = {'Epipolar outlier frames': training[~use]}
    u, _, vh = np.linalg.svd(ks[1].T @ F @ ks[0])
    rotations = cv.decomposeEssentialMat(u @ np.diag([1., 1., 0.]) @ vh)
    poses = []
    for r in rotations[:2]:
        for sign in (1, -1):
            t = sign * rotations[2].ravel()
            pts = triangulate(pixels[use], ks, ds, r, t)
            front = in_front(pts, r, t)
            poses.append((front.sum(), r, t, pts, front))
    count, r, t, pts, front = max(poses, key=lambda pose: pose[0])
    if count <= len(front)/2:
        raise ValueError('No stereo pose places a majority of wand frames in front of both cameras.')
    distances = np.linalg.norm(pts[:, 1]-pts[:, 0], axis=1)
    front &= np.isfinite(distances) & (distances > 1e-10)
    exclusions['Invalid initial triangulation'] = training[use][~front]
    use[np.flatnonzero(use)] = front
    require_fit_frames(training, use)
    # Work in wand lengths for conditioning; convert translation back on output.
    scale = 1 / np.median(distances[front])
    pts = pts[front]*scale
    delta = pts[:, 1]-pts[:, 0]
    local = np.column_stack((pts[:, 0], np.arctan2(delta[:, 1], delta[:, 0]),
                             np.arctan2(delta[:, 2], np.hypot(delta[:, 0], delta[:, 1]))))
    global_params = list(cv.Rodrigues(r)[0].ravel()) + list(t*scale)
    return use, local, global_params, exclusions


def refine_pose(pixels, training, sizes, ks, ds, estimate, use, local, global_params):
    """Optimize eight pixel residuals per pose. Update the fit mask for any excluded frames."""
    lo, hi = [-np.inf]*6, [np.inf]*6
    if estimate:
        for (w, h), k in zip(sizes, ks):
            global_params.extend((k[0, 0], k[0, 2], k[1, 2]))
            lo.extend((max(w, h)*.15, -w*.25, -h*.25))
            hi.extend((max(w, h)*8, w*1.25, h*1.25))
    ng = len(global_params)

    def geometry(params):
        # Each frame has a free endpoint A and two angles. B is exactly one wand length away.
        local = params[ng:].reshape(-1, 5)
        az, el = local[:, 3:].T
        direction = np.column_stack((np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)))
        points = np.stack((local[:, :3], local[:, :3]+direction), axis=1)
        matrices = ks if not estimate else [camera_matrix(*v) for v in params[6:ng].reshape(2, 3)]
        return points, matrices

    def residual(params):
        points, matrices = geometry(params)
        left = cv.projectPoints(points.reshape(-1, 3), np.zeros(3), np.zeros(3), matrices[0], ds[0])[0]
        right = cv.projectPoints(points.reshape(-1, 3), params[:3], params[3:6], matrices[1], ds[1])[0]
        projected = np.stack((left.reshape(-1, 2, 2), right.reshape(-1, 2, 2)), axis=1)
        return (projected - pixels[use]).ravel()

    for attempt in range(2):
        n = len(local)
        sparse = lil_matrix((8*n, ng+5*n), dtype=bool)
        sparse[:, :ng] = True
        for i in range(n):
            sparse[8*i:8*i+8, ng+5*i:ng+5*i+5] = True
        x = np.r_[global_params, local.ravel()]
        fit = least_squares(residual, x, jac_sparsity=sparse.tocsr(), x_scale='jac',
                            bounds=(np.r_[lo, np.full(5*n, -np.inf)], np.r_[hi, np.full(5*n, np.inf)]),
                            loss='soft_l1', tr_options={'atol': 1e-11, 'btol': 1e-11},
                            max_nfev=200)
        if not fit.success:
            raise ValueError(f'Wand bundle adjustment failed: {fit.message}')
        errors = np.linalg.norm(fit.fun.reshape(n, 2, 2, 2), axis=-1)
        worst = errors.max(axis=(1, 2))
        median = np.median(worst)
        # At most one refit, dropping whole frames to preserve endpoint identity.
        keep = worst <= max(4., median+6*1.4826*np.median(abs(worst-median)))
        if attempt or keep.all():
            break
        use[np.flatnonzero(use)] = keep
        require_fit_frames(training, use)
        global_params = fit.x[:ng]
        local = fit.x[ng:].reshape(n, 5)[keep]

    pts, ks = geometry(fit.x)
    r = cv.Rodrigues(fit.x[:3])[0]
    t = fit.x[3:6]
    if not in_front(pts, r, t).all():
        raise ValueError('Final wand solution places fit endpoints behind a camera.')
    if estimate and np.any(fit.active_mask[6:ng]):
        raise ValueError('Estimated intrinsics reached their physical bounds. Increase wand coverage.')
    return ks, r, t, errors


def validate_lengths(obs, ids, ks, ds, r, t, length, report, warnings):
    """Triangulate the held-out endpoints independently, without imposing a length."""
    lengths = np.empty(0)
    if len(obs):
        val = triangulate(obs, ks, ds, r, t)
        valid = in_front(val, r, t)
        if not valid.all():
            warnings.append(f'Untriangulable or behind-camera validation frames: {ids[~valid].tolist()}')
        lengths = np.linalg.norm(val[valid, 1]-val[valid, 0], axis=1)
    if len(lengths):
        mae = np.mean(abs(lengths-length))
        rmse = np.sqrt(np.mean((lengths - length)**2))
        percent = 100 * mae / length
        report.append(f'Validation length ({len(lengths)} frames): {lengths.mean():.6g} ± {lengths.std():.5g}, '
                      f'mean absolute error {mae:.5g} ({percent:.3g}%), RMS error {rmse:.5g}.')
        if percent > 5:
            warnings.append('Large held-out wand-length error. Check coverage and endpoint identity.')
    else:
        report.append('Independent wand-length validation unavailable.')
    return lengths
