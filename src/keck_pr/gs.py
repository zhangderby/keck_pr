from dataclasses import dataclass
import numpy as np

N_BACKGROUND_IMAGES = 4
N_CYCLES = 3
CROP_SIZE = 256
FFT_SIZE = 128
OFFSETS = np.array([2.5, -2.5, -5.0]) # mm
PUPIL_SIZE = FFT_SIZE // 2
WAVELENGTH = 2.1686e-6 # Br-gamma
DIAMETER = 11.1 # m
DIVERSITIES = OFFSETS / 1e3 / (8 * WAVELENGTH * (150 / DIAMETER) ** 2) # 150 m efl
SAMPLING = WAVELENGTH / DIAMETER * 206265 / (2 * 0.009942) # 0.009942 arcsec / pix; 2x2 bin?
RETRIEVAL_OPTIONS = None

# --------------------------------- NUMERICS -------------------------------------
"""Shared Fourier helpers translated from the legacy IDL routines."""

def _forward(array):
    """Compute the forward 2D FFT with the legacy IDL normalization."""
    # IDL FFT(-1) divides by the number of elements.
    return np.fft.fft2(array, norm="forward")


def _inverse(array):
    """Compute the inverse 2D FFT with the legacy IDL normalization."""
    return np.fft.ifft2(array, norm="forward")


def _resample(image, size, sampling):
    """FRESCALE, including its odd-size Fourier crop convention."""
    n = image.shape[0]
    new = int(n / sampling + 0.5)
    if new < 2:
        raise ValueError("sampling leaves fewer than two image pixels")
    spectrum = _forward(image)
    if sampling < 1:
        padded = np.zeros((new, new), complex)
        start = (new - n) // 2
        padded[start:start + n, start:start + n] = np.roll(
            spectrum, (n // 2, n // 2), axis=(0, 1))
    else:
        offset = new % 2
        shifted = np.roll(spectrum, (n // 2 - offset,) * 2, axis=(0, 1))
        start = (n - new) // 2
        padded = shifted[start:start + new, start:start + new]
    resized = _inverse(np.roll(padded, (-(new // 2),) * 2,
                               axis=(0, 1))).real
    if new > size:
        start = (new - size) // 2
        return resized[start:start + size, start:start + size].copy()
    result = np.zeros((size, size))
    start = (size - new) // 2
    result[start:start + new, start:start + new] = resized
    return result


def _shift(image, xshift, yshift):
    """PIXSHIFT: periodic Fourier shift, positive toward increasing indices."""
    fy = np.fft.fftfreq(image.shape[0])[:, None]
    fx = np.fft.fftfreq(image.shape[1])[None, :]
    return _inverse(_forward(image) * np.exp(
        -2j * np.pi * (xshift * fx + yshift * fy))).real


def _center(image):
    """CENTER_SHIFT and CENTROID's ten-percent intensity threshold."""
    y, x = np.indices(image.shape)
    signal = np.where(image > 0.1 * image.max(), image, 0)
    total = signal.sum()
    if total <= 0:
        raise ValueError("each image must have positive signal after thresholding")
    dx = ((x - image.shape[1] // 2) * signal).sum() / total
    dy = ((y - image.shape[0] // 2) * signal).sum() / total
    # Preserve the original's asymmetric integer-shift shortcut.
    if dx > 1:
        image = np.roll(image, -int(dx), axis=1)
        dx -= int(dx)
    if dy > 1:
        image = np.roll(image, -int(dy), axis=0)
        dy -= int(dy)
    return _shift(image, -dx, -dy)


def _unwrap(phase):
    """PHASEUNWRAP2D's mirrored least-squares Poisson solution."""
    height, width = phase.shape
    mirrored = np.pad(phase, ((0, height - 2), (0, width - 2)),
                      mode="reflect")
    dx = np.roll(mirrored, -1, axis=1) - mirrored
    dy = np.roll(mirrored, -1, axis=0) - mirrored
    def wrap(difference):
        """Adjust phase differences across the positive and negative pi boundaries."""
        difference = np.where(difference > np.pi, difference - 2 * np.pi,
                              difference)
        return np.where(difference < -np.pi, difference + 2 * np.pi,
                        difference)
    fy = 2 * np.pi * np.fft.fftfreq(mirrored.shape[0])[:, None]
    fx = 2 * np.pi * np.fft.fftfreq(mirrored.shape[1])[None, :]
    denominator = 2 * (np.cos(fx) + np.cos(fy) - 2)
    denominator[0, 0] = 1
    spectrum = (_forward(wrap(dx)) * (1 - np.exp(-1j * fx))
                + _forward(wrap(dy)) * (1 - np.exp(-1j * fy))) / denominator
    spectrum[0, 0] = 0
    return _inverse(spectrum).real[:height, :width]

# ----------------------------- GERCHBERG SAXTON ---------------------------------
"""Alternating pupil/image-plane reconstruction translated from GSKECK."""

def gerchberg_saxton(images, pupil, diversities, start, inner, outer, unwrap, rng, on_update=None):
    """GSKECK: reconstruct preprocessed images and average their phases.

    Arrays use (image_count, y, x) ordering. ``images`` contains processed
    intensities on a grid twice the pupil size. ``pupil`` contains binary
    support; ``diversities`` contains per-image pupil phase maps in radians
    (rather than scalar defocus in waves). ``start`` is the initial pupil
    phase in radians. ``inner`` and ``outer`` are positive iteration counts.
    ``unwrap`` enables least-squares unwrapping; ``rng`` is a NumPy Generator.

    Returns (phase, per_image_phases, predicted_images). This numerical core
    assumes validated arrays; use modified_gerchberg_saxton for image
    preparation, validation, and alignment. Optional ``on_update`` receives
    copied phase snapshots after each inner iteration; it does not change the math.
    """
    count, size, _ = images.shape
    m = pupil.shape[0]
    amplitude = np.sqrt(np.abs(np.roll(images, (size // 2,) * 2,
                                      axis=(1, 2))))
    big_pupil = np.zeros((size, size))
    big_pupil[:m, :m] = pupil
    kernels = np.zeros((count, size, size), complex)
    kernels[:, :m, :m] = np.exp(1j * diversities)
    initial = np.zeros((size, size))
    initial[:m, :m] = start
    diagnostics = np.zeros((count, m, m))
    predicted = np.zeros_like(images)
    support = pupil != 0
    for outer_index in range(outer if count > 1 else 1):
        for k in range(count):
            phase = initial + rng.normal(0, 0.25, initial.shape)
            for inner_index in range(inner):
                field = _forward(big_pupil * np.exp(1j * phase) * kernels[k])
                predicted[k] = np.roll(np.abs(field) ** 2,
                                       (size // 2,) * 2, axis=(0, 1))
                back = _inverse(amplitude[k] * np.exp(1j * np.angle(field)))
                phase = np.angle(back * kernels[k].conj())
                if on_update is not None:
                    on_update(dict(image_index=k, outer_iteration=outer_index + 1,
                                   inner_iteration=inner_index + 1,
                                   phase=(phase[:m, :m] * support).copy()))
            local = phase[:m, :m]
            if unwrap:
                local = _unwrap(local * support) * support
                local = np.where(support, local - local[support].mean(), 0)
            diagnostics[k] = local
        average = diagnostics.mean(axis=0)
        initial[:m, :m] = average
    return average * support, diagnostics, predicted

# ------------------------ MODIFIED GERCHBERG SAXTON -----------------------------
"""Numerical translation of KECK_MGS, GSKECK, and their FFT helpers."""

@dataclass
class PhaseRetrievalResult:
    """Final phase, per-image phases, predicted PSFs, and processed images.

    Phase is (y, x); other arrays are (image_count, y, x). Predicted PSFs
    retain the legacy normalized-forward-FFT scale and describe the last
    forward propagation, before the final image-amplitude constraint.
    """

    phase: np.ndarray
    phase_diagnostics: np.ndarray
    predicted_images: np.ndarray
    processed_images: np.ndarray

def modified_gerchberg_saxton(images, pupil, diversities, *, sampling=1.0,
                             inner_iterations=50, outer_iterations=10,
                             passes=3, start_phase=None, threshold=0.0,
                             align=True, unwrap=False, mask=None, rng=None, on_update=None):
    """Retrieve phase using the legacy Keck modified Gerchberg–Saxton workflow.

    Parameters
    ----------
    images : array_like
        Background/flat/bad-pixel corrected intensities, (count, y, x).
        A single 2D image is also accepted. Images must be square and even.
    pupil : array_like
        Square, even pupil grid. Nonzero entries become binary support.
        The working image grid is twice the pupil size on each axis.
    diversities : array_like
        One signed peak-to-valley defocus value in waves per image.
    sampling : float
        Image sampling parameter; 1 means critical sampling.
    inner_iterations, outer_iterations, passes : int
        Per-image iterations, phase-averaging iterations, and full passes.
        A single image always uses one phase-averaging iteration.
    start_phase : array_like, optional
        Initial pupil phase in radians; defaults to zero.
    threshold : float
        Fraction of maximum square-root intensity, in [0, 1).
    align, unwrap : bool
        Enable four-step per-image tilt alignment and least-squares unwrapping.
    mask : array_like, optional
        Boolean mask matching images (or one 2D mask for all images).
        Replaces automatic thresholding, in place of IDL's interactive mask.
    rng : numpy.random.Generator, optional
        Random generator for 0.25-radian Gaussian phase perturbations.

    on_update : callable, optional
        Receives phase snapshots for every inner iteration, with pass, stage,
        image index and iteration numbers. ``completed_iterations/total_iterations``
        combines progress across images, excludes alignment, and totals
        passes*outer_iterations*inner_iterations (1500 by default).
        Runs synchronously in the caller thread.

    Returns
    -------
    PhaseRetrievalResult
        Phase in radians, final per-image phases and PSFs, and processed images.
        Inputs are not modified. No piston removal is performed unless unwrap
        is enabled, matching the legacy algorithm.
    """
    images = np.array(images, dtype=float, copy=True)
    if images.ndim == 2:
        images = images[None]
    pupil = np.asarray(pupil, dtype=float)
    if (images.ndim != 3 or images.shape[0] == 0
            or images.shape[1] != images.shape[2] or images.shape[1] % 2):
        raise ValueError("images must be a nonempty stack of square even images")
    if (pupil.ndim != 2 or pupil.shape[0] != pupil.shape[1]
            or pupil.shape[0] < 4 or pupil.shape[0] % 2):
        raise ValueError("pupil must be square and even, with size at least four")
    if not np.isfinite(images).all() or not np.isfinite(pupil).all():
        raise ValueError("images and pupil must be finite")
    support = pupil != 0
    if not support.any():
        raise ValueError("pupil must have nonzero support")
    pupil = support.astype(float)
    count = len(images)
    diversities = np.atleast_1d(np.asarray(diversities, dtype=float))
    if diversities.shape != (count,) or not np.isfinite(diversities).all():
        raise ValueError("diversities must contain one finite value per image")
    if not np.isfinite(sampling) or sampling <= 0:
        raise ValueError("sampling must be positive and finite")
    if not np.isfinite(threshold) or not 0 <= threshold < 1:
        raise ValueError("threshold must be in [0, 1)")
    for value in (inner_iterations, outer_iterations, passes):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("iteration counts and passes must be positive integers")
    start = np.zeros_like(pupil) if start_phase is None else np.array(start_phase, dtype=float, copy=True)
    if start.shape != pupil.shape or not np.isfinite(start).all():
        raise ValueError("start_phase must be finite and match the pupil")
    rng = np.random.default_rng() if rng is None else rng
    if mask is None:
        amplitude = np.sqrt(np.maximum(images, 0))
        images *= amplitude > threshold * amplitude.max(axis=(1, 2), keepdims=True)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape not in (images.shape, images.shape[1:]):
            raise ValueError("mask must match the image stack or a single image")
        images *= mask
    m = pupil.shape[0]
    size = 2 * m
    if sampling == 1 and images.shape[1] != size:
        raise ValueError("critically sampled images must be twice the pupil size")
    images = np.stack([_center(image if sampling == 1 else
                              _resample(image, size, sampling)) for image in images])
    y, x = np.indices((size, size)) - size // 2
    otf = np.roll(x*x + y*y < (size // 2)**2,
                  (size // 2,) * 2, axis=(0, 1))
    images = np.maximum(_inverse(_forward(images) * otf).real, 0)
    y, x = (np.indices(pupil.shape) - m // 2) / (m // 2)
    diversity_maps = diversities[:, None, None] * (x*x + y*y) * 2 * np.pi
    xc = x[support] - x[support].mean()
    yc = y[support] - y[support].mean()
    tilt_basis = np.column_stack((np.ones(xc.size), xc, yc))
    if align and np.linalg.matrix_rank(tilt_basis) < 3:
        raise ValueError("pupil support must span both axes for alignment")
    total_iterations = passes * (outer_iterations if count > 1 else 1) * inner_iterations
    completed_image_iterations = 0

    def progress(stage, pass_index, image_index=None, alignment_iteration=None):
        """Create a callback that annotates snapshots with reconstruction progress."""
        if on_update is None:
            return None
        def report(snapshot):
            """Count completed reconstructions and forward the annotated snapshot."""
            nonlocal completed_image_iterations
            if stage == "reconstruction":
                completed_image_iterations += 1
            # Combine the count image reconstructions into one progress scale.
            # Alignment is separate work and does not advance this counter.
            snapshot.update(stage=stage, pass_number=pass_index + 1,
                            completed_iterations=completed_image_iterations // count,
                            total_iterations=total_iterations)
            if image_index is not None:
                snapshot["image_index"] = image_index
                snapshot["alignment_iteration"] = alignment_iteration
            on_update(snapshot)
        return report

    for pass_index in range(passes):
        if align:
            aligned_phases = []
            for k in range(count):
                for alignment_index in range(4):
                    phase, _, _ = gerchberg_saxton(images[k:k+1], pupil,
                        diversity_maps[k:k+1], start, inner_iterations, 1, unwrap, rng,
                        progress("alignment", pass_index, k, alignment_index + 1))
                    tilt = np.linalg.lstsq(tilt_basis, phase[support], rcond=None)[0][1:]
                    images[k] = _shift(images[k], *(-0.70 * tilt))
                aligned_phases.append(phase)
            if pass_index:
                start = np.mean(aligned_phases, axis=0)
        phase, diagnostics, predicted = gerchberg_saxton(images, pupil, diversity_maps,
            start, inner_iterations, outer_iterations, unwrap, rng,
            progress("reconstruction", pass_index))
        start = phase
    return PhaseRetrievalResult(phase, diagnostics, predicted, images)
