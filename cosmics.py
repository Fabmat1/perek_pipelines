"""Find cosmic-ray hits in a single exposure.

    mask = find_cosmics(image, gain, read_noise)
"""
import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, median_filter

from tools import parallel_map

#: significance of a hit and of the pixels around it
NSIGMA, NSIGMA_EDGE = 5.0, 2.0

#: how much sharper than the optics allow a hit has to be
CONTRAST = 5.0

#: relative uncertainty of the light expected in a pixel
STRUCTURE = 0.03


def _laplacian(image):
    """Positive Laplacian on half pixels, averaged back (van Dokkum 2001)."""
    p = np.pad(image, 1, mode="edge")
    up, down, left, right = (p[1:-1, 1:-1] - q for q in (
        p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]))
    return 0.25 * sum(np.maximum(v + h, 0) for v in (up, down)
                      for h in (left, right))


def _noise(light, gain, read_noise):
    """Expected scatter of a pixel around the light in it."""
    return np.sqrt(np.maximum(light, 0) / gain + (read_noise / gain) ** 2
                   + np.square(STRUCTURE * maximum_filter(light, 5)))


def _median_at(image, at, half):
    """Median of the box of +-`half` pixels around each position in `at`."""
    off = np.arange(-half, half + 1)
    rows = np.clip(at[0][:, None, None] + off[:, None], 0, image.shape[0] - 1)
    cols = np.clip(at[1][:, None, None] + off, 0, image.shape[1] - 1)
    return np.median(image[rows, cols], axis=(1, 2))


def _find_in_strip(task):
    """Mask of the hits in one strip of the image, grown by one pixel."""
    image, gain, read_noise, nit = task
    image = image.copy()
    mask = np.zeros(image.shape, bool)
    box = np.ones((3, 3))
    for _ in range(nit):
        # the order profiles are as narrow as the hits
        level = median_filter(image, (1, 9))
        resid = image - level
        # a line fills most of a 3 x 3 box, a hit does not
        light = np.maximum(level, median_filter(image, 3))
        noise = _noise(light, gain, read_noise)
        sharp = _laplacian(resid) / noise
        at = np.nonzero(sharp > 2 * NSIGMA_EDGE)
        signif = np.zeros(image.shape, np.float32)
        signif[at] = (sharp[at] - _median_at(sharp, at, 2)) / 2
        at = np.nonzero(signif > NSIGMA)
        smooth = median_filter(resid, 3)
        smooth = (smooth[at] - _median_at(smooth, at, 3)) / noise[at]
        core = np.zeros(image.shape, bool)
        core[at] = sharp[at] > CONTRAST * np.maximum(smooth, 0.01)
        new = binary_dilation(core, box) & (signif > NSIGMA_EDGE)
        # long tracks fill the 3 x 3 box as a line does: follow them
        new |= (binary_dilation(mask | core, box) & (signif > 0)
                & (resid > NSIGMA * _noise(level, gain, read_noise)))
        new &= ~mask
        if not new.any():
            break
        mask |= new
        image[mask] = level[mask]
    return binary_dilation(mask, box)


def find_cosmics(image, gain, read_noise, nit=8, height=128, margin=16):
    """Mask of the hits in a bias-subtracted image, grown by one pixel.
    Emission lines are kept because they are as wide as the optics make them."""
    image = np.asarray(image, dtype=np.float32)
    starts = range(0, len(image), height)
    strips = parallel_map(_find_in_strip, [
        (image[max(i - margin, 0):i + height + margin], gain, read_noise, nit)
        for i in starts])
    return np.concatenate([m[min(i, margin):][:height]
                           for i, m in zip(starts, strips)])
