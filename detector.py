"""Gain and read noise of the detector, from a night's own frames."""
import numpy as np

#: e-/ADU and e-, for nights with too few flats or biases; those in the
#: headers are wrong
GAIN, READ_NOISE = 1.45, 3.0


def _mad_sigma(diff):
    """Noise of one frame from the difference of two."""
    return 1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2)


def _remove_motion(diff, level, block=(256, 128)):
    """Subtract from a flat difference what a small image shift, a change of
    focus and a change of the lamp explain, block by block."""
    dy, dx = np.gradient(level)
    terms = np.stack([level, dy, np.gradient(dy, axis=0), dx], axis=-1)
    out = diff.copy()
    for y in range(0, level.shape[0], block[0]):
        for x in range(0, level.shape[1], block[1]):
            at = np.s_[y:y + block[0], x:x + block[1]]
            lit = level[at] > 200
            if lit.sum() < 200:
                continue
            w = 1 / np.sqrt(level[at][lit] + 10)
            a = terms[at][lit]
            coef = np.linalg.lstsq(a * w[:, None], diff[at][lit] * w,
                                   rcond=None)[0]
            out[at] -= terms[at] @ coef
    return out


def _pair_gain(a, b, read_adu):
    """Photon-transfer gain of two bias-subtracted flats, NaN if unusable."""
    bright = (a > 500) & (b > 500)
    if bright.sum() < 10000:
        return np.nan
    # the lamp drifts between exposures
    b = b * (np.median(a[bright]) / np.median(b[bright]))
    level = 0.5 * (a + b)
    diff = _remove_motion(a - b, level)
    gains = []
    for lo in (200, 400, 800, 1600, 3200, 6400, 12800):
        sel = (level > lo) & (level < 2 * lo)
        if sel.sum() < 5000:
            continue
        var = _mad_sigma(diff[sel]) ** 2 - read_adu ** 2
        if var > 0:
            gains.append(np.median(level[sel]) / var)
    return float(np.median(gains)) if len(gains) >= 3 else np.nan


def measure_detector_noise(flats, biases, verbose=False):
    """Gain (e-/ADU) and read noise (e-) from a bias pair and all pairs of
    consecutive flats."""
    gains = []
    if len(biases) >= 2:
        zero = [np.asarray(b, dtype=np.float32) for b in biases[:2]]
        read_adu = _mad_sigma(zero[0] - zero[1])
        bias = 0.5 * (zero[0] + zero[1])
        clean = (np.asarray(f, dtype=np.float32) - bias for f in flats)
        last = next(clean, None)
        for flat in clean:
            gains.append(_pair_gain(last, flat, read_adu))
            last = flat
    if not np.isfinite(gains).any():
        if verbose:
            print("- gain and read noise not measurable; using %.2f e-/ADU "
                  "and %.1f e-" % (GAIN, READ_NOISE))
        return GAIN, READ_NOISE
    # whatever else differs between two flats only lowers the gain
    gain = float(np.nanmax(gains))
    if verbose:
        print("- detector: gain %.2f e-/ADU, read noise %.1f e- = %.1f ADU, "
              "from %d flat pairs" % (gain, read_adu * gain, read_adu,
                                      np.isfinite(gains).sum()))
    return gain, float(read_adu * gain)
