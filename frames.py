"""Load the frames of a night and leave out the unusable ones.

Usage: night = load_night(directory)
"""
import os

import numpy as np
from astropy.io import fits
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from orders import SATURATION

CALIBRATIONS = ("zero", "flat", "comp")

#: share of saturated pixels above which a whole frame is useless
MAX_SATURATED = 0.05

#: share above which a science frame is not traced on
MAX_SATURATED_TRACE = 0.001

#: rows a flat normally sits above the star light, and how far it may stray
FLAT_OFFSET = 0.25
MAX_DISPLACEMENT = 0.35


def read_frame(path):
    """Header and image; ValueError with the reason if it cannot be used."""
    try:
        with fits.open(path) as hdul:
            header = hdul[0].header.copy()
            data = None if hdul[0].data is None else np.array(hdul[0].data)
    except Exception as exc:
        raise ValueError("truncated or unreadable") from exc
    if data is None or data.ndim != 2:
        raise ValueError("not a 2-D image")
    if "OBJECT" not in header:
        raise ValueError("no OBJECT keyword")
    if saturated_share(data) > MAX_SATURATED:
        raise ValueError("saturated")
    return header, data


def saturated_share(image):
    return float(np.mean(image >= SATURATION))


def cross_profile(image, nblock=5, width=64):
    """Cuts across the orders at a few places along the dispersion, every
    order scaled to the same height."""
    ny, nx = image.shape
    out = []
    for x in np.linspace(0.25 * nx, 0.75 * nx, nblock).astype(int):
        cut = np.median(image[:, x - width // 2:x + width // 2], axis=1)
        low = minimum_filter1d(cut, 21)
        height = maximum_filter1d(cut - low, 21)
        floor = max(5.0, 0.02 * np.percentile(height, 99))
        out.append((cut - low) / np.maximum(height, floor))
    return np.array(out)


def profile_shift(profile, reference, reach=5, nrows=150):
    """Shift of a `cross_profile` against another in rows: the median over
    blocks of rows, since it depends on colour. NaN without a clear match."""
    lags = np.arange(-reach, reach + 1)
    shifts = []
    for lo in range(reach, profile.shape[1] - reach - nrows, nrows):
        a = profile[:, lo:lo + nrows]
        a = a - a.mean(axis=1, keepdims=True)
        corr = []
        for lag in lags:
            b = reference[:, lo - lag:lo - lag + nrows]
            b = b - b.mean(axis=1, keepdims=True)
            corr.append(np.sum(a * b) / np.sqrt(
                np.sum(a ** 2) * np.sum(b ** 2) + 1e-12))
        k = int(np.argmax(corr))
        if corr[k] < 0.7 or k in (0, len(lags) - 1):
            continue
        left, mid, right = corr[k - 1:k + 2]
        shifts.append(lags[k] + 0.5 * (left - right) / (left - 2 * mid + right))
    return float(np.median(shifts)) if len(shifts) >= 3 else np.nan


def displaced(profiles, science, limit=MAX_DISPLACEMENT, min_keep=3):
    """Mask of the flats that sit off their usual place against the star
    light, and by how many rows. Nothing is flagged if fewer than `min_keep` would remain."""
    off = np.zeros(len(profiles), bool)
    if len(profiles) == 0 or len(science) == 0:
        return off, np.zeros(len(profiles))
    reference = np.median(profiles, axis=0)
    star = np.array([profile_shift(p, reference) for p in science])
    if not np.isfinite(star).any():
        return off, np.zeros(len(profiles))
    offset = np.array([profile_shift(p, reference) for p in profiles]) \
        - np.nanmedian(star) - FLAT_OFFSET
    # a flat without a match is further off than any other
    near = np.abs(offset) <= limit
    return (~near if near.sum() >= min_keep else off), offset


def clean_biases(biases, nsigma=10):
    """Replace cosmic hits by the median of the biases."""
    if len(biases) < 3:
        return biases
    median = np.median(biases, axis=0)
    noise = 1.4826 * np.median(np.abs(biases[0] - median))
    limit = median + nsigma * max(noise, 1.0)
    return [np.where(b > limit, median, b).astype(b.dtype) for b in biases]


def load_night(directory, verbose=True):
    """Usable frames of a night: {"zero", "flat", "comp", "science": [(file,
    header, image)]}, science without the image; "trace" lists the science
    files to trace on and "rejected" holds (file, reason)."""
    night = {k: [] for k in CALIBRATIONS + ("science", "trace", "rejected")}
    science_profiles = []
    for file in sorted(os.listdir(directory)):
        if not file.endswith(".fit"):
            continue
        try:
            header, data = read_frame(os.path.join(directory, file))
        except ValueError as exc:
            night["rejected"].append((file, str(exc)))
            continue
        kind = str(header["OBJECT"]).strip()
        if kind in CALIBRATIONS:
            night[kind].append((file, header, data))
            continue
        night["science"].append((file, header))
        if saturated_share(data) < MAX_SATURATED_TRACE:
            night["trace"].append(file)
            science_profiles.append(cross_profile(data))

    flats = night["flat"]
    off, offset = displaced([cross_profile(f[2]) for f in flats],
                            science_profiles)
    night["rejected"] += [
        (f[0], "flat displaced by %+.1f px" % d)
        for f, bad, d in zip(flats, off, offset) if bad]
    night["flat"] = [f for f, bad in zip(flats, off) if not bad]
    if verbose:
        for file, reason in night["rejected"]:
            print("- left out %s: %s" % (file, reason))
    return night
