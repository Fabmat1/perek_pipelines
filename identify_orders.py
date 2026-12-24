"""Pick the frames to trace on and find the orders in them."""
import os

import numpy as np
from astropy.io import fits
from scipy.ndimage import minimum_filter1d, shift
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from frames import cross_profile, profile_shift
from trace_surface import FWHM, regular_orders


def select_trace_frames(files, bias, nstack=4):
    """Indices of the `nstack` science frames with the most light above the
    bias, and of the one whose orders reach furthest into the blue."""
    light, first = [], []
    for f in files:
        image = fits.getdata(f) - bias
        light.append(np.percentile(image, 99))
        middle = image.shape[1] // 2
        rows = fit_cut(np.median(image[:, middle - 4:middle + 5], axis=1))
        # the third order, as a cosmic ray can pass for the first; blue is low
        first.append(rows[2, 0] if len(rows) > 2 else np.inf)
    return np.argsort(light)[::-1][:nstack], int(np.argmin(first))


def trace_images(files, bias, verbose=False):
    """Two images to trace on: the mean of the brightest science frames and the
    bluest one, both moved to the median position of the star that night."""
    if not files:
        return []
    brightest, bluest = select_trace_frames(files, bias)
    profiles = [cross_profile(fits.getdata(f)) for f in files]
    offset = np.array([profile_shift(p, profiles[brightest[0]])
                       for p in profiles])
    offset = np.nan_to_num(offset - np.nanmedian(offset))

    def aligned(i):
        image = np.asarray(fits.getdata(files[i]), dtype=float)
        return shift(image, (-offset[i], 0), order=1, mode="nearest")

    if verbose:
        print("- tracing orders on %d frame(s), the bluest is %s"
              % (len({*brightest, bluest}), os.path.basename(files[bluest])))
    return [np.mean([aligned(i) for i in brightest], axis=0), aligned(bluest)]


def _gauss(y, area, mu, sigma):
    return area / (sigma * np.sqrt(2 * np.pi)) \
        * np.exp(-0.5 * ((y - mu) / sigma) ** 2)


def fit_cut(cut, nsigma=40):
    """Row and FWHM of every order in one cross-dispersion cut."""
    cut = cut - minimum_filter1d(cut, 15)
    edge = len(cut) // 20
    ends = np.r_[cut[:edge], cut[-edge:]]
    cut = cut - np.median(ends)
    noise = 1.4826 * np.median(np.abs(ends - np.median(ends))) + 1e-9
    peaks, _ = find_peaks(cut, height=nsigma * noise, distance=6,
                          prominence=nsigma * noise / 2)
    if len(peaks) < 3:
        return np.empty((0, 2))
    # half way to the neighbours
    gap = np.minimum(np.diff(peaks), np.median(np.diff(peaks)) * 1.5)
    lower = peaks - np.r_[gap[0], gap] / 2
    upper = peaks + np.r_[gap, gap[-1]] / 2
    out = []
    for p, lo, hi in zip(peaks, lower, upper):
        rows = np.arange(max(int(lo) + 1, 0), min(int(np.ceil(hi)), len(cut)))
        data = cut[rows] / cut[p]
        try:
            (_, mu, sigma), _ = curve_fit(_gauss, rows, data, p0=(4, p, 2),
                                          maxfev=200)
        except (RuntimeError, TypeError):
            continue
        if abs(mu - p) < 3 and 0.3 < abs(sigma) < 8:
            out.append((mu, FWHM * abs(sigma)))
    return np.array(out).reshape(-1, 2)


def find_traces(frame, ncut=40, width=9, reach=3.0):
    """Peaks of `ncut` cuts, linked outwards from the fullest central one."""
    nx = frame.shape[1]
    half = width // 2
    x = np.linspace(half, nx - 1 - half, ncut).astype(int)
    cuts = [fit_cut(np.median(frame[:, i - half:i + half + 1], axis=1))
            for i in x]
    central = np.flatnonzero(np.abs(x - nx / 2) < 0.1 * nx)
    start = max(central, key=lambda i: len(cuts[i]))
    rows = cuts[start][:, 0]
    y = np.full((ncut, len(rows)), np.nan)
    w = y.copy()
    y[start], w[start] = rows, cuts[start][:, 1]
    for blocks in (range(start + 1, ncut), range(start - 1, -1, -1)):
        last, shift = rows.copy(), 0.0
        for i in blocks:
            if not len(cuts[i]):
                continue
            # the orders run nearly parallel: one shift from cut to cut
            step = cuts[i][:, 0][None, :] - (last + shift)[:, None]
            each = np.arange(len(rows))
            common = np.median(step[each, np.argmin(np.abs(step), axis=1)])
            best = np.argmin(np.abs(step - common), axis=1)
            found = np.abs(step[each, best] - common) < reach
            shift += common
            last += shift
            y[i, found], w[i, found] = cuts[i][best[found]].T
            last[found] = y[i, found]
    good = np.isfinite(y)
    return [(x[g].astype(float), y[g, j], w[g, j])
            for j, g in enumerate(good.T) if g.sum() >= ncut // 2]


def find_orders(frame, verbose=False):
    """Orders of a 2-D frame, on one smooth trace surface."""
    return regular_orders(find_traces(frame), frame, verbose=verbose)
