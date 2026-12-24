"""Arc calibration of a night: the wavelength solution and its drift."""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import minimum_filter

from arc_solution import apply_solution, load_seed, solve_arc
from paths import ARC_SEED, THAR_ATLAS
from tools import C_KMS


def _arc_shift(ref, arc, noise=5.0, nit=3):
    """Shift of `arc` against `ref` in pixels, by weighted least squares, and
    its error."""
    ref = ref - minimum_filter(ref, size=51)
    arc = arc - minimum_filter(arc, size=51)
    pix = np.arange(len(ref), dtype=float)
    w = 1.0 / np.sqrt(np.maximum(ref, 0) + noise ** 2)
    # linear interpolation would smear the lines and bias the shift low
    spline = CubicSpline(pix, ref)
    shift = 0.0
    for _ in range(nit):
        moved = spline(pix - shift)
        slope = np.gradient(moved)
        a = np.stack([moved, -slope, np.ones_like(pix)], axis=1)[20:-20]
        aw, dw = a * w[20:-20, None], (arc * w)[20:-20]
        coef = np.linalg.lstsq(aw, dw, rcond=None)[0]
        if coef[0] <= 0:
            return np.nan, np.nan
        shift += coef[1] / coef[0]
    noise = np.sqrt(np.mean((dw - aw @ coef) ** 2))
    try:
        error = noise * np.sqrt(np.linalg.inv(aw.T @ aw)[1, 1]) / coef[0]
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    return shift, error


def _drift_basis(pix, wave, npix):
    """Quadratic terms in pixel and in the order's central wavelength."""
    x = 2 * np.asarray(pix, dtype=float) / npix - 1
    y = np.log(np.asarray(wave, dtype=float) / 5500) / 0.45
    return np.stack(np.broadcast_arrays(np.ones_like(x), x, y, x * x, x * y,
                                        y * y), axis=-1)


def _fit_drift(pix, wave, shift, error, npix, floor=0.01):
    """Robust surface through the shifts; one constant if there are few."""
    basis = _drift_basis(pix, wave, npix)
    weight = 1 / np.hypot(error, floor)
    good = np.isfinite(shift) & np.isfinite(error)
    good[good] = np.abs(shift[good] - np.median(shift[good])) < 3
    if good.sum() < 60:
        basis = basis[:, :1]
    for _ in range(8):
        w = weight[good]
        coef = np.linalg.lstsq(basis[good] * w[:, None], shift[good] * w,
                               rcond=None)[0]
        z = np.abs(shift - basis @ coef) * weight
        good = z < 4 * max(1.4826 * np.median(z[good]), 1)
    out = np.zeros(6)
    out[:len(coef)] = coef
    return out, 1.4826 * float(np.median(np.abs(shift - basis @ coef)[good]))


def measure_arc_drift(orders, arcs, times, reference, max_gap=0.02,
                      min_orders=10, npart=4, max_scatter=0.1, verbose=False):
    """Drift of each block of arcs against `reference`, the arc the solution
    was made from, as a smooth surface of pixel shifts over the detector.
    Returns (mjd, coefficients per block) for `drift_velocity`, or None.

    Arcs more than `max_gap` days apart belong to different blocks. A block
    with more than `max_scatter` pixels about the surface gets one shift for
    the whole detector: its image was displaced across the slit.
    """
    times = np.asarray(times, dtype=float)
    if not np.isfinite(times).all():
        return None
    isort = np.argsort(times)
    blocks = np.split(isort, np.flatnonzero(np.diff(times[isort]) > max_gap) + 1)
    if len(blocks) < 2:
        return None

    nx = reference.shape[1]
    parts = [slice(k * nx // npart, (k + 1) * nx // npart)
             for k in range(npart)]
    ref = [o.extract(reference) for o in orders]
    pix = np.array([0.5 * (p.start + p.stop) for _ in orders for p in parts])
    wave = np.array([np.median(o.wl) for o in orders for _ in parts])
    mjd, drift = [], []
    for block in blocks:
        frame = np.median([arcs[i] for i in block], axis=0)
        arc = [o.extract(frame) for o in orders]
        shift, error = np.array([_arc_shift(r[p], a[p])
                                 for r, a in zip(ref, arc) for p in parts]).T
        if np.isfinite(shift).sum() < min_orders * npart:
            return None
        coef, scatter = _fit_drift(pix, wave, shift, error, nx)
        if scatter > max_scatter:
            coef = np.r_[np.nanmedian(shift), np.zeros(5)]
        mjd.append(float(np.mean(times[block])))
        drift.append(coef)
        if verbose:
            print("- arc block at MJD %.3f: moved by %+.3f px, %+.3f to %+.3f "
                  "over the detector (scatter %.3f)"
                  % ((mjd[-1],) + tuple(np.percentile(
                      _drift_basis(pix, wave, nx) @ coef, [50, 2, 98]))
                     + (scatter,)))
    return np.array(mjd), np.array(drift)


def drift_velocity(arc_drift, mjd, wl):
    """Velocity in km/s that undoes the drift at the time `mjd`, for every
    pixel of an order; constant before the first and after the last arc."""
    times, coef = arc_drift
    now = [np.interp(mjd, times, c) for c in coef.T]
    shift = _drift_basis(np.arange(len(wl)), np.median(wl), len(wl)) @ now
    return -shift * np.gradient(wl) / wl * C_KMS


def _fill_negative(y):
    """Interpolate over strongly negative pixels, which hide weak lines."""
    bad = y < -np.quantile(y, 0.9)
    if not bad.any() or bad.all():
        return y
    x = np.arange(len(y))
    return np.where(bad, np.interp(x, x[~bad], y[~bad]), y)


def find_dispersion(orders, arc, saturated, verbose=False):
    """Give every order its wavelengths, from one surface for all of them; see
    `arc_solution`. `saturated` is a pixel mask per order."""
    nx = arc.shape[1]
    atlas = pd.read_csv(THAR_ATLAS)
    atlas = atlas[atlas["wave_err"] < 0.003]
    for o in orders:
        o.arc = _fill_negative(o.extract(arc))
    solution = solve_arc([o.arc for o in orders],
                         [float(o.evaluate(nx / 2)) for o in orders],
                         load_seed(ARC_SEED),
                         atlas["wave_air"].to_numpy(),
                         atlas["intensity"].to_numpy(), saturated,
                         verbose=verbose)
    return apply_solution(orders, solution, verbose=verbose)
