"""Telluric water lines: column from the red bands, transmission anywhere.

    column, v, bands = water_column(orders)          # mm, km/s
    t = transmission(wave, column, v, resolution)    # observatory frame
    PYTHONPATH=.../trainnn python water.py telluric.pkl   # rebuild the table
"""
import sys
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import least_squares

from paths import WATER_TABLE
from tools import C_KMS

STEP = 2.0                  # km/s, sampling of the table
TABLE_FWHM = 3.0            # km/s, resolution of the table
WIDTH_STEP = 0.5            # km/s, between the line widths interpolated
AIRMASS = 3.0               # of the table; the fitted column includes it
DRY = 0.5                   # mm at the zenith
COLUMNS = AIRMASS * np.geomspace(0.6, 20.0, 24)     # mm in the line of sight

BANDS = [(5901., 5974.), (6962., 7029.), (7201., 7315.)]
O2_BANDS = [(5780., 5850.), (6270., 6330.), (6860., 6960.), (7590., 7720.)]
MIN_POINTS = 300
MIN_TRANSMISSION = 0.2      # deeper lines cannot be divided out
MARGIN = 40                 # pixels left out at each order end
MAX_ERROR = 0.15            # of the log column


@lru_cache(None)
def table():
    """Air wavelengths and the transmission for each of COLUMNS."""
    with np.load(WATER_TABLE) as f:
        return f["wave"], f["weights"] @ f["components"] + 1


def _smoothed(column, lo, hi, fwhm):
    """Wavelengths and transmission between lo and hi, at `fwhm` km/s."""
    wave, trans = table()
    i, j = np.searchsorted(wave, (lo, hi))
    k = np.interp(np.log(column), np.log(COLUMNS), np.arange(len(COLUMNS)))
    n = min(int(k), len(COLUMNS) - 2)
    t = (1 - k + n) * trans[n, i:j] + (k - n) * trans[n + 1, i:j]
    sigma = np.sqrt(max(fwhm ** 2 - TABLE_FWHM ** 2, 0)) / 2.3548 / STEP
    return wave[i:j], gaussian_filter1d(t, sigma) if sigma > 0 else t


def transmission(wave, column, velocity, resolution):
    """Water transmission at `wave`, with a resolving power for every pixel.

    NaN where the lines are too deep to be divided out."""
    out = np.ones(len(wave))
    known = np.isfinite(resolution) & (resolution > 0)
    if not np.isfinite(column) or not known.any():
        return out
    wave = wave / (1 + velocity / C_KMS)
    fwhm = C_KMS / np.where(known, resolution, np.median(resolution[known]))
    if wave.max() < table()[0][0] or wave.min() > table()[0][-1]:
        return out
    out[:] = 0
    k = (fwhm - fwhm.min()) / WIDTH_STEP
    for n in range(int(k.max()) + 2):
        weight = np.clip(1 - np.abs(k - n), 0, 1)
        use = weight > 0
        if use.any():
            grid, t = _smoothed(column, wave.min() - 3, wave.max() + 3,
                                fwhm.min() + n * WIDTH_STEP)
            out[use] += weight[use] * np.interp(wave[use], grid, t,
                                                left=1, right=1)
    out[out < MIN_TRANSMISSION] = np.nan
    return out


def fit_band(wave, flux, error, fwhm):
    """Column, velocity and error of the log column in one band."""
    x = 2 * (wave - wave.mean()) / np.ptp(wave)
    powers = np.array([x ** i for i in range(5)])

    def residual(p):
        grid, t = _smoothed(np.exp(p[0]), wave.min() - 3, wave.max() + 3, fwhm)
        basis = np.interp(wave / (1 + p[1] / C_KMS), grid, t) * powers / error
        return flux / error - np.linalg.lstsq(
            basis.T, flux / error, rcond=None)[0] @ basis

    limits = np.log(COLUMNS[[0, -1]])
    start = min(np.log([3, 8, 20, 45]),
                key=lambda q: np.abs(residual((q, 0.))).sum())
    scale = 1.4826 * np.median(np.abs(residual((start, 0.))))
    fit = least_squares(residual, (start, 0.), loss="cauchy",
                        f_scale=3 * max(scale, 1e-6), diff_step=(0.02, 0.05),
                        x_scale=(0.1, 0.1),
                        bounds=([limits[0], -3], [limits[1], 3]))
    scale = 1.4826 * np.median(np.abs(residual(fit.x)))
    try:
        cov = np.linalg.inv(fit.jac.T @ fit.jac)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.inf
    return np.exp(fit.x[0]), fit.x[1], max(scale, 1) * np.sqrt(cov[0, 0])


def water_column(orders):
    """Median column [mm], velocity [km/s] and number of bands measured.

    `orders` holds (wave, flux, error, resolution) in the observatory frame.
    """
    found = []
    for order in orders:
        wave, flux, error, res = (np.asarray(a, dtype=float)[MARGIN:-MARGIN]
                                  for a in order)
        for lo, hi in BANDS:
            use = (wave > lo) & (wave < hi) & np.isfinite(flux) \
                & np.isfinite(error) & (error > 0) & np.isfinite(res)
            if use.sum() < MIN_POINTS:
                continue
            column, v, err = fit_band(wave[use], flux[use], error[use],
                                      C_KMS / np.median(res[use]))
            if err < MAX_ERROR:
                found.append((column, v))
    if not found:
        return np.nan, np.nan, 0
    column, v = np.median(found, axis=0)
    return float(column), float(v), len(found)


def build(path, lo=4000., hi=9000., rank=8):
    """Make the table from a telluric net of trainnn."""
    import pickle
    from trainnn.nn import predict
    with open(path, "rb") as f:
        net = pickle.load(f)
    status, raster = dict(net["_payne_status"]), net["wavelength_raster"]
    i, j = np.searchsorted(raster, (lo - 10, hi + 10))
    for key in ("w_array_3", "b_array_3"):
        status[key] = status[key][i:j]
    raster = raster[i:j]
    o2 = np.any([(raster > a) & (raster < b) for a, b in O2_BANDS], axis=0)
    fine = np.exp(np.arange(np.log(lo - 5), np.log(hi + 5), 0.5 / C_KMS))
    wave = np.exp(np.arange(np.log(lo), np.log(hi), STEP / C_KMS))

    def model(pwv):
        return predict(status, net["version"], [AIRMASS, pwv]).astype(float)

    dry, trans = model(DRY), []
    for pwv in COLUMNS / AIRMASS:
        t = model(pwv)
        # a dry atmosphere takes the O2 lines out; nothing is left in their cores
        ratio = np.where(dry > 0.3, np.clip(t / np.maximum(dry, 0.3), 0, 1), 1)
        t = np.where(o2, ratio ** (pwv / (pwv - DRY)), t)
        t = gaussian_filter1d(np.interp(fine, raster, t),
                              TABLE_FWHM / 2.3548 / 0.5)
        t = np.interp(wave, fine, t)
        # smooth absorption belongs to the continuum
        top = gaussian_filter1d(maximum_filter1d(t, 61), 60)
        for _ in range(2):
            top = gaussian_filter1d(np.maximum(top, t), 60)
        trans.append(np.clip(t / top, 1e-3, 1))
    trans = np.array(trans)
    u, s, vt = np.linalg.svd(trans - 1, full_matrices=False)
    weights, components = u[:, :rank] * s[:rank], vt[:rank]
    print("largest error of the table: %.1e"
          % np.abs(weights @ components + 1 - trans).max())
    np.savez_compressed(WATER_TABLE, wave=wave, weights=weights,
                        components=components.astype(np.float32))


if __name__ == "__main__":
    build(sys.argv[1])
