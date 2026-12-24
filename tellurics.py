"""Wavelength zero point from the atmospheric O2 A and B bands.

    v, err, bands = zero_point(orders)   # km/s, observatory frame
"""
from functools import lru_cache

import numpy as np
from scipy.constants import speed_of_light
from scipy.ndimage import gaussian_filter1d
from scipy.special import voigt_profile

from paths import O2_LINES

C = speed_of_light / 1000
BANDS = {"B": (6867., 6945.), "A": (7593., 7690.)}
STEP = 0.25             # km/s, grid of the model
MIN_RANGE = 12.         # Angstrom of a band an order must cover
MARGIN = 40             # pixels left out at each order end

# offset of the arc scale before any measurement, and its scatter [km/s]
PRIOR, PRIOR_SIGMA = -0.2, 0.1
# wavelength error of a single order [km/s]
ORDER_SIGMA = 0.1

PRESSURE, TEMPERATURE = 0.5, 255.       # atm, K: mean over the air column
COLUMN = 4.5e24                         # O2 molecules / cm2 at the zenith


@lru_cache(None)
def optical_depth(band):
    """Air wavelength and zenith optical depth of one O2 band."""
    lo, hi = BANDS[band]
    nu, strength, energy, gamma, shift = np.loadtxt(O2_LINES, delimiter=",").T
    strength = strength * np.exp(
        -1.4388 * energy * (1 / TEMPERATURE - 1 / 296)) * 296 / TEMPERATURE
    use = (1e8 / nu > lo - 10) & (1e8 / nu < hi + 15) & (strength > 1e-28)
    x = np.exp(np.arange(np.log(1e8 / (hi + 25)), np.log(1e8 / (lo - 15)),
                         STEP / C))
    tau = np.zeros(len(x))
    for n, s, g, d in zip(nu[use], strength[use], gamma[use], shift[use]):
        n = n + d * PRESSURE
        i, j = np.searchsorted(x, (n - 15, n + 15))
        doppler = n / C * 0.2575 * np.sqrt(TEMPERATURE / 255)
        tau[i:j] += COLUMN * s * voigt_profile(
            x[i:j] - n, doppler, g * PRESSURE * (296 / TEMPERATURE) ** 0.7)
    k2 = (x / 1e4) ** 2
    air = 1 + 0.05792105 / (238.0185 - k2) + 0.00167917 / (57.362 - k2)
    return (1e8 / x / air)[::-1], tau[::-1]


def fit_band(wave, flux, error, band, span=4.):
    """Velocity and error of one O2 band; column and line width are free."""
    grid, tau = optical_depth(band)
    x = 2 * (wave - wave.mean()) / np.ptp(wave)
    continuum = np.array([x ** i for i in range(4)])

    def residual(p):
        width = np.exp(p[2]) / 2.3548 / STEP
        model = gaussian_filter1d(np.exp(-tau * np.exp(p[1])), width)
        basis = np.interp(wave / (1 + p[0] / C), grid, model) \
            * continuum / error
        coef = np.linalg.lstsq(basis.T, flux / error, rcond=None)[0]
        return flux / error - coef @ basis

    start = [np.array([v, 0.2, np.log(9.)])
             for v in np.arange(-span, span + 0.1, 1.)]
    p = min(start, key=lambda q: np.sum(residual(q) ** 2))
    step = np.diag([0.1, 0.05, 0.05])
    limit = np.array([1.5, 0.4, 0.3])
    for _ in range(12):
        r = residual(p)
        scale = 1.4826 * np.median(np.abs(r))
        if not scale > 0:
            return np.nan, np.nan
        weight = 1 / (1 + (r / (4 * scale)) ** 2)
        jac = np.array([(residual(p + h) - residual(p - h)) / (2 * h.max())
                        for h in step]).T
        try:
            cov = np.linalg.inv((jac * weight[:, None]).T @ jac)
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        move = np.clip(-cov @ (jac * weight[:, None]).T @ r, -limit, limit)
        p = np.clip(p + move, [-2 * span, -1.5, np.log(4)],
                    [2 * span, 2.2, np.log(25)])
        if abs(move[0]) < 0.002:
            break
    return float(p[0]), float(max(scale, 1) * np.sqrt(cov[0, 0]))


def combine(velocities, errors):
    """Weighted mean with the prior, so that noise alone moves nothing."""
    v = np.append(velocities, PRIOR)
    e = np.append(np.hypot(errors, ORDER_SIGMA), PRIOR_SIGMA)
    # a band far off the prior is a bad fit
    weight = np.where(np.abs(v - PRIOR) < 4 * np.hypot(e, PRIOR_SIGMA),
                      1 / e ** 2, 0)
    return float(np.sum(weight * v) / weight.sum()), float(weight.sum() ** -0.5)


def zero_point(orders):
    """Velocity error of the wavelength scale, its uncertainty, and the bands.

    `orders` holds (wave, flux, error) of each order in the observatory frame.
    """
    bands = []
    for wave, flux, error in orders:
        if wave is None or flux is None or error is None:
            continue
        wave, flux, error = (np.asarray(a, dtype=float)[MARGIN:-MARGIN]
                             for a in (wave, flux, error))
        for band, (lo, hi) in BANDS.items():
            use = (wave > lo) & (wave < hi) & np.isfinite(flux) \
                & np.isfinite(error) & (error > 0)
            if use.sum() < 100 or np.ptp(wave[use]) < MIN_RANGE:
                continue
            v, e = fit_band(wave[use], flux[use], error[use], band)
            if np.isfinite(v) and np.isfinite(e):
                bands.append((band, v, e))
    v, e = combine([b[1] for b in bands], [b[2] for b in bands])
    return v, e, bands
