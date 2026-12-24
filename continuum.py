"""Continuum of the echelle orders.

Lines only lower the flux, so an order is described by exp(polynomial), Gaussian
noise and one-sided, exponentially distributed line depths. Neighbouring orders
guide the ones that their own pixels do not determine.
"""
import numpy as np
from numpy.polynomial import legendre
from scipy.ndimage import median_filter
from scipy.optimize import minimize
from scipy.special import log_ndtr

import diagnostics
from tools import parallel_map

#: broad or saturated features that hide the continuum
IGNORE_WINDOWS = ((3831.4, 3839.4), (3883, 3893), (3930, 3936),
                  (3965.5, 3980), (4090, 4115), (4320, 4355), (4842, 4888),
                  (6540, 6590), (6860, 6880), (6888.1, 6890.5),
                  (6892, 6893.6), (7590, 7660))
DEGREE = 3
#: systematic error of a pixel, relative to the continuum
FLOOR = 0.01
#: independent pixels per pixel, since systematic errors are correlated
INDEPENDENT = 0.03
#: log-likelihood lost by calling a pixel a cosmic
COSMIC = 20.0
#: smallest spread among neighbours: level, slope, higher terms, log line depth
MIN_SPREAD = np.array([0.03, 0.02, 0.015, 0.01, 0.3])


def mask_intervals(wl, intervals):
    mask = np.ones_like(wl, dtype=bool)
    for lo, hi in intervals:
        mask &= ~((wl > lo) & (wl < hi))
    return mask


def edge_keep(wl, flx, width=1.5, blue_width=1.5):
    """Drop `width` Angstrom off the red end and `blue_width` off the blue end
    of an order, and any non-finite pixel. Flat cuts, not detections."""
    keep = np.isfinite(flx) & (wl < wl.max() - width)
    if blue_width > 0:
        keep &= wl > wl.min() + blue_width
    return keep


def _cost(p, basis, flux, err, expect, spread):
    """Negative log-posterior of the coefficients and the log line depth."""
    log_cont = basis @ p[:-1]
    cont, depth = np.exp(log_cont), np.exp(p[-1])
    y, e = flux / cont, err / cont
    like = (-p[-1] + (y - 1) / depth + 0.5 * (e / depth) ** 2
            + log_ndtr((1 - y) / e - e / depth) - log_cont)
    return (-INDEPENDENT * np.sum(np.logaddexp(like, -COSMIC - expect[0]))
            + 0.5 * np.sum(((p - expect) / spread) ** 2))


def fit_continuum(x, flux, err, degree=DEGREE, expect=None, spread=None):
    """Legendre coefficients of the log continuum over x = -1..1, and the log
    of the mean line depth."""
    if expect is None:
        level = max(np.percentile(flux, 70), 1e-6)
        expect = np.r_[np.log(level), np.zeros(degree), np.log(0.01)]
        spread = np.r_[5, (0.3, 0.15, 0.1)[:degree], 2.5]
    basis = legendre.legvander(x, degree)
    bounds = [(c - 1.5, c + 1.5) for c in expect[:-1]] \
        + [(np.log(0.002), np.log(0.7))]
    # from shallow lines the search can end with every pixel a cosmic
    p = np.r_[expect[:-1], max(expect[-1], np.log(0.1))]
    # coarse to fine, or half an order can end up as cosmics
    for extra in (0.1, 0.02, 0.0):
        e = np.hypot(err, extra * np.exp(expect[0]))
        p = minimize(_cost, p, args=(basis, flux, e, expect, spread),
                     method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 80}).x
    return p


def _fit_task(args):
    return fit_continuum(*args)


class _Order:
    """One order with its blaze divided out, and what may be fitted."""

    def __init__(self, wl, flux, err, blaze, windows, blaze_min, steep=6.0):
        self.wl, self.raw = np.asarray(wl, float), np.asarray(flux, float)
        self.span = max(np.ptp(self.wl), 1e-9)
        self.x = self.scale(self.wl)
        if err is None:
            good = self.raw[np.isfinite(self.raw)]
            noise = np.median(np.abs(np.diff(good))) if len(good) > 1 else 1.0
            err = np.full(len(self.wl), max(1.05 * noise, 1e-9))
        self.blaze = np.ones(len(self.wl)) if blaze is None \
            else np.asarray(blaze, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.flux = self.raw / self.blaze
            err = np.asarray(err, float) / self.blaze
        edges = edge_keep(self.wl, self.raw)
        outside = mask_intervals(self.wl, windows)
        self.keep = (edges & np.isfinite(self.flux)
                     & (self.blaze >= blaze_min))
        self.fit = self.keep & outside & np.isfinite(err) & (err > 0)
        self.usable = self.fit.sum() >= 30
        self.coef, self.degree = None, DEGREE
        if not self.usable:
            return
        level = np.median(np.abs(self.flux[self.fit]))
        # photon errors are smaller on pixels that scatter low
        own = err[self.fit]
        typical = median_filter(own, 201)
        err[self.fit] = np.where(own > 3 * typical, own, typical)
        self.err = np.hypot(err, FLOOR * level)
        smooth = median_filter(self.raw[edges & outside], 31)
        lo, hi = np.percentile(smooth, [1, 99])
        if hi > steep * max(lo, 1e-9):
            self.degree = 1
        self.data = (self.x[self.fit], self.flux[self.fit],
                     self.err[self.fit])

    def scale(self, wl):
        return 2 * (wl - self.wl.min()) / self.span - 1

    def continuum(self, reach=8.0):
        """Continuum times blaze; a bounded tangent beyond the fitted range."""
        def value(x):
            return legendre.legval(x, self.coef[:-1])

        lo, hi = self.x[self.fit].min(), self.x[self.fit].max()
        log_cont = value(np.clip(self.x, lo, hi))
        for end, side in ((lo, self.x < lo), (hi, self.x > hi)):
            slope = (value(end + 1e-3) - value(end - 1e-3)) / 2e-3
            step = 2 * reach / self.span
            log_cont[side] += slope * np.clip(self.x[side] - end, -step, step)
        return np.exp(log_cont) * self.blaze

    def extrapolated(self):
        fitted = self.wl[self.fit]
        return (self.wl < fitted.min()) | (self.wl > fitted.max())


def _expected(orders, i, reach=4):
    """Coefficients that the neighbours of order i suggest, and their spread;
    the level follows a line, the shape a median."""
    near = [k for k in range(max(0, i - reach), min(len(orders), i + reach + 1))
            if k != i and orders[k].usable and orders[k].degree == DEGREE]
    if len(near) < 4:
        return None
    step = np.array(near) - i
    coef = np.array([orders[k].coef for k in near])
    a, b = np.triu_indices(len(near), 1)
    slope = np.median((coef[a, 0] - coef[b, 0]) / (step[a] - step[b]))
    coef[:, 0] -= slope * step
    expect = np.median(coef, axis=0)
    spread = 1.4826 * np.median(np.abs(coef - expect), axis=0)
    return expect, np.maximum(spread, MIN_SPREAD)


def poly_normalization(wls, flxs, errs=None, blazes=None,
                       ignore_windows=IGNORE_WINDOWS, blaze_min=0.05,
                       DEBUG_PLOTS=False):
    """Normalise wavelength-sorted orders; returns the fluxes and the pixels
    to keep. `errs` are divided in place."""
    n = len(wls)
    orders = [_Order(wls[i], flxs[i], None if errs is None else errs[i],
                     None if blazes is None else blazes[i],
                     ignore_windows, blaze_min) for i in range(n)]
    use = [o for o in orders if o.usable]

    def solve(some, guides):
        tasks = [o.data + (o.degree,) + g for o, g in zip(some, guides)]
        for o, coef in zip(some, parallel_map(_fit_task, tasks)):
            o.coef = coef

    solve(use, [()] * len(use))
    guides = [(o, _expected(orders, i)) for i, o in enumerate(orders)
              if o.usable and o.degree == DEGREE]
    guides = [(o, g) for o, g in guides if g is not None]
    solve([o for o, _ in guides], [g for _, g in guides])

    out, continua, keeps = [], [], []
    for i, o in enumerate(orders):
        if not o.usable:
            cont, keep = np.ones(len(o.wl)), np.zeros(len(o.wl), bool)
            out.append(np.full(len(o.wl), np.nan))
        else:
            cont = o.continuum()
            covered = np.zeros(len(o.wl), bool)
            for j in (i - 1, i + 1):
                if 0 <= j < n and orders[j].keep.sum() >= 20:
                    covered |= ((o.wl >= orders[j].wl.min())
                                & (o.wl <= orders[j].wl.max()))
            keep = (o.keep & ~(o.extrapolated() & covered)
                    & np.isfinite(cont) & (cont > 0))
            out.append(np.divide(o.raw, cont, where=cont > 0,
                                 out=np.full(len(o.wl), np.nan)))
        if errs is not None and errs[i] is not None:
            errs[i] = np.divide(errs[i], cont, where=cont > 0,
                                out=np.full(len(o.wl), np.inf))
        continua.append(cont)
        keeps.append(keep)

    if DEBUG_PLOTS:
        diagnostics.continuum(wls, [o.raw for o in orders], continua, keeps)
    return out, keeps
