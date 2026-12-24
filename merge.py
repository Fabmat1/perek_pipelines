"""Merge the orders of one frame into a single spectrum."""
import numpy as np

import diagnostics
from blaze_model import blazes_for_orders
from continuum import poly_normalization
from tools import polyfit_reject


def _bin_edges(wave):
    """Pixel edges of a wavelength grid."""
    edges = np.empty(len(wave) + 1)
    edges[1:-1] = 0.5 * (wave[1:] + wave[:-1])
    edges[0] = wave[0] - 0.5 * (wave[1] - wave[0])
    edges[-1] = wave[-1] + 0.5 * (wave[-1] - wave[-2])
    return edges


def rebin(wave_out, wave, flux, variance):
    """Flux and variance on another grid: means weighted by the overlap of the
    pixels. Output pixels that are not fully covered get zero and infinity."""
    edges_in, edges_out = _bin_edges(wave), _bin_edges(wave_out)
    # on the union of both grids' edges each piece falls in exactly one input
    # and one output bin, and its width is its weight
    edges = np.union1d(edges_in, edges_out)
    width, middle = np.diff(edges), 0.5 * (edges[:-1] + edges[1:])
    i = np.searchsorted(edges_in, middle) - 1
    j = np.searchsorted(edges_out, middle) - 1
    inside = (i >= 0) & (i < len(wave)) & (j >= 0) & (j < len(wave_out))
    i, j, width = i[inside], j[inside], width[inside]

    def total(values):
        return np.bincount(j, weights=values, minlength=len(wave_out))

    norm = total(width)
    good = (norm > 0) & (edges_out[:-1] >= edges_in[0]) \
        & (edges_out[1:] <= edges_in[-1])
    out = np.zeros(len(wave_out)), np.full(len(wave_out), np.inf)
    np.divide(total(width * flux[i]), norm, out=out[0], where=good)
    np.divide(total(width ** 2 * variance[i]), norm ** 2, out=out[1],
              where=good)
    return out


def coadd_orders(grid, waves, fluxes, errors):
    """Error-weighted mean of the orders on a common grid."""
    weight, total = np.zeros(len(grid)), np.zeros(len(grid))
    for wave, flux, error in zip(waves, fluxes, errors):
        isort = np.argsort(wave)
        isort = isort[np.isfinite(wave[isort]) & np.isfinite(flux[isort])]
        if len(isort) < 2:
            continue
        wave, flux, error = wave[isort], flux[isort], error[isort]
        at = np.flatnonzero((grid >= wave[0]) & (grid <= wave[-1]))
        if len(at) < 2:
            continue
        flux, variance = rebin(grid[at], wave, flux, np.square(error))
        good = np.isfinite(variance) & (variance > 0)
        weight[at[good]] += 1 / variance[good]
        total[at[good]] += flux[good] / variance[good]
    covered = weight > 0
    return (np.divide(total, weight, out=np.full(len(grid), np.nan),
                      where=covered),
            np.divide(1, np.sqrt(weight), out=np.full(len(grid), np.inf),
                      where=covered))


def generate_wave_grid(wmin, wmax, resolution, sampling=2.7):
    """Logarithmic grid with `sampling` pixels per resolution element."""
    temp = (2 * sampling * resolution + 1) / (2 * sampling * resolution - 1)
    nwave = np.ceil(np.log(wmax / wmin) / np.log(temp))
    t2 = np.arange(nwave)
    return temp ** t2 * wmin


def align_orders(waves, fluxes, nedge=30):
    """Factors that make each order continue the one before it, from their
    overlap or, without one, their nearest pixels."""
    factors = [1.0]
    for (w1, f1), (w2, f2) in zip(zip(waves, fluxes),
                                  list(zip(waves, fluxes))[1:]):
        right, left = w1 > w2.min(), w2 < w1.max()
        if not right.any():
            right = w1 >= np.sort(w1)[-nedge]
        if not left.any():
            left = w2 <= np.sort(w2)[nedge - 1]
        factors.append(factors[-1] * np.nanmedian(f1[right])
                       / np.nanmedian(f2[left]))
    return factors


def bad_columns(flux, error, nsigma=5, min_orders=2):
    """Detector columns with a one-pixel dip in several orders at once.

    `flux` and `error` are (order, pixel). No spectral line does this: each
    order has another wavelength there.
    """
    def lower(a, k):
        out = np.full(a.shape, np.nan)
        out[:, k:-k] = np.minimum(a[:, :-2 * k], a[:, 2 * k:])
        return out

    sigma = np.full(flux.shape, np.nan)
    sigma[:, 2:-2] = np.sqrt(error[:, 2:-2] ** 2 + (
        error[:, :-4] ** 2 + error[:, 4:] ** 2) / 4)
    with np.errstate(invalid="ignore"):
        depth = lower(flux, 2) - flux
        dip = (depth > nsigma * sigma) \
            & (lower(flux, 1) - flux > 0.6 * depth)
    return np.flatnonzero(dip.sum(axis=0) >= min_orders)


def find_bad_columns(orders, margin, verbose=False):
    """`bad_columns` of the extracted science orders, as detector columns."""
    if len(orders) < 3:
        return np.array([], dtype=int)
    inner = slice(margin, len(orders[0].science) - margin)
    bad = margin + bad_columns(
        np.array([o.science[inner] for o in orders]),
        np.array([o.science_err[inner] for o in orders]))
    if verbose and len(bad):
        print("- bad detector columns left out: %s"
              % ", ".join(str(b) for b in bad))
    return bad


def merge_orders(orders, resolution, normalize=True, margin=2, max_wl=8900,
                 DEBUG_PLOTS=False, verbose=True):
    """Wavelength, flux and error of the merged spectrum."""
    keep = sorted((o for o in orders if o.wl.min() < max_wl),
                  key=lambda o: np.median(o.wl))
    bad = find_bad_columns(keep, margin, verbose=verbose) - margin
    wave, flux, errs, flat = (
        [np.delete(getattr(o, name)[margin:-margin], bad) for o in keep]
        for name in ("wl", "science", "science_err", "flat"))
    blazes, _ = blazes_for_orders(wave, flat, ids=[o.id for o in keep])
    if DEBUG_PLOTS:
        diagnostics.blaze(wave, flat, blazes)

    if normalize:
        if verbose: print("- normalising orders")
        flux, keeps = poly_normalization(wave, flux, errs=errs, blazes=blazes,
                                         DEBUG_PLOTS=DEBUG_PLOTS)
        wave, flux, errs = ([a[k] for a, k in zip(group, keeps)]
                            for group in (wave, flux, errs))
    else:
        factors = align_orders(wave, flux)
        flux = [f * c for f, c in zip(flux, factors)]
        errs = [e * abs(c) for e, c in zip(errs, factors)]

    if verbose: print("- merging orders")
    lit = np.concatenate([w[np.isfinite(f)] for w, f in zip(wave, flux)])
    grid = generate_wave_grid(lit.min(), lit.max(), resolution=resolution)
    return (grid,) + coadd_orders(grid, wave, flux, errs)


def order_resolution(o, wl):
    """Resolving power on an order's pixels: a line through the arc lines'
    values, held constant beyond the first and last of them."""
    x, y = o.cal_wl, o.cal_wl / o.cal_wl_fwhm
    if len(x) < 5:
        return np.full(len(wl), np.median(y) if len(y) else np.nan)
    coef = polyfit_reject(x, y, deg=1, thres=3, nit=3)
    return np.polyval(coef, np.clip(wl, x.min(), x.max()))


def median_resolution(orders, verbose=False):
    lo, mid, hi = np.percentile(
        np.concatenate([o.cal_wl / o.cal_wl_fwhm for o in orders]),
        (16, 50, 84))
    if verbose:
        print("- R = %.0f^{+%.0f}_{-%.0f}" % (mid, hi - mid, mid - lo))
    return mid


def merge_resolution(wave, orders):
    """Mean resolving power of the orders that cover each wavelength."""
    total, count = np.zeros((2, len(wave)))
    for o in orders:
        inside = (wave >= o.wl.min()) & (wave <= o.wl.max())
        res = order_resolution(o, wave[inside])
        total[inside] += np.nan_to_num(res)
        count[inside] += np.isfinite(res)
    known = count > 0
    return np.interp(wave, wave[known], total[known] / count[known])
