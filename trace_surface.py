"""Smooth trace geometry of a whole echelle frame.

One surface y(x, k) in pixel and relative order number k is fitted to all
orders. Missing orders are placed by it, and it grows outwards order by order
for as long as there is light along the predicted trace.
"""
import numpy as np

from arc_solution import Surface, robust_std
from orders import SpectralOrder

FWHM = 2 * np.sqrt(2 * np.log(2))

#: polynomial degree along the dispersion and in order number
DEGREE = (3, 6)


class TraceSurface(Surface):
    """Row of the trace as a 2D Chebyshev series."""

    def fit(self, x, k, y, weight=None, floor=0.1):
        weight = np.ones(len(x)) if weight is None else weight
        basis = self.basis(x, k)
        keep = np.ones(len(x), bool)
        for _ in range(8):
            self.coef = np.linalg.lstsq(basis[keep] * weight[keep, None],
                                        y[keep] * weight[keep], rcond=None)[0]
            resid = y - basis @ self.coef
            keep = np.abs(resid) < max(5 * robust_std(resid[keep]), floor)
        self.keep = keep
        self.rms = float(np.std(resid[keep]))
        return self

    def __call__(self, x, k):
        x, k = np.broadcast_arrays(np.asarray(x, float), np.asarray(k, float))
        return self.basis(x, k) @ self.coef


def number_traces(rows):
    """Relative order number of each trace from the row spacing; NaN for
    traces that lie between orders."""
    rows = np.asarray(rows, dtype=float)
    isort = np.argsort(rows)
    y = rows[isort]
    gap = np.diff(y)
    mid, half = np.mean(y), np.ptp(y) / 2
    u = (0.5 * (y[1:] + y[:-1]) - mid) / half

    # the spacing varies smoothly; count the orders in wider gaps
    count = np.ones(len(gap))
    for _ in range(10):
        weight = np.ones(len(gap))
        for _ in range(20):
            coef = np.polyfit(u, gap / count, 2, w=np.sqrt(weight))
            weight = 1 / np.maximum(
                np.abs(gap / count - np.polyval(coef, u)), 0.1)
        new = np.maximum(np.round(gap / np.polyval(coef, u)), 1)
        if np.array_equal(new, count):
            break
        count = new

    off = np.abs(gap / np.polyval(coef, u) - 1)
    start = int(np.argmin(np.where(np.abs(u) < 0.4, off, np.inf)))
    k = np.full(len(y), np.nan)
    k[start] = 0
    for step in (1, -1):
        last, j = start, start + step
        while 0 <= j < len(y):
            space = np.polyval(coef, (0.5 * (y[j] + y[last]) - mid) / half)
            exact = (y[j] - y[last]) / space
            n = np.round(exact)
            if n != 0 and abs(exact - n) < 0.2 * np.sqrt(abs(n)):
                k[j] = k[last] + n
                last = j
            j += step
    out = np.full(len(y), np.nan)
    out[isort] = k
    return out


def measure_light(frame, trace, spacing, nblock=16, nsigma=5):
    """Offset of the light from a trace in blocks of columns.

    Columns: x, offset, its error (NaN where there is no light).
    """
    ny, nx = frame.shape
    half = int(np.clip(spacing // 2, 4, 10))
    off = np.arange(-half, half + 1)
    row = np.round(trace).astype(int)
    inside = (row >= half) & (row < ny - half)
    out = []
    for x in np.array_split(np.arange(nx), nblock):
        x = x[inside[x]]
        if len(x) < 20:
            continue
        stamp = frame[row[x, None] + off, x[:, None]]
        cut = np.median(stamp, axis=0)
        noise = 1.253 * 1.4826 * np.median(np.abs(stamp - cut), axis=0) \
            / np.sqrt(len(x))
        noise = float(np.sqrt(np.mean(noise ** 2))) + 1e-9
        cut = cut - np.interp(off, [-half + 1, half - 1],
                              [cut[:3].min(), cut[-3:].min()])
        near = np.abs(off) <= 4
        amp = cut[near].max()
        if amp < nsigma * noise:
            out.append((x.mean(), np.nan, np.nan))
            continue
        centre = off[near][np.argmax(cut[near])]
        for _ in range(12):
            w = np.exp(-0.5 * ((off - centre) / 2.2) ** 2) * np.maximum(cut, 0)
            centre = np.sum(w * off) / np.sum(w)
        out.append((x.mean(), centre - np.mean(trace[x] - row[x]),
                    2 * noise / amp))
    return np.array(out).reshape(-1, 3)


def fit_trace_surface(orders, frame, min_coverage=0.8, max_new=12,
                      min_blocks=8):
    """Surface through the traces of `orders` and the light in `frame`.

    Returns (surface, order numbers it covers, order number per trace).
    """
    frame = np.asarray(frame, dtype=float)
    nx = frame.shape[1]
    columns = np.arange(nx)
    k = number_traces([np.polyval(o.solution, nx / 2) for o in orders])

    x, order, y = [], [], []
    for o, kk in zip(orders, k):
        px = np.asarray(o.pixel_x, dtype=float)
        if not np.isfinite(kk) or np.ptp(px) < min_coverage * nx:
            continue
        good = np.ones(len(px), bool) if o.pixel_mask_good is None \
            else np.asarray(o.pixel_mask_good, bool)
        x.append(px[good])
        y.append(np.asarray(o.pixel_y, dtype=float)[good])
        order.append(np.full(good.sum(), kk))
    if len(x) < 15:
        raise ValueError("only %d complete traces" % len(x))
    x, order, y = map(np.concatenate, (x, order, y))

    def fit(x, order, y, weight=None):
        return TraceSurface(nx, (order.min(), order.max()), DEGREE).fit(
            x, order, y, weight)

    # traces that jump between orders
    surface = fit(x, order, y)
    stray = [kk for kk in np.unique(order)
             if surface.keep[order == kk].mean() < 0.5]
    good = ~np.isin(order, stray)
    x, order, y = x[good], order[good], y[good]
    surface = fit(x, order, y)

    def light(kk):
        trace = surface(columns, kk)
        spacing = float(np.median(np.abs(trace - surface(
            columns, kk + (1 if kk < np.mean(order) else -1)))))
        t = measure_light(frame, trace, spacing)
        ok = np.isfinite(t[:, 1]) & (np.abs(t[:, 1]) < 0.25 * spacing)
        if ok.any():
            ok &= np.abs(t[:, 1] - np.median(t[ok, 1])) < 1
        return t[ok, 0], (trace[np.round(t[ok, 0]).astype(int)]
                          + t[ok, 1]), t[ok, 2]

    for step in (1, -1):
        for _ in range(max_new):
            new = (order.max() if step > 0 else order.min()) + step
            px, py, _ = light(new)
            if len(px) < min_blocks:
                break
            x = np.append(x, px)
            y = np.append(y, py)
            order = np.append(order, np.full(len(px), new))
            surface = fit(x, order, y)

    # every order measured again, now from the light alone
    lo, hi = order.min(), order.max()
    for _ in range(2):
        rows = [(kk,) + light(kk) for kk in np.arange(lo, hi + 1)]
        x = np.concatenate([r[1] for r in rows])
        y = np.concatenate([r[2] for r in rows])
        err = np.concatenate([r[3] for r in rows])
        order = np.concatenate([np.full(len(r[1]), r[0]) for r in rows])
        surface = TraceSurface(nx, (lo, hi), DEGREE).fit(
            x, order, y, 1 / np.hypot(err, 0.03))
    return surface, np.arange(lo, hi + 1), k


def _width_surface(orders, k, nx, ks, min_coverage=0.8):
    """Trace FWHM against pixel and order, from the complete traces."""
    x, order, width = [], [], []
    for o, kk in zip(orders, k):
        px = np.asarray(o.pixel_x, dtype=float)
        if kk in ks and np.ptp(px) >= min_coverage * nx:
            x.append(px)
            width.append(np.asarray(o.order_width, dtype=float))
            order.append(np.full(len(px), kk))
    x, order, width = map(np.concatenate, (x, order, width))
    lo, hi = order.min(), order.max()
    surface = TraceSurface(nx, (lo, hi), (3, 4)).fit(x, order, width,
                                                     floor=0.3)
    # held constant beyond the outermost complete trace
    return lambda px, kk: np.clip(surface(px, np.clip(kk, lo, hi)), 2.0, 9.0)


def regular_orders(orders, frame, verbose=False):
    """Orders with their traces taken from one smooth surface: gaps filled,
    faint outer orders added, stray traces gone."""
    nx = np.shape(frame)[1]
    surface, ks, k = fit_trace_surface(orders, frame)
    width = _width_surface(orders, k, nx, ks)
    columns = np.linspace(0, nx - 1, 100)
    out = []
    for i, kk in enumerate(ks):
        o = SpectralOrder(i + 1)
        o.pixel_x = columns
        o.pixel_y = surface(columns, kk)
        o.pixel_y_err = np.full(len(columns), surface.rms)
        o.order_width = width(columns, kk)
        o.pixel_mask_good = np.ones(len(columns), bool)
        o.solution = np.polyfit(columns, o.pixel_y, 3)
        o.rms = surface.rms
        out.append(o)
    if verbose:
        found = {kk for kk in k if np.isfinite(kk)}
        print("- %d orders on one trace surface (rms %.3f px): %d added, "
              "%d stray traces dropped"
              % (len(out), surface.rms, len(set(ks) - found),
                 len(orders) - len(found & set(ks))))
    return out
