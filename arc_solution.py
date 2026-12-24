"""Wavelength solution of a whole arc at once.

One smooth surface m*lambda(x, m) is fitted to the ThAr lines of all orders.
Order numbers and the shift against the seed come from counting arc lines that
land on catalogue wavelengths.
"""
import warnings

import numpy as np
from numpy.polynomial import chebyshev
from scipy.ndimage import median_filter, percentile_filter
from scipy.signal import find_peaks

from grating import C_KMS, order_numbers

FWHM = 2 * np.sqrt(2 * np.log(2))

#: polynomial degree of the surface along the dispersion and in order number
DEGREE = (5, 4)

#: arc lines an order needs before it gets a solution
MIN_LINES = 5

#: share of the strong arc lines that has to match the catalogue
MIN_MATCH = 0.3


def robust_std(v):
    return 1.4826 * float(np.median(np.abs(v))) if len(v) else np.inf


def fit_peaks(y, nsigma=6.0, half=4, gain=1.4, nit=25):
    """Gaussian plus constant at every peak of one extracted order.

    Columns: centre (first pixel = 1), its error, FWHM, amplitude.
    """
    y = np.nan_to_num(np.asarray(y, dtype=float))
    z = y - percentile_filter(y, 20, 101)
    noise = max(robust_std(np.diff(z)) / np.sqrt(2), 1e-6)
    peak, _ = find_peaks(z, height=nsigma * noise, distance=4)
    peak = peak[(peak > half) & (peak < len(y) - half - 1)]
    if len(peak) == 0:
        return np.zeros((0, 4))

    k = np.arange(-half, half + 1)
    data = z[peak[:, None] + k]
    amp = data.max(axis=1)
    cen, sig, base = np.zeros(len(peak)), np.full(len(peak), 1.5), \
        np.zeros(len(peak))
    # 2% of the peak stands for the line profile not being a Gaussian
    w = 1 / np.sqrt(np.maximum(data, 0) / gain + noise ** 2
                    + (0.02 * amp[:, None]) ** 2)
    for _ in range(nit):
        u = (k - cen[:, None]) / sig[:, None]
        e = np.exp(-0.5 * u ** 2)
        slope = amp[:, None] * e * u / sig[:, None]
        jac = np.stack([e, slope, slope * u, np.ones_like(e)], axis=2) \
            * w[..., None]
        resid = (data - amp[:, None] * e - base[:, None]) * w
        hess = np.einsum("nki,nkj->nij", jac, jac)
        damp = 1e-3 * np.einsum("nii->ni", hess) + 1e-12
        hess = hess + damp[:, :, None] * np.eye(4)
        step = np.linalg.solve(hess, np.einsum("nki,nk->ni", jac, resid)
                               [..., None])[..., 0]
        amp = np.maximum(amp + step[:, 0], 1e-3)
        cen = np.clip(cen + np.clip(step[:, 1], -0.7, 0.7), -2, 2)
        sig = np.clip(sig + np.clip(step[:, 2], -0.4, 0.4), 0.6, 0.8 * half)
        base = base + step[:, 3]
    err = np.sqrt(np.linalg.inv(hess)[:, 1, 1])
    return np.column_stack([peak + 1 + cen, err, FWHM * sig, amp])


def measure_order(y, nsigma=6.0, ntop=20, saturated=None):
    """`fit_peaks` in a window that suits the order's own line width, keeping
    the lines of about that width. The focus varies a lot across the orders.

    Peaks on `saturated` pixels are left out: argon lines bleed along the
    columns through many orders."""
    width = 4.0
    for half in (7, None):
        if half is None:
            half = int(np.clip(np.round(width), 4, 9))
        table = fit_peaks(y, nsigma=nsigma, half=half)
        if saturated is not None:
            table = table[~saturated[np.round(table[:, 0]).astype(int) - 1]]
        if len(table) == 0:
            return table
        top = table[np.argsort(-table[:, 3])[:ntop], 2]
        # blends only ever make a line wider
        width = float(np.percentile(top, 30))
    ok = (table[:, 1] < 0.25) & (table[:, 2] > 0.65 * width) \
        & (table[:, 2] < 1.5 * width)
    return table[ok]


class Surface:
    """m*lambda as a 2D Chebyshev series in pixel and order number."""

    def __init__(self, npix, m_range, degree=DEGREE):
        self.npix = npix
        self.m_range = m_range
        self.degree = degree
        self.coef = None

    def basis(self, x, m, degree=None):
        nx, nm = self.degree if degree is None else degree
        lo, hi = self.m_range
        bx = chebyshev.chebvander(2 * (x - 1) / (self.npix - 1) - 1, nx)
        bm = chebyshev.chebvander(2 * (m - lo) / (hi - lo) - 1, nm)
        return (bx[..., :, None] * bm[..., None, :]).reshape(x.shape + (-1,))

    def fit(self, x, m, wave, weight=None):
        weight = np.ones(len(x)) if weight is None else weight
        self.coef = np.linalg.lstsq(
            self.basis(x, m) * weight[:, None], m * wave * weight,
            rcond=None)[0]
        return self

    def __call__(self, x, m):
        x, m = np.broadcast_arrays(np.asarray(x, float), np.asarray(m, float))
        return self.basis(x, m) @ self.coef / m

    def dispersion(self, x, m):
        return self(np.asarray(x) + 0.5, m) - self(np.asarray(x) - 0.5, m)


class Seed:
    """Rough geometry from an identified arc: a surface, and m against row."""

    def __init__(self, surface, row_to_m, rows):
        self.surface = surface
        self.row_to_m = row_to_m
        self.rows = rows

    def order_at(self, rows):
        return np.polyval(self.row_to_m, np.asarray(rows) - self.rows)


def seed_from_tables(tables, npix=2048, min_lines=5):
    """Seed from {aperture row: line table}; wrong tables are outvoted."""
    rows, centres, lines = [], [], []
    for row, table in sorted(tables.items()):
        x, wave = np.asarray(table)[:, 0], np.asarray(table)[:, 2]
        if len(x) < min_lines:
            continue
        coef = np.polyfit(x - npix / 2, wave, 2)
        rows.append(row)
        centres.append(coef[-1])
        lines.append((x, wave))
    m = order_numbers(centres)
    placed = np.isfinite(m)
    if placed.sum() < 10:
        raise ValueError("the reference line tables do not form an echelle")

    x = np.concatenate([q[0] for q, p in zip(lines, placed) if p])
    wave = np.concatenate([q[1] for q, p in zip(lines, placed) if p])
    order = np.concatenate([np.full(len(q[0]), mm)
                            for q, mm, p in zip(lines, m, placed) if p])
    m_range = (np.nanmin(m), np.nanmax(m))
    keep = np.ones(len(x), bool)
    # a stiff surface first: it cannot follow a misidentified order
    for degree in ((2, 2), (3, 2), (4, 3), DEGREE):
        for _ in range(8):
            surface = Surface(npix, m_range, degree).fit(
                x[keep], order[keep], wave[keep])
            v = (surface(x, order) - wave) / wave * C_KMS
            new = np.abs(v) < max(5 * robust_std(v[keep]), 0.5)
            if (new == keep).all():
                break
            keep = new
    rows = np.asarray(rows, dtype=float)[placed]
    mid = float(np.mean(rows))
    row_to_m = np.polyfit(rows - mid, m[placed], 4)
    return Seed(surface, row_to_m, mid)


def nearest(catalogue, wave):
    """Index of the closest entry of a sorted catalogue."""
    i = np.clip(np.searchsorted(catalogue, wave), 1, len(catalogue) - 1)
    return np.where(wave - catalogue[i - 1] < catalogue[i] - wave, i - 1, i)


def bright_lines(wave, intensity, nblock=60, nkeep=40):
    """The brightest lines in each of `nblock` equal steps of log(wave)."""
    block = np.minimum((nblock * np.log(wave / wave[0])
                        / np.log(wave[-1] / wave[0])).astype(int), nblock - 1)
    order = np.lexsort((-intensity, block))
    first = np.searchsorted(block[order], np.arange(nblock))
    rank = np.arange(len(wave)) - first[block[order]]
    return np.sort(wave[order[rank < nkeep]])


def unblended_lines(wave, intensity, fwhm, tolerance):
    """Mask of the lines whose centroid other lines move by less than
    `tolerance`, for line profiles of width `fwhm` (all per line, same unit)."""
    sigma = fwhm / FWHM
    pull = np.zeros(len(wave))
    for k in range(1, len(wave)):
        # shift of a Gaussian fit by a weak Gaussian neighbour
        step = wave[k:] - wave[:-k]
        reach = step < 4 * np.maximum(sigma[k:], sigma[:-k])
        if not reach.any():
            break
        ratio = intensity[k:] / intensity[:-k]
        pull[:-k] += np.where(reach, ratio * step * np.exp(
            -step ** 2 / (4 * sigma[:-k] ** 2)), 0)
        pull[k:] += np.where(reach, step / ratio * np.exp(
            -step ** 2 / (4 * sigma[k:] ** 2)), 0)
    return pull < tolerance


def _lines_at_resolution(wave, intensity, peaks, m, seed, max_pull=0.03):
    """Catalogue lines that stay unblended at the width measured in each
    order; `max_pull` in units of that width."""
    centre, width, scale = [], [], []
    lo, hi = seed.surface.m_range
    mid = 0.5 * (seed.surface.npix + 1)
    for mm, p in zip(m, peaks):
        if np.isfinite(mm) and lo <= mm <= hi and len(p) >= 8:
            centre.append(float(seed.surface(mid, mm)))
            scale.append(abs(float(seed.surface.dispersion(mid, mm))))
            width.append(np.percentile(p[np.argsort(-p[:, 3])[:20], 2], 30))
    isort = np.argsort(centre)
    centre, width, scale = (np.asarray(a)[isort]
                            for a in (centre, width, scale))
    width = median_filter(width, 5, mode="nearest") * scale
    fwhm = np.interp(wave, centre, width)
    return wave[unblended_lines(wave, intensity, fwhm, max_pull * fwhm)]


def line_errors(err, amp):
    """Centroid errors in pixels, with what unlisted neighbours add: a fainter
    line is pulled further. Measured on lines seen every night."""
    bright = np.percentile(amp, 90)
    return np.hypot(err, 0.035 * np.maximum(amp / bright, 1e-3) ** -0.37)


def identify_orders(peaks, rows, seed, catalogue, max_row_shift=70.0,
                    max_pix_shift=40.0, max_tilt=5, ntop=25, step=0.5):
    """Order number of every trace, and the pixel shift against the seed.

    The shift may run linearly with order number, by up to `max_tilt` pixels
    either way at the outer orders. Returns (order numbers with NaN for surplus
    traces, shift at mid-range, tilt, match fraction, match fraction of the
    best different numbering).
    """
    rows = np.asarray(rows, dtype=float)
    top = [p[np.argsort(-p[:, 3])[:ntop], 0] for p in peaks]
    index = np.repeat(np.arange(len(top)), [len(t) for t in top])
    x = np.concatenate(top)
    pad = int(max_tilt / step)
    shifts = step * np.arange(-int(max_pix_shift / step) - pad,
                              int(max_pix_shift / step) + pad + 1)
    centre = np.arange(pad, len(shifts) - pad)
    lo, hi = seed.surface.m_range

    trials = {}
    for dy in np.arange(-max_row_shift, max_row_shift + 1):
        exact = seed.order_at(rows - dy)
        off = np.abs(exact - np.round(exact))
        inside = (exact > lo - 0.5) & (exact < hi + 0.5)
        if inside.sum() < 0.3 * len(rows):
            continue
        m = np.round(exact)
        for mm in np.unique(m):         # one trace per order
            same = np.flatnonzero(m == mm)
            m[same[same != same[np.argmin(off[same])]]] = np.nan
        misfit = float(np.median(off[inside]))
        key = tuple(np.nan_to_num(m, nan=-1))
        if key not in trials or misfit < trials[key][0]:
            trials[key] = (misfit, m)

    results = []
    for misfit, m in trials.values():
        if misfit > 0.3:
            continue
        mx = m[index]
        use = np.isfinite(mx) & (mx >= lo) & (mx <= hi)
        if use.sum() < 50:
            continue
        xs, ms = x[use], mx[use]
        disp = np.abs(seed.surface.dispersion(xs, ms))
        wave = seed.surface(xs[None] - shifts[:, None], ms[None])
        hit = np.abs(wave - catalogue[nearest(catalogue, wave)]) < 0.6 * disp
        u = 2 * (ms - lo) / (hi - lo) - 1
        best = (-1.0, 0.0, 0.0)
        for tilt in range(-max_tilt, max_tilt + 1):
            at = centre[:, None] + np.round(tilt * u / step).astype(int)
            frac = hit[at, np.arange(len(xs))].mean(axis=1)
            k = int(np.argmax(frac))
            if frac[k] > best[0]:
                best = (float(frac[k]), float(shifts[centre[k]]), float(tilt))
        results.append(best + (m,))
    if not results:
        raise ValueError("the traces do not match the order pattern")
    results.sort(key=lambda r: -r[0])
    score, shift, tilt, m = results[0]
    other = [r[0] for r in results[1:]
             if np.nanmedian(np.abs(r[3] - m)) >= 1]
    return m, shift, tilt, score, max(other, default=0.0)


def _drift_to_seed(seed, x, m, strong, shift, tilt, catalogue):
    """Pixel coordinates mapped onto the seed's: shift, tilt, stretch."""
    surface = seed.surface
    lo, hi = surface.m_range
    at = x - shift - tilt * (2 * (m - lo) / (hi - lo) - 1)
    disp = surface.dispersion(x, m)
    for radius, degree in ((2.5, (0, 1)), (2.0, (1, 1)),
                           (1.2, (1, 2)), (0.8, (2, 2)), (0.6, (2, 2))):
        wave = surface(at, m)
        d = (wave - catalogue[nearest(catalogue, wave)]) / disp
        basis = surface.basis(x, m, degree)
        # chance matches are uniform in d: find the peak before fitting
        use = strong & (np.abs(d) < radius)
        coef = np.zeros(basis.shape[1])
        width = radius
        for _ in range(12):
            r = d - basis @ coef
            weight = np.exp(-0.5 * (r[use] / width) ** 2)
            coef = np.linalg.lstsq(basis[use] * weight[:, None],
                                   d[use] * weight, rcond=None)[0]
            width = max(0.75 * width, 0.15)
        at = at - basis @ coef
    return at


def _joins(offset, amp, width=0.25, reach=1.5, ntop=20):
    """Lines of an order not yet in the fit that agree on one offset (pixels)
    to the catalogue; none unless a quarter of the strongest ones do."""
    strong = np.zeros(len(offset), bool)
    strong[np.argsort(-amp)[:ntop]] = True
    trial = np.arange(-reach, reach + 0.01, 0.05)
    hits = np.abs(offset[:, None] - trial) < width
    count = hits[strong].sum(axis=0)
    k = int(np.argmax(count))
    if count[k] < max(MIN_LINES, strong.sum() / 4):
        return np.zeros(len(offset), bool)
    return hits[:, k]


def _fit_surface(x, order, err, amp, wave, disp, catalogue, npix):
    """Surface through the catalogue lines, starting from approximate
    wavelengths (NaN for orders the seed lacks) and growing order by order."""
    weight = 1 / err
    member = np.isfinite(wave)
    wave = np.where(member, wave, 0.0)
    refused = set()
    for step in range(60):
        match = catalogue[nearest(catalogue, wave)]
        radius = max(0.5 - 0.05 * step, 0.3)
        near = member & (np.abs(wave - match) < radius * disp)
        keep = near
        for _ in range(5):
            if keep.sum() < 100:
                raise ValueError("only %d arc lines identified" % keep.sum())
            surface = Surface(npix, (order[keep].min(), order[keep].max()))
            surface.fit(x[keep], order[keep], match[keep], weight[keep])
            z = (match - surface(x, order)) / disp / err
            keep = near & (np.abs(z) < max(3 * robust_std(z[keep]), 1))
        wave = surface(x, order)
        if step < 4:
            continue

        # let the next order on either side in, once
        joined = False
        for m in (order[keep].min() - 1, order[keep].max() + 1):
            new = np.flatnonzero(order == m)
            if m in refused or len(new) < MIN_LINES:
                continue
            refused.add(m)
            near_new = catalogue[nearest(catalogue, wave[new])]
            ok = _joins((near_new - wave[new]) / disp[new], amp[new])
            if ok.any():
                member[new] = True
                # start from where its own lines put it
                own = np.median(near_new[ok] - wave[new][ok])
                wave[new] = wave[new] + own
                joined = True
        if not joined and step > 8:
            break
    return surface, keep, match


def _confirm_numbers(m, rows, index, order, keep):
    """Order numbers rechecked against the rows of the traces whose lines were
    identified. Traces between orders get NaN."""
    lines = np.bincount(index[keep], minlength=len(m))
    sure = np.isfinite(m) & (lines >= MIN_LINES)
    mid, half = np.mean(rows[sure]), np.ptp(rows[sure]) / 2
    u = (rows - mid) / half
    good = sure.copy()
    for _ in range(5):
        coef = np.polyfit(u[good], m[good], 4)
        off = np.abs(np.polyval(coef, u) - m)
        good = sure & (off < 0.25)
    exact = np.polyval(coef, u)
    out = np.where(np.abs(exact - np.round(exact)) < 0.25,
                   np.round(exact), np.nan)
    for mm in np.unique(out[np.isfinite(out)]):     # one trace per order
        same = np.flatnonzero(out == mm)
        best = same[np.lexsort((np.abs(exact[same] - mm), -lines[same]))[0]]
        out[same[same != best]] = np.nan
    return out


def solve_arc(spectra, rows, seed, catalogue, intensity=None, saturated=None,
              verbose=False):
    """Solve one arc. `spectra` are the extracted orders, `rows` their traces'
    rows at the detector centre, `saturated` a pixel mask per order.

    With `intensity` the catalogue is cut to the lines that are unblended at
    the measured resolution. Returns a dict: `m` per order, `surface`, the line
    table and the scores.
    """
    npix = len(spectra[0])
    rows = np.asarray(rows, dtype=float)
    catalogue = np.asarray(catalogue, dtype=float)
    isort = np.argsort(catalogue)
    catalogue = catalogue[isort]
    if saturated is None:
        saturated = [None] * len(spectra)
    peaks = [measure_order(y, saturated=bad)
             for y, bad in zip(spectra, saturated)]
    strongest = catalogue
    if intensity is not None:
        intensity = np.asarray(intensity, dtype=float)[isort]
        strongest = bright_lines(catalogue, intensity)
    m, shift, tilt, score, other = identify_orders(peaks, rows, seed, strongest)
    if score < 1.5 * other or score < MIN_MATCH:
        raise ValueError("order numbers are ambiguous: %.0f%% of the arc lines "
                         "match, %.0f%% for another numbering"
                         % (100 * score, 100 * other))

    if intensity is not None:
        catalogue = _lines_at_resolution(catalogue, intensity, peaks, m, seed)

    full = np.concatenate(peaks)
    full[:, 1] = line_errors(full[:, 1], full[:, 3])
    full_index = np.repeat(np.arange(len(peaks)), [len(p) for p in peaks])
    lo, hi = seed.surface.m_range
    for final in (False, True):
        good = np.isfinite(m[full_index])
        table, index = full[good], full_index[good]
        order = m[index]
        x, err, amp = table[:, 0], table[:, 1], table[:, 3]
        disp = np.abs(seed.surface.dispersion(x, np.clip(order, lo, hi)))
        inside = (order >= lo) & (order <= hi)
        at = _drift_to_seed(seed, x[inside], order[inside],
                            amp[inside] > np.median(amp[inside]), shift, tilt,
                            catalogue)
        wave = np.full(len(x), np.nan)
        wave[inside] = seed.surface(at, order[inside])
        surface, keep, match = _fit_surface(x, order, err, amp, wave, disp,
                                            catalogue, npix)
        if final:
            break
        checked = _confirm_numbers(m, rows, index, order, keep)
        if np.array_equal(checked, m, equal_nan=True):
            break
        m = checked

    wave = surface(x[keep], order[keep])
    v = (match[keep] - wave) / wave * C_KMS
    if verbose:
        print("- arc: %d lines in orders m = %d-%d, scatter %.3f km/s, shift "
              "%+.1f px against the seed" % (keep.sum(), order[keep].min(),
                                             order[keep].max(),
                                             robust_std(v), shift))
        print("  %.0f%% of the strong lines match the catalogue, %.0f%% for "
              "the next best numbering" % (100 * score, 100 * other))
    return {"m": m, "surface": surface, "shift": shift, "score": score,
            "other": other, "index": index[keep], "x": x[keep],
            "order": order[keep], "wave": match[keep],
            "fwhm": table[keep, 2], "resid": v}


def apply_solution(orders, solution, min_lines=MIN_LINES, verbose=False):
    """Store the solution on the orders; those beyond the lines get none."""
    pix = np.arange(len(orders[0].comparison)) + 1.0
    count = np.bincount(solution["index"], minlength=len(orders))
    m = solution["m"]
    # the surface holds a little beyond the last well-sampled order
    reached = m[count >= 3]
    for i, o in enumerate(orders):
        o.wl = None
        o.order_number = None
        if not np.isfinite(m[i]) or m[i] < reached.min() \
                or m[i] > reached.max():
            continue
        mine = solution["index"] == i
        wl = solution["surface"](pix, m[i])
        if (np.diff(wl) >= 0).any() and (np.diff(wl) <= 0).any():
            warnings.warn("order %d dropped: its solution turns over" % m[i])
            continue
        o.order_number = int(m[i])
        o.wl = wl
        o.pix = np.arange(len(pix))
        o.dispersion_ok = True
        o.wl_predicted = bool(count[i] < min_lines)
        o.cal_pix = solution["x"][mine]
        o.cal_wl = solution["wave"][mine]
        o.cal_pix_fwhm = solution["fwhm"][mine]
        o.cal_wl_fwhm = o.cal_pix_fwhm * np.abs(
            solution["surface"].dispersion(o.cal_pix, m[i]))
    if verbose:
        got = sorted(o.order_number for o in orders if o.wl is not None)
        gaps = sorted(set(range(got[0], got[-1] + 1)) - set(got))
        print("- %d orders solved, m = %d-%d%s"
              % (len(got), got[0], got[-1],
                 "; not traced: %s" % gaps if gaps else ""))
    return orders
