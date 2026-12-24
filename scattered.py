"""Remove the scattered light that fills the gaps between the orders."""
import numpy as np
from scipy.ndimage import median_filter


def _along(traces, column, row, halfcol):
    """Columns around one, and how many rows the order nearest to `row` moves
    over them."""
    near = np.clip(np.arange(column - halfcol, column + halfcol + 1),
                   0, traces.shape[1] - 1)
    trace = traces[np.argmin(np.abs(traces[:, column] - row))]
    return near, np.round(trace[near] - trace[column]).astype(int)


def _overlapping_wings(rise1, rise2):
    """Light of both neighbouring orders in the middle of a gap, from the rise
    1 and 2 px beside it: exponential wings add up to a cosh."""
    most = max(rise2, 0) / 6
    if rise1 <= 0 or rise2 <= 4 * rise1:
        return most
    return min(2 * rise1 ** 2 / (rise2 - 4 * rise1), most)


def background(image, orders, colstep=32, halfwin=3, pad=3, tail=4,
               smooth_columns=7, quantile=25.0, halfcol=48):
    """Model the scattered-light halo under `image`: the middle of every gap,
    averaged along the orders, less the order wings that overlap there; a low
    quantile outside the order block."""
    image = np.asarray(image, dtype=float)
    nrow, ncol = image.shape

    columns = np.arange(0, ncol, colstep)
    if columns[-1] != ncol - 1:
        columns = np.append(columns, ncol - 1)

    rows = np.arange(nrow)
    traces = np.array([o.evaluate(np.arange(ncol)) for o in orders])
    window = np.arange(-halfwin, halfwin + 1)
    profiles = np.empty((len(columns), nrow))

    for j, c in enumerate(columns):
        centres = np.sort(traces[:, c])
        centres = centres[(centres >= 0) & (centres < nrow)]
        if len(centres) < 2:
            profiles[j] = np.median(image[:, c])
            continue

        spacing = float(np.median(np.diff(centres)))
        samples = list(0.5 * (centres[:-1] + centres[1:]))
        for k in range(1, tail + 1):
            below = centres[0] - pad * spacing * k
            above = centres[-1] + pad * spacing * k
            if below > 2:
                samples.append(below)
            if above < nrow - 3:
                samples.append(above)
        # anchor both detector edges so the interpolation does not run flat
        samples = np.concatenate(([2.0], np.array(sorted(samples)),
                                  [nrow - 3.0]))

        values = np.empty(len(samples))
        for k, m in enumerate(samples):
            near, shift = _along(traces, c, m, halfcol)
            strip = int(round(m)) + window[:, None] + shift
            cut = np.median(image[np.clip(strip, 0, nrow - 1), near], axis=1)
            if centres[0] < m < centres[-1]:
                middle = cut[halfwin]
                rise = [0.5 * (cut[halfwin - r] + cut[halfwin + r]) - middle
                        for r in (1, 2)]
                values[k] = middle - _overlapping_wings(*rise)
            else:
                values[k] = np.percentile(cut, quantile)

        profiles[j] = np.interp(rows, samples, values)

    if smooth_columns > 1 and len(columns) >= smooth_columns:
        profiles = median_filter(profiles, size=(smooth_columns, 1),
                                 mode="nearest")

    bg = np.empty((nrow, ncol))
    for r in range(nrow):
        bg[r] = np.interp(np.arange(ncol), columns, profiles[:, r])

    return bg


def remove_background(image, orders, verbose=False, label="", **kwargs):
    """`image` with its scattered-light halo subtracted."""
    image = np.asarray(image, dtype=float)
    bg = background(image, orders, **kwargs)
    if verbose:
        print("- scattered light removed from %s: %.1f counts median between "
              "the orders (%.1f max)" % (label or "frame", np.median(bg),
                                         np.max(bg)))
    return image - bg
