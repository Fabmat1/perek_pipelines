"""One echelle order: its trace, extraction and flat-fielding."""
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import maximum_filter, median_filter
from scipy.special import erf

#: raw counts above which a 16-bit pixel is taken as saturated
SATURATION = 55000

#: counts below which a flat holds no usable light; it levels off there, so
#: that the division stays finite and the blaze model takes over
FLAT_FLOOR = 0.5

#: pixel-response amplitude where the flat cannot measure it
FIXED_PATTERN = 0.0026

#: share of the order profile that has to be left in a column with a hit
MIN_PROFILE = 0.2

#: relative uncertainty of the flux filled in for the rest
FILL_ERROR = 0.08

FWHM = 2 * np.sqrt(2 * np.log(2))


def gaussian_pixel_weights(y_pixels, y0, sigma, valid):
    """Pixel-integrated Gaussian weights; every row sums to 1."""
    y_low = (y_pixels - 0.5 - y0) / (np.sqrt(2) * sigma)
    y_high = (y_pixels + 0.5 - y0) / (np.sqrt(2) * sigma)
    weights = np.where(valid, 0.5 * (erf(y_high) - erf(y_low)), 0.0)
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, total, out=weights, where=total > 0)


def _mad(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def pixel_response(half1, half2, window=25, nsigma=3.0):
    """Amplitude p of the detector's pixel response and the noise s of the
    flat, from two half flats that share nothing but the detector:

        p^2 = <r1 r2>,  p^2 + s^2 = <((r1+r2)/2)^2>,
        r = flat / median(flat, window) - 1
    """
    r = []
    for half in (half1, half2):
        smooth = median_filter(half, size=window)
        ratio = np.divide(half, smooth, out=np.ones_like(half),
                          where=smooth != 0) - 1
        cut = max(len(ratio) // 10, 1)
        r.append(ratio[cut:-cut])
    r1, r2 = r
    # a fixed cut would keep the structure and throw away the noise
    keep = np.ones(len(r1), bool)
    for _ in range(3):
        scale = _mad(0.5 * (r1 + r2)[keep])
        if keep.sum() < 50 or scale <= 0:
            break
        keep = (np.abs(r1) < 5 * scale) & (np.abs(r2) < 5 * scale)
    if keep.sum() <= 50:
        return 0.0, np.inf
    product = (r1 * r2)[keep]
    p2 = np.mean(product)
    total = np.mean(np.square(0.5 * (r1 + r2)[keep]))
    # n/3 because the high-passed ratio is not independent
    if p2 < nsigma * np.std(product) / np.sqrt(len(product) / 3):
        p2 = 0.0
    return float(np.sqrt(p2)), float(max(np.sqrt(max(total - p2, 0)), 1e-5))


def flat_field(flat, halves=None, window=25, max_window=601, target=0.02):
    """What to divide an order by, and the relative error this leaves in every
    pixel. The flat is smoothed; its pixel response comes on top, weighted by
    how well the two `halves` measure it."""
    local = median_filter(flat, size=window)
    # a faint flat is smoothed until its noise falls below `target`
    noise = _mad(flat - local) / max(np.median(local), 1e-9)
    wide = np.clip((1.253 * noise / target) ** 2, window, max_window)
    smooth = median_filter(flat, size=int(wide))
    smooth = np.hypot(np.maximum(smooth, 0), FLAT_FLOOR)
    if halves is None:
        return smooth, smooth, FIXED_PATTERN

    p, s = pixel_response(*halves, window=window)
    w = p ** 2 / (p ** 2 + s ** 2)
    if w == 0:
        return smooth, smooth, FIXED_PATTERN
    pixel = np.divide(flat, local, out=np.ones_like(flat), where=local != 0)
    divisor = smooth * (1 + np.clip(w * (pixel - 1), -0.5, 0.5))
    return smooth, divisor, float(np.hypot((1 - w) * max(p, FIXED_PATTERN),
                                           w * s))


class SpectralOrder:
    def __init__(self, id):
        self.id = id
        # trace: cubic for the row, FWHM at some columns
        self.solution = None
        self.pixel_x = None
        self.order_width = None
        # wavelengths and arc lines
        self.order_number = None
        self.wl = None
        self.wl_night = None
        self.wl_predicted = False
        self.cal_pix = None
        self.cal_wl = None
        self.cal_wl_fwhm = None
        # spectra
        self.arc = None
        self.flat = None
        self.divisor = None
        self.pattern = FIXED_PATTERN
        self.science = None
        self.science_err = None

    def evaluate(self, x):
        return np.polyval(self.solution, x)

    def aperture(self, ny, nx):
        """Columns, rows and weights of the extraction aperture. It is narrow
        because the orders are close together."""
        columns = np.arange(nx)
        sigma = interp1d(self.pixel_x, self.order_width, bounds_error=False,
                         fill_value=np.mean(self.order_width))(columns) / FWHM
        centre = np.broadcast_to(self.evaluate(columns), nx)
        half = 5 if self.id > 8 else 4
        rows = np.round(centre).astype(int)[:, None] + np.arange(-half, half)
        weights = gaussian_pixel_weights(
            rows, centre[:, None], sigma[:, None], (rows >= 0) & (rows < ny))
        return columns, np.clip(rows, 0, ny - 1), weights

    def extract(self, image):
        """Weighted sum of a bias-subtracted image over the aperture."""
        columns, rows, weights = self.aperture(*image.shape)
        return np.einsum("ij,ij->i", image[rows, columns[:, None]], weights)

    def extract_variance(self, image, gain, read_noise):
        """Variance of `extract` in ADU^2, from the image with its scattered
        light."""
        columns, rows, weights = self.aperture(*image.shape)
        variance = np.maximum(image[rows, columns[:, None]], 0) / gain \
            + (read_noise / gain) ** 2
        return np.einsum("ij,ij->i", variance, np.square(weights))

    def saturated_columns(self, raw, reach=0):
        """Columns within `reach` pixels of a saturated one."""
        columns, rows, _ = self.aperture(*raw.shape)
        return maximum_filter((raw[rows, columns[:, None]]
                               > SATURATION).any(axis=1), 2 * reach + 1)

    def set_flat(self, flat, halves=None):
        """Flat field from the clean master flat and its two halves."""
        self.flat, self.divisor, self.pattern = flat_field(
            self.extract(flat),
            None if halves is None else [self.extract(h) for h in halves])

    def repair(self, clean, image, hits, gain, read_noise):
        """Spectrum and variance without the pixels in the mask `hits`, filled
        in from the order profile nearby. Columns with too little left are
        interpolated and get an infinite variance."""
        flux = self.extract(clean)
        variance = self.extract_variance(image, gain, read_noise)
        columns, rows, weights = self.aperture(*image.shape)
        at = rows, columns[:, None]
        good, light = ~hits[at], clean[at]
        noise = np.maximum(image[at], 0) / gain + (read_noise / gain) ** 2
        touched = ~good.all(axis=1)
        new, new_variance = flux.copy(), variance.copy()
        for i in np.flatnonzero(touched):
            near = np.arange(max(i - 15, 0), min(i + 16, len(columns)))
            near = near[~touched[near]]
            profile = weights[i] ** 2
            total = flux[near].sum()
            if len(near) > 5 and total > 10 * np.sqrt(variance[near].sum()):
                expected = (weights[near] * flux[near, None]).sum(axis=0)
                profile = profile * np.clip(
                    light[near].sum(axis=0) / np.maximum(expected, 1e-9),
                    0.2, 5)
            left = profile[good[i]].sum() / profile.sum()
            if left < MIN_PROFILE:
                new[i], new_variance[i] = np.nan, np.inf
                continue
            w = weights[i] * good[i]
            new[i] = (light[i] * w).sum() / left
            new_variance[i] = (noise[i] * w ** 2).sum() / left ** 2 \
                + (FILL_ERROR * (1 - left) * new[i]) ** 2
        lost = np.isnan(new)
        # a hit only adds light
        change = lost | (touched & (flux - new > 3 * np.sqrt(new_variance)))
        if lost.any() and not lost.all():
            new[lost] = np.interp(columns[lost], columns[~lost], new[~lost])
        return np.where(change, new, flux), \
            np.where(change, new_variance, variance)

    def set_science(self, clean, image, saturated, gain, read_noise,
                    hits=None):
        """Flat-fielded spectrum and its error, from the frame without and with
        its scattered light. Saturated columns get an infinite error, and
        cosmic-ray `hits` are repaired."""
        if hits is None:
            hits = np.zeros(image.shape, bool)
        flux, variance = self.repair(clean, image, hits, gain, read_noise)
        self.science = flux / self.divisor
        self.science_err = np.sqrt(variance / np.square(self.divisor)
                                   + np.square(self.pattern * self.science))
        self.science_err[saturated] = np.inf
