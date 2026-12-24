import os
import warnings
from time import time
import numpy as np
from numpy.polynomial import legendre
import matplotlib.pyplot as plt

from scipy.constants import speed_of_light
from scipy.ndimage import (minimum_filter, maximum_filter,
                           median_filter, uniform_filter1d)
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit

from tqdm import tqdm

import astropy.units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from astropy.io import fits
from astropy.stats import sigma_clip

from estimate_noise import estimate_noise
from tools import (polyfit_reject, curve_fit_reject, pair_generation,
                   mask_section, shared_pool, shared, get_ncpu,
                   fill_nan, Gaussian, Gaussian_res)
from calibrate import (find_dispersion, find_dispersion_global,
                       measure_arc_drift)
from grating import order_numbers
from identify_orders import (SpectralSlice, find_orders)
from orders import (SpectralOrder, extract_order)
from scattered import remove_background

from resample_backend import resample
from paths import DEFAULT_IDCOMP_DIR, DEFAULT_DATA_DIR

two_log_two = 2 * np.sqrt(2 * np.log(2))


def get_detector_noise(frame, default_gain=1.0, default_read_noise=0.0,
                       verbose=False):
    """Gain (e-/ADU) and read noise (e-) of the frame, from its header."""
    gain, read_noise = default_gain, default_read_noise
    try:
        if isinstance(frame, list):
            frame = frame[0] if frame else None
        if isinstance(frame, str):
            with fits.open(frame) as hdul:
                header = hdul[0].header
            if "GAIN" in header:
                gain = float(header["GAIN"])
            if "READNOIS" in header:
                read_noise = float(header["READNOIS"])
    except Exception as exc:
        warnings.warn("could not read GAIN/READNOIS from the header (%s); "
                      "falling back to gain %g, read noise %g"
                      % (exc, default_gain, default_read_noise))
        return default_gain, default_read_noise

    if not np.isfinite(gain) or gain <= 0:
        gain = default_gain
    if not np.isfinite(read_noise) or read_noise < 0:
        read_noise = default_read_noise
    if verbose:
        print("- detector: gain %.2f e-/ADU, read noise %.1f e- (%.1f ADU)"
              % (gain, read_noise, read_noise / gain))
    return gain, read_noise


def measure_detector_noise(flats, biases, gain_hdr=None, read_noise_hdr=None,
                           verbose=False):
    """Gain (e-/ADU) and read noise (e-) from a photon-transfer curve on two
    flats and a bias pair. The header values are wrong; see the README. Falls
    back to them if there are not two frames of each kind."""
    def _pair(frames):
        if not isinstance(frames, list) or len(frames) < 2:
            return None
        out = [np.asarray(open_or_coadd_frame(f), dtype=float)
               for f in frames[:2]]
        return out if out[0].shape == out[1].shape else None

    def _sigma(diff):
        return 1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2)

    gain, read_noise = gain_hdr, read_noise_hdr
    try:
        zz = _pair(biases)
        ff = _pair(flats)
        if zz is None or ff is None:
            raise ValueError("need two biases and two flats")
        read_adu = _sigma(zz[0] - zz[1])

        bias = 0.5 * (zz[0] + zz[1])
        a, b = ff[0] - bias, ff[1] - bias
        # the lamp drifts between exposures
        bright = (a > 500) & (b > 500)
        if bright.sum() < 10000:
            raise ValueError("flats are too faint to transfer")
        scale = np.median(a[bright]) / np.median(b[bright])
        b = b * scale
        level = 0.5 * (a + b)
        diff = a - b

        # one gain per decade of level, then the median
        gains = []
        for lo in (200, 400, 800, 1600, 3200, 6400, 12800):
            sel = (level > lo) & (level < 2 * lo)
            if sel.sum() < 5000:
                continue
            var = _sigma(diff[sel]) ** 2 - read_adu ** 2
            if var > 0:
                gains.append(np.median(level[sel]) / var)
        if len(gains) < 3:
            raise ValueError("not enough level range for a transfer curve")
        gain = float(np.median(gains))
        read_noise = float(read_adu * gain)
        if verbose:
            print("- detector: gain %.2f e-/ADU (header %s), read noise %.1f e- "
                  "= %.1f ADU (header %s), from %d flat levels"
                  % (gain, gain_hdr, read_noise, read_adu, read_noise_hdr,
                     len(gains)))
    except Exception as exc:
        if verbose:
            print("- could not measure gain and read noise (%s); using the "
                  "header values" % exc)
        return gain_hdr, read_noise_hdr

    return gain, read_noise


def resample_variance(wave_out, wave_in, var_in):
    """Rebin a variance the way `resample` rebins a flux: each output pixel is
    a weighted mean with weights a_i summing to one, so its variance is
    sum(a_i^2 var_i). Output pixels the input grid does not fully cover get
    `inf`."""
    wave_in = np.asarray(wave_in, dtype=float)
    wave_out = np.asarray(wave_out, dtype=float)
    var_in = np.asarray(var_in, dtype=float)
    nin, nout = len(wave_in), len(wave_out)
    if nout == 0:
        return np.zeros(0)
    if nin < 2 or nout < 2:
        return np.full(nout, np.inf)

    if nin < int(nout / 1.2):
        # `resample` interpolates rather than rebins here
        j = np.clip(np.searchsorted(wave_in, wave_out) - 1, 0, nin - 2)
        t = np.clip((wave_out - wave_in[j]) / np.diff(wave_in)[j], 0.0, 1.0)
        out = (1 - t) ** 2 * var_in[j] + t ** 2 * var_in[j + 1]
        out[(wave_out < wave_in[0]) | (wave_out > wave_in[-1])] = np.inf
        return out

    ein, eout = _bin_edges(wave_in), _bin_edges(wave_out)

    # on the union of both grids' edges each piece falls in exactly one input
    # and one output bin, and its width is its weight
    edges = np.union1d(ein, eout)
    lo, hi = edges[:-1], edges[1:]
    width = hi - lo
    mid = 0.5 * (lo + hi)
    i = np.searchsorted(ein, mid) - 1
    j = np.searchsorted(eout, mid) - 1
    keep = (i >= 0) & (i < nin) & (j >= 0) & (j < nout) & (width > 0)
    i, j, width = i[keep], j[keep], width[keep]

    wsum = np.bincount(j, weights=width, minlength=nout)
    wvar = np.bincount(j, weights=np.square(width) * var_in[i], minlength=nout)
    out = np.full(nout, np.inf)
    good = (wsum > 0) & (eout[:-1] >= ein[0]) & (eout[1:] <= ein[-1])
    np.divide(wvar, np.square(wsum), out=out, where=good)
    out[~good] = np.inf
    return out


def _bin_edges(wave):
    """Pixel edges of a wavelength grid, as `resample` defines them."""
    edges = np.empty(len(wave) + 1)
    edges[1:-1] = 0.5 * (wave[1:] + wave[:-1])
    edges[0] = wave[0] - 0.5 * (wave[1] - wave[0])
    edges[-1] = wave[-1] + 0.5 * (wave[-1] - wave[-2])
    return edges


def _split_flats(flats, biases, min_each=2):
    """Two bias-subtracted master flats from alternating halves of the
    exposures, for `SpectralOrder._pattern_and_noise`. Each half keeps its own
    biases so that nothing but the detector is common to the two. None if
    there are too few exposures of either kind."""
    for seq in (flats, biases):
        if not isinstance(seq, list) or len(seq) < 2 * min_each:
            return None
    try:
        out = [np.asarray(open_or_coadd_frame(flats[k::2]), dtype=float)
               - np.asarray(open_or_coadd_frame(biases[k::2]), dtype=float)
               for k in (0, 1)]
    except Exception:
        return None
    return tuple(out) if out[0].shape == out[1].shape else None


def get_barycorr(frame):
    """comute:"""

    with fits.open(frame) as hdul:
        header = hdul[0].header
    header = dict(header)
    hreq = ["LATITUDE", "LONGITUD", "HEIGHT",
            "RA", "DEC", "DATE-OBS", "UT"]
    radvel_corr = None
    bjd = None
    if all(i in header for i in hreq):
        # Telescope location
        lat = header['LATITUDE']
        lon = header['LONGITUD']
        height = header['HEIGHT']
        location = EarthLocation(lat=lat, lon=lon, height=height)

        # Target coordinates
        RA = header['RA']
        DEC = header['DEC']
        coord = SkyCoord(ra=RA, dec=DEC, unit=(u.hourangle, u.deg))

        date_obs = str(header["DATE-OBS"]).strip()
        if "T" in date_obs:
            tstr = date_obs
        else:
            tstr = date_obs + "T" + str(header["UT"]).strip()
        otime = Time(tstr, format='isot', scale='utc', location=location)

        # ... moved to the middle of the integration
        exptime = header.get("EXPTIME", header.get("DARKTIME", None))
        try:
            exptime = float(exptime)
        except (TypeError, ValueError):
            exptime = None
        if exptime is not None and np.isfinite(exptime) and exptime > 0:
            otime = otime + 0.5 * exptime * u.s
        else:
            print("> no usable EXPTIME: barycorr taken at the start of the exposure")

        # Radial velocity correction (barycentric)
        radvel_corr = coord.radial_velocity_correction(obstime=otime)
        radvel_corr = radvel_corr.to(u.km / u.s).value

        # Barycentric Julian Date
        ltt_bary = otime.light_travel_time(coord)  # Light-travel time correction
        bjd = (otime.tdb + ltt_bary).jd           # BJD in days
    else:
        print("> failed to compute barycorr")

    return radvel_corr, bjd

def mid_exposure_mjd(header):
    """MJD (UTC) of the middle of an exposure, NaN if the header lacks it."""
    try:
        date = str(header["DATE-OBS"]).strip()
        if "T" not in date:
            date += "T" + str(header["UT"]).strip()
        exptime = float(header.get("EXPTIME", 0.0))
        return Time(date, format="isot", scale="utc").mjd + 0.5 * exptime / 86400
    except (KeyError, TypeError, ValueError):
        return np.nan


def coadd_frames(frames):
    frame = np.sum(frames, axis=0).astype(float) / len(frames)
    return frame


def combine_arcs(comps, verbose=False):
    """Combine the comparison exposures of a night into one arc."""
    arrays = [np.asarray(open_or_coadd_frame(c), dtype=float) for c in comps] \
        if isinstance(comps, list) else [np.asarray(comps, dtype=float)]

    if len(arrays) > 3:
        arrays = arrays[1:]
    if len(arrays) == 1:
        return arrays[0]
    if verbose:
        print("- combining %d arc exposures (median)" % len(arrays))
    return np.median(arrays, axis=0)

def open_or_coadd_frame_old(frame):
    if isinstance(frame, np.ndarray):
        return frame
    elif isinstance(frame, list) and \
         (type(frame[0]) != str):
        frame = coadd_frames(frame)
    else:
        with fits.open(frame) as hdul:
            frame = hdul[0].data
    return frame

def open_or_coadd_frame(frame):
    if isinstance(frame, np.ndarray):
        # Already a numpy array
        return frame
    elif isinstance(frame, list):
        if all(isinstance(f, np.ndarray) for f in frame):
            # List of numpy arrays -> coadd directly
            frame = coadd_frames(frame)
        elif all(isinstance(f, str) for f in frame):
            # List of filenames -> open and coadd
            arrays = []
            for f in frame:
                with fits.open(f) as hdul:
                    arrays.append(np.asarray(hdul[0].data))
            frame = coadd_frames(arrays)
        else:
            raise ValueError("List must contain either all ndarrays or all strings.")
    elif isinstance(frame, str):
        # Single filename
        with fits.open(frame) as hdul:
            frame = hdul[0].data
    else:
        raise TypeError("Input must be a numpy array, a filename, or a list of them.")
    return frame

def wlshift(wl, vel_corr):
    return wl / (1 - (vel_corr / (speed_of_light / 1000)))


def plot_order_list(olist: list[SpectralOrder]):
    for o in olist:
        plt.plot(o.wl, o.science)
    plt.tight_layout()
    plt.show()


def polynomial(x, *p):
    return np.polyval(p, x)

def mask_intervals(wl, intervals):
    mask = np.ones_like(wl, dtype=bool)
    for lo, hi in intervals:
        mask &= ~((wl > lo) & (wl < hi))
    return mask

def _fit_continuum(wl, flx, poly_order):
    """Polynomial continuum, clipped asymmetrically so lines pull it down less.
"""
    lo_wl, hi_wl = float(np.min(wl)), float(np.max(wl))
    span = hi_wl - lo_wl
    scale = (lambda x: 2 * (np.asarray(x, float) - lo_wl) / span - 1) \
        if span > 0 else (lambda x: np.zeros_like(np.asarray(x, float)))

    xs = scale(wl)
    keep = np.ones(len(wl), dtype=bool)
    poly_order = max(0, min(poly_order, len(wl) - 2))
    nmin = poly_order + 2
    params = np.polyfit(xs, flx, poly_order)
    for lo, hi in ((3.5, 5), (2.5, 4), (2.0, 3.5), (1.8, 3)):
        if keep.sum() < nmin:
            break
        params = np.polyfit(xs[keep], flx[keep], poly_order)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = flx / np.polyval(params, xs)
        keep = ~sigma_clip(ratio, sigma_lower=lo, sigma_upper=hi,
                           masked=True).mask
    return lambda x: np.polyval(params, scale(x))


def edge_keep(wl, flx, width=1.5, blue_width=1.5):
    """Drop `width` Angstrom off the red end and `blue_width` off the blue end
    of an order, and any non-finite pixel. Flat cuts, not detections."""
    keep = np.isfinite(flx) & (wl < wl.max() - width)
    if blue_width > 0:
        keep &= wl > wl.min() + blue_width
    return keep


def normalize_single_order(args):
    """Worker function for multiprocessing."""
    (i, wl, flx, poly_order, ignore_windows, smooth_width, floor_width,
     edge_width, blue_edge_width, neighbours, runaway_range,
     extrapolated_out, extrapolate_max, steep_range, max_poly_order,
     blaze, blaze_min, DEBUG_PLOTS) = args

    keep = edge_keep(wl, flx, width=edge_width, blue_width=blue_edge_width)

    # sigma_clip passes inf through, and one is enough to drag the continuum
    finite = np.isfinite(flx)
    mask = mask_intervals(wl, ignore_windows)
    mask2 = ~sigma_clip(np.where(finite, flx, np.nan),
                        sigma_lower=8, sigma_upper=8, masked=True).mask
    mask = mask & mask2 & keep

    if blaze is not None:
        blaze = np.asarray(blaze, float)
        good_blaze = np.isfinite(blaze) & (blaze >= blaze_min)
        if good_blaze.sum() < poly_order + 5:
            blaze = None
        else:
            mask = mask & good_blaze

    # an ignore window wider than the order leaves nothing to fit; blue orders
    # are only ~65 A, narrower than an A star's Balmer wings
    if mask.sum() < poly_order + 2:
        return (i, np.full_like(flx, np.nan), np.ones_like(flx),
                np.zeros(len(flx), dtype=bool), None)

    fit_flx = flx if blaze is None else np.divide(
        flx, blaze, out=np.full_like(flx, np.nan),
        where=np.isfinite(blaze) & (blaze > 0))

    own_wl = wl[mask]
    own_flx = median_filter(fit_flx[mask], size=smooth_width, mode="nearest")

    poly_order = min(poly_order, max_poly_order)
    deg_mask = mask if blaze is None else (mask | (mask_intervals(
        wl, ignore_windows) & edge_keep(wl, flx, width=edge_width,
                                        blue_width=blue_edge_width)
        & np.isfinite(flx)))
    raw_flx = median_filter(flx[deg_mask], size=smooth_width, mode="nearest")
    dynamic = np.percentile(raw_flx, 99) / max(np.percentile(raw_flx, 1), 1e-9)
    if dynamic > steep_range:
        poly_order = max(1, poly_order - 2)

    trial = _fit_continuum(own_wl, own_flx, poly_order)
    span = trial(wl)
    finite = np.isfinite(span) & (span > 0)
    runaway = (finite.sum() > 0 and
               span[finite].max() / span[finite].min() > runaway_range)

    wl_fit, flx_fit = [own_wl], [own_flx]
    for wl_n, flx_n, blaze_n in (neighbours or []) if runaway else []:
        if blaze is not None and blaze_n is not None:
            blaze_n = np.asarray(blaze_n, float)
            flx_n = np.divide(flx_n, blaze_n,
                              out=np.full_like(np.asarray(flx_n, float), np.nan),
                              where=np.isfinite(blaze_n) & (blaze_n >= blaze_min))
        sel = ((wl_n >= wl.min()) & (wl_n <= wl.max())
               & np.isfinite(flx_n) & mask_intervals(wl_n, ignore_windows)
               & edge_keep(wl_n, flx_n, width=edge_width,
                           blue_width=blue_edge_width))
        if sel.sum() < 20:
            continue
        # match the neighbour's throughput to this order before using it
        both = mask & (wl >= wl_n[sel].min()) & (wl <= wl_n[sel].max())
        if both.sum() < 20:
            continue
        own = np.median(fit_flx[both])
        scale = np.median(np.interp(wl[both], wl_n[sel], flx_n[sel])) / own \
            if own != 0 else 0.0
        if not np.isfinite(scale) or scale <= 0:
            continue
        wl_fit.append(wl_n[sel])
        flx_fit.append(median_filter(flx_n[sel] / scale, size=smooth_width,
                                     mode="nearest"))

    wl_for_interpol = np.concatenate(wl_fit)
    flx_for_interpol = np.concatenate(flx_fit)
    isort = np.argsort(wl_for_interpol)
    continuum = _fit_continuum(wl_for_interpol[isort], flx_for_interpol[isort],
                               poly_order)

    flx_cont = continuum(wl)

    own_fitted = own_wl
    for limit, side in ((own_fitted.min(), wl < own_fitted.min()),
                        (own_fitted.max(), wl > own_fitted.max())):
        if side.sum() == 0:
            continue
        edge_value = float(continuum(limit))
        step = 1e-3 * max(own_fitted.max() - own_fitted.min(), 1.0)
        slope = float(continuum(limit + step) - continuum(limit - step)) / (2 * step)
        # bounded, or a steep slope run far enough drives the continuum to zero
        span = np.clip(wl[side] - limit, -extrapolate_max, extrapolate_max)
        flx_cont[side] = np.maximum(edge_value + slope * span,
                                    0.5 * abs(edge_value))

    if extrapolated_out:
        extrapolated = (wl < own_fitted.min()) | (wl > own_fitted.max())
        if extrapolated.any():
            covered = np.zeros(len(wl), dtype=bool)
            for wl_n, flx_n, _ in (neighbours or []):
                good_n = np.isfinite(flx_n)
                if good_n.sum() < 20:
                    continue
                covered |= ((wl >= np.min(wl_n[good_n]))
                            & (wl <= np.max(wl_n[good_n])))
            keep = keep & ~(extrapolated & covered)

    if blaze is not None:
        flx_cont = flx_cont * np.where(np.isfinite(blaze), blaze, np.nan)
        keep = keep & np.isfinite(flx_cont) & (blaze >= blaze_min)

    floor_size = max(1, int(len(flx) * floor_width))
    flx_smooth = median_filter(flx, size=floor_size, mode="nearest")
    if blaze is None:
        flx_cont = np.maximum(flx_cont, flx_smooth)
    bad_cont = ~np.isfinite(flx_cont) | (flx_cont == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized_flx = np.divide(flx, flx_cont,
                                   out=np.full_like(flx, np.nan),
                                   where=~bad_cont)
    keep = keep & ~bad_cont

    return (i, normalized_flx, flx_cont, keep,
            (wl, flx, flx_smooth, flx_cont, keep) if DEBUG_PLOTS else None)

def poly_normalization(wls, flxs,
                       poly_order=3,
                       ignore_windows=[(3831.4, 3839.4),
                                       (3883, 3893), (3933-3, 3933+3),
                                       (3965.5, 3980),
                                       (4090, 4115), (4320, 4355),
                                       (4842, 4888), (6540, 6590),
                                       (6860, 6880),
                                       (6888.1, 6890.5), (6892, 6893.6),
                                       (7590, 7660)],
                       smooth_width=31,
                       floor_width=0.25,
                       edge_width=1.5,
                       blue_edge_width=1.5,
                       use_neighbours=True,
                       runaway_range=3.0,
                       extrapolated_out=True,
                       extrapolate_max=8.0,
                       steep_range=6.0,
                       max_poly_order=4,
                       blazes=None,
                       blaze_min=0.05,
                       DEBUG_PLOTS=False,
                       n_processes=None,
                       errs=None,
                       show_progress=True):
    """Normalize single spectral orders using low-order polynomials with
    multiprocessing."""
    if blazes is None:
        blazes = [None] * len(wls)

    # the list is wavelength-sorted, so list neighbours are detector neighbours
    def near(i):
        if not use_neighbours:
            return []
        return [(np.asarray(wls[j], float), np.asarray(flxs[j], float),
                 None if blazes[j] is None else np.asarray(blazes[j], float))
                for j in (i - 1, i + 1) if 0 <= j < len(wls)]

    args_list = [(i, wl, flxs[i], poly_order, ignore_windows, smooth_width,
                  floor_width, edge_width, blue_edge_width, near(i),
                  runaway_range,
                  extrapolated_out, extrapolate_max, steep_range,
                  max_poly_order, blazes[i], blaze_min, DEBUG_PLOTS)
                 for i, wl in enumerate(wls)]
    if n_processes is None:
        n_processes = get_ncpu()
    with shared_pool({}, processes=n_processes) as pool:
        if show_progress and len(args_list) > 10:
            results = list(tqdm(pool.imap(normalize_single_order, args_list),
                               total=len(args_list)))
        else:
            results = pool.map(normalize_single_order, args_list)

    keeps = [None] * len(wls)
    for i, normalized_flx, flx_cont, keep, debug_data in results:
        flxs[i] = normalized_flx
        keeps[i] = keep
        if errs is not None and errs[i] is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                errs[i] = np.divide(errs[i], flx_cont,
                                    out=np.full_like(np.asarray(errs[i], float),
                                                     np.inf),
                                    where=flx_cont != 0)
        if DEBUG_PLOTS and debug_data:
            wl, flx, flx_smooth, flx_cont, keep = debug_data
            obs, fit = ("black", "red") if i % 2 == 0 else ("gray", "tab:orange")
            plt.plot(wl, flx, "-", color=obs, lw=1)
            plt.plot(wl, flx_cont, "-", color=fit, lw=2)
            if not keep.all():
                plt.plot(wl[~keep], flx[~keep], "-", color="tab:blue", lw=2)
            # alternate the label height so neighbours do not overprint
            plt.annotate(str(i), (np.median(wl), np.nanmedian(flx_cont)),
                         textcoords="offset points",
                         xytext=(0, 12 if i % 2 == 0 else -16),
                         ha="center", fontsize=7, color=fit)

    if DEBUG_PLOTS:
        plt.title("Normalisation (blue = order edge, dropped)")
        plt.xlabel("Wavelength  /  Angstrom")
        plt.ylabel("Flux")
        plt.tight_layout()
        plt.show()

    return flxs, keeps

def legendre_normalization(wls, flxs,
                           poly_order=3,
                           ignore_windows=[(3831.4, 3839.4),
                                           (3883, 3893), (3963.5, 3981),
                                           (4090, 4115), (4320, 4355),
                                           (4842, 4888), (6540, 6590),
                                           (6860, 6880),
                                           (6888.1, 6890.5), (6892, 6893.6),
                                           (7590, 7617), (7622.8, 7625)],
                           smooth_width=31,
                           DEBUG_PLOTS=False):
    """Normalize single spectral orders using low-order Legendre polynomials.
"""

    def mask_intervals(wl, intervals):
        mask = np.ones_like(wl, dtype=bool)
        for lo, hi in intervals:
            mask &= ~((wl > lo) & (wl < hi))
        return mask

    def legendre_fit(x, *coeffs):
        """Evaluate Legendre polynomial on normalized domain [-1, 1]."""
        # Normalize wavelengths to [-1, 1]
        xn = 2 * (x - x.min()) / (x.max() - x.min()) - 1
        return legendre.legval(xn, coeffs)

    for i, wl in enumerate(wls):
        flx = flxs[i]

        # Pre-smooth flux to suppress noise/cosmic rays
        flx_smooth = median_filter(flx, size=smooth_width)

        # Mask out bad windows
        mask = mask_intervals(wl, ignore_windows)
        wl_for_fit = wl[mask]
        flx_for_fit = flx_smooth[mask]

        # Initial broad sigma clip
        mask2 = ~sigma_clip(flx_for_fit,
                            sigma_lower=8,
                            sigma_upper=8,
                            masked=True).mask

        # Iterative asymmetric clipping
        sigmas_lo = [3, 2.5, 2.0, 1.8]
        sigmas_hi = [5, 4, 4, 3]

        for k in range(len(sigmas_lo)):
            coeffs, _ = curve_fit(lambda x, *c: legendre_fit(x, *c),
                                  wl_for_fit[mask2],
                                  flx_for_fit[mask2],
                                  p0=np.zeros(poly_order + 1))
            flx_cont = legendre_fit(wl_for_fit, *coeffs)
            ratio = flx_for_fit / flx_cont
            mask2 = ~sigma_clip(ratio,
                                sigma_lower=sigmas_lo[k],
                                sigma_upper=sigmas_hi[k],
                                masked=True).mask

        # Final continuum
        flx_cont = legendre_fit(wl, *coeffs)

        # Enforce continuum ≥ smoothed flux
        flx_cont = np.maximum(flx_cont, flx_smooth)

        # Normalize
        flxs[i] = flx / flx_cont

        if DEBUG_PLOTS:
            plt.figure()
            plt.plot(wl, flx, "k-", alpha=0.6, label="original")
            plt.plot(wl, flx_smooth, "gray", alpha=0.6, label="smoothed")
            plt.plot(wl, flx_cont, "r-", lw=2, label="Legendre fit")
            plt.legend()
            plt.title(f"Order {i}")

    if DEBUG_PLOTS:
        plt.show()

    return flxs

def process_order(order_data):
    i, wave_order, flux_order, flux_err_order = order_data
    wave_new = shared("wave_new")

    # Sort and mask valid entries
    isort = np.argsort(wave_order)
    wave_order = wave_order[isort]
    flux_order = flux_order[isort]
    mask = np.isfinite(wave_order) & np.isfinite(flux_order)
    wave_order = wave_order[mask]
    flux_order = flux_order[mask]

    if flux_err_order is not None:
        flux_err_order = flux_err_order[isort][mask]

    if len(wave_order) == 0:
        # nothing usable in this order; contribute no pixels to the merge
        empty = np.zeros(0)
        return empty, empty, empty, np.zeros(0, dtype=int), (empty, empty)

    # Find indices in wave_new that fall within this order
    wmin_order = wave_order[0]
    wmax_order = wave_order[-1]
    widx_new = np.where((wave_new >= wmin_order) & (wave_new <= wmax_order))[0]
    wave_order_new = wave_new[widx_new]

    if len(widx_new) == 0:
        # this order lies entirely outside the output grid
        empty = np.zeros(0)
        return empty, empty, empty, np.zeros(0, dtype=int), (wave_order, flux_order)
    pre_resample = (wave_order, flux_order)

    # Resample flux and flux_err
    flux_order = resample(wave_order_new, wave_order, flux_order, fill=0, verbose=False)
    if flux_err_order is not None:
        flux_err_order = np.sqrt(resample_variance(wave_order_new, wave_order,
                                                   np.square(flux_err_order)))
    else:
        flux_err_order = estimate_noise(wave_order_new, flux_order)

    mask_err = (~np.isfinite(flux_err_order)) | (flux_err_order <= 0)
    flux_err_order[mask_err] = np.inf

    return wave_order_new, flux_order, flux_err_order, widx_new, pre_resample


def resample_orders_parallel(wave_new, wave, flux, flux_err=None, plot=False, ncpu=4):
    norder = len(wave)

    # Prepare arguments for each process
    args_list = [
        (i, wave[i], flux[i], None if flux_err is None else flux_err[i])
        for i in range(norder)
    ]

    # Run in parallel; the common wavelength grid is shared, not re-sent per order
    with shared_pool({"wave_new": wave_new}, processes=ncpu) as pool:
        results = pool.map(process_order, args_list)

    # Unpack results
    wave_res, flux_res, err_res, widx_res, pre_res = zip(*results)

    if plot:
        colors_i = ["tab:orange", "tab:pink"]
        for i, (w, f) in enumerate(pre_res):
            plt.plot(w, f, color=colors_i[i % 2])

    return wave_res, flux_res, err_res, widx_res

def resample_orders(wave_new, wave, flux, flux_err=None,
                    plot=False):
    """wave_res = [] flux_res = [] err_res = [] widx_res = [] norder =
    len(wave) colors_i = ["tab:orange", "tab:pink"] for i in range(norder):"""

    ncpu = get_ncpu()
    wave_res, flux_res, err_res, widx_res = resample_orders_parallel(wave_new, wave, flux,
                                                                     flux_err=flux_err,
                                                                     plot=plot, ncpu=ncpu)

    nwave = len(wave_new)
    widx_flat = np.concatenate(widx_res)
    flux_flat = np.concatenate(flux_res)
    err_flat = np.concatenate(err_res)

    weight = 1 / np.square(err_flat)
    wsum = np.bincount(widx_flat, weights=weight, minlength=nwave)
    weighted_flux_sum = np.bincount(widx_flat, weights=flux_flat * weight,
                                    minlength=nwave)

    covered = wsum > 0
    flux_merge = np.full(nwave, np.nan)
    err_merge = np.full(nwave, np.inf)
    np.divide(weighted_flux_sum, wsum, out=flux_merge, where=covered)
    variance = np.zeros(nwave)
    np.divide(1.0, wsum, out=variance, where=covered)
    np.sqrt(variance, out=err_merge, where=covered)

    if plot:
        plt.plot(wave_new, flux_merge)
#        plt.plot(wave_new, err_merge, c="grey")
        err_est = estimate_noise(wave_new, flux_merge)
        plt.plot(wave_new, err_est, c="tab:gray")
        plt.title("Flux normalisation by order")
        plt.xlabel("Wavelength / Angstrom")
        plt.ylabel("Flux")
        plt.tight_layout()
        plt.show()

    return flux_merge, err_merge


def generate_wave_grid(wmin, wmax, resolution,
                       sampling=2.7):
    if not (0 < wmin < wmax):
        raise ValueError("need 0 < wmin < wmax, got wmin=%r wmax=%r" % (wmin, wmax))
    temp = (2 * sampling * resolution + 1) / (2 * sampling * resolution - 1)
    nwave = np.ceil(np.log(wmax / wmin) / np.log(temp))
    if not np.isfinite(nwave):
        raise ValueError("could not determine grid length for "
                         "wmin=%r wmax=%r resolution=%r" % (wmin, wmax, resolution))
    t2 = np.arange(nwave)
    return temp ** t2 * wmin


def align_normalization(wave, flux, DEBUG_PLOTS=False):
    """mulitiply fluxes for each order so that overlapping regions align"""

    norder = len(flux)
    wmin = [np.min(i) for i in wave]
    wmax = [np.max(i) for i in wave]
    mleft = []
    mright = []
    wleft = []
    wright = []
    for i in range(norder):
        f = flux[i]
        w = wave[i]
        isort = np.argsort(w)
        w = w[isort]
        f = f[isort]
        if i==0:
            mask_right = w > wmin[i+1]
            if np.sum(mask_right) == 0:
                mask_right = np.zeros(len(w)).astype(bool)
                mask_right[-30:] = True
            mr = np.nanmedian(f[mask_right])
            wr = np.nanmedian(w[mask_right])
            ml = np.nan
            wl = np.nan
        elif i == norder-1:
            mask_left = w < wmax[i-1]
            if np.sum(mask_left) == 0:
                mask_left = np.zeros(len(w)).astype(bool)
                mask_left[:30] = True
            ml = np.nanmedian(f[mask_left])
            wl = np.nanmedian(w[mask_left])
            mr = np.nan
            wr = np.nan
        else:
            mask_right = w > wmin[i+1]
            mask_left = w < wmax[i-1]
            if np.sum(mask_left) == 0:
                mask_left = np.zeros(len(w)).astype(bool)
                mask_left[:30] = True
            if np.sum(mask_right) == 0:
                mask_right = np.zeros(len(w)).astype(bool)
                mask_right[-30:] = True
            ml = np.nanmedian(f[mask_left])
            wl = np.nanmedian(w[mask_left])
            mr = np.nanmedian(f[mask_right])
            wr = np.nanmedian(w[mask_right])
        mleft.append(ml)
        mright.append(mr)
        wleft.append(wl)
        wright.append(wr)

    mleft = np.array(mleft)
    mright = np.array(mright)
    factors = mright[:-1] / mleft[1:]
    factors = np.insert(factors, 0, 1)
    factors = np.cumprod(factors)

    if DEBUG_PLOTS:
        for i in range(norder):
            plt.plot(wave[i], flux[i])
            plt.plot(wave[i], flux[i]*factors[i], color="black")
        plt.scatter(wleft, mleft, c="blue", zorder=1000)
        plt.scatter(wright, mright, c="red", zorder=1000)
        plt.show()

    flux_renorm = [flux[i]*factors[i] for i in range(norder)]

    return flux_renorm


def _order_resolution(o, wl):
    """Resolving power on an order's pixels: a line through the arc lines'
    values, held constant beyond the first and last of them."""
    out = np.full(len(wl), np.nan)
    if o.cal_wl is None or o.cal_wl_fwhm is None:
        return out
    x = np.asarray(o.cal_wl, dtype=float)
    fwhm = np.asarray(o.cal_wl_fwhm, dtype=float)
    good = np.isfinite(x) & np.isfinite(fwhm) & (fwhm > 0)
    if not good.any():
        return out
    x, y = x[good], x[good] / fwhm[good]
    if len(x) < 5:
        out[:] = np.median(y)
        return out
    coef = polyfit_reject(x, y, deg=1, thres=3, nit=3)
    return np.polyval(coef, np.clip(wl, x.min(), x.max()))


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
    depth = lower(flux, 2) - flux
    with np.errstate(invalid="ignore"):
        dip = (depth > nsigma * sigma) \
            & (lower(flux, 1) - flux > 0.6 * depth)
    return np.flatnonzero(dip.sum(axis=0) >= min_orders)


def find_bad_columns(orders, margin, verbose=False):
    """`bad_columns` of the extracted science orders, as detector columns."""
    full = [o for o in orders if o.science_err is not None]
    if len(full) < 3:
        return np.array([], dtype=int)
    inner = slice(margin, len(full[0].science) - margin)
    bad = margin + bad_columns(
        np.array([np.asarray(o.science, dtype=float)[inner] for o in full]),
        np.array([np.asarray(o.science_err, dtype=float)[inner]
                  for o in full]))
    if verbose and len(bad):
        print("- bad detector columns left out: %s"
              % ", ".join(str(b) for b in bad))
    return bad


def order_outputs(orders, max_wl=8900, margin=40, blaze_correct=True,
                  blaze_min=0.05, vel_corr=None, verbose=True):
    """Per-order spectra on their own pixels: no continuum fit, no rebinning.

    Flux and error are flat-fielded already; the modelled residual blaze is
    divided out where there is one. `vel_corr` (km/s) shifts the wavelengths.
    `margin` pixels go at each end, where the flat fails at the detector edge;
    `bad_columns` are left out.
    """
    usable = [o for o in orders
              if o.wl is not None and o.science is not None
              and getattr(o, "dispersion_ok", True) and np.min(o.wl) < max_wl]
    if not usable:
        return []
    numbers = order_numbers([float(np.median(o.wl)) for o in usable])
    numbers = [n if o.order_number is None else o.order_number
               for o, n in zip(usable, numbers)]

    def cut(a):
        return None if a is None \
            else np.asarray(a, dtype=float)[margin:len(a) - margin]

    wave = [cut(o.wl) for o in usable]
    flux = [cut(o.science) for o in usable]
    blazes = [None] * len(usable)
    if blaze_correct:
        try:
            from blaze_model import blazes_for_orders
            blazes, _ = blazes_for_orders(wave, [cut(o.flat) for o in usable],
                                          flux, ids=[o.id for o in usable])
        except Exception as exc:            # never fail a reduction over this
            if verbose:
                print("- blaze model unavailable (%s); orders are "
                      "flat-fielded only" % exc)

    bad = find_bad_columns(usable, margin) - margin

    out = []
    for o, m, wl, flx, blaze in zip(usable, numbers, wave, flux, blazes):
        err = cut(o.science_err)
        err = np.full(len(wl), np.nan) if err is None else err
        if blaze is not None:
            known = np.isfinite(blaze)
            if not known.any():
                blaze = None
        if blaze is not None:
            # held constant past the ends of the tabulated blaze
            pix = np.arange(len(blaze))
            blaze = np.interp(pix, pix[known], blaze[known])
            blaze = np.where(blaze >= blaze_min, blaze, np.nan)
            flx, err = flx / blaze, err / blaze
        res = _order_resolution(o, wl)
        fit_rms = np.nan
        if o.cal_wl is not None and len(o.cal_wl) and not o.wl_predicted:
            pix = np.arange(len(o.wl)) + 1.0
            night = o.wl if o.wl_night is None else o.wl_night
            at_line = np.interp(o.cal_pix, pix, night)
            fit_rms = float(np.sqrt(np.mean(np.square(
                (o.cal_wl - at_line) / at_line)))) * speed_of_light / 1000
        if vel_corr is not None and np.isfinite(vel_corr):
            wl = wlshift(wl, vel_corr)
        keep = np.isfinite(wl) & np.isfinite(flx)
        keep[bad[bad < len(keep)]] = False
        rows = np.flatnonzero(keep)
        rows = rows[np.argsort(wl[rows])]
        if len(rows) == 0:
            continue
        out.append({"id": o.id,
                    "m": int(m) if np.isfinite(m) else None,
                    "wl": wl[rows], "flux": flx[rows],
                    "error": np.where(np.isfinite(err) & (err > 0),
                                      err, np.nan)[rows],
                    "res": res[rows],
                    "blaze_correct": blaze is not None,
                    "n_lines": 0 if o.cal_wl is None or o.wl_predicted
                    else len(o.cal_wl),
                    "fit_rms": fit_rms,
                    "predicted": bool(o.wl_predicted)})
    return sorted(out, key=lambda d: d["wl"][0])


def merge_orders(olist: list[SpectralOrder], normalize=True, margin=2, max_wl=8900,
                 resolution=30000, blaze_correct=True,
                 DEBUG_PLOTS=False, verbose=True):
    broken = [o.id for o in olist if not getattr(o, "dispersion_ok", True)]
    if broken:
        if verbose:
            print("- excluding orders with a non-monotonic wavelength "
                  "solution from the merge: %s" % broken)
        olist = [o for o in olist if getattr(o, "dispersion_ok", True)]

    keep = [o for o in olist if o.wl.min() < max_wl]
    wave = [o.wl[margin:-margin] for o in keep]
    flux = [o.science[margin:-margin] for o in keep]
    errs = [None if o.science_err is None else o.science_err[margin:-margin]
            for o in keep]
    flat = [None if getattr(o, "flat", None) is None else o.flat[margin:-margin]
            for o in keep]
    oids = [o.id for o in keep]

    bad = find_bad_columns(keep, margin, verbose=verbose) - margin
    if len(bad):
        wave, flux, errs, flat = (
            [None if a is None else np.delete(a, bad) for a in group]
            for group in (wave, flux, errs, flat))

    # sort orders by median wave
    wmed = [np.nanmedian(i) for i in wave]
    isort = np.argsort(wmed)
    wave = [np.asarray(wave[i], dtype=float) for i in isort]
    flux = [np.asarray(flux[i], dtype=float) for i in isort]
    errs = [None if errs[i] is None else np.asarray(errs[i], dtype=float)
            for i in isort]
    flat = [None if flat[i] is None else np.asarray(flat[i], dtype=float)
            for i in isort]
    oids = [oids[i] for i in isort]
    if all(e is None for e in errs):
        errs = None

    blazes = None
    if blaze_correct:
        try:
            from blaze_model import blazes_for_orders
            blazes, applied = blazes_for_orders(wave, flat, flux, ids=oids)
            if verbose and applied:
                print(f"- blaze model supplied for {len(applied)} of "
                      f"{len(wave)} orders")
            if not applied:
                blazes = None
        except Exception as exc:            # never fail a reduction over this
            if verbose:
                print(f"- blaze model unavailable ({exc}); continuing without")
            blazes = None

    if DEBUG_PLOTS:
        for w, f in zip(wave, flux):
            plt.plot(w, f)
        plt.title("Extracted, calibrated, flat-fielded orders")
        plt.xlabel("Wavelength  /  Angstrom")
        plt.ylabel("Flux")
        plt.tight_layout()
        plt.show()

    if verbose: print("- normalising orders")
    keeps = None
    if normalize:
        flux, keeps = poly_normalization(wave, flux, errs=errs,
                                         blazes=blazes,
                                         DEBUG_PLOTS=DEBUG_PLOTS)
#        flux = legendre_normalization(wave, flux, DEBUG_PLOTS=DEBUG_PLOTS)
    else:
        flux_before = [f.copy() for f in flux]
        flux = align_normalization(wave, flux, DEBUG_PLOTS=DEBUG_PLOTS)
        if errs is not None:
            for i, (before, after) in enumerate(zip(flux_before, flux)):
                if errs[i] is None:
                    continue
                nz = before != 0
                scale = np.median(after[nz] / before[nz]) if nz.any() else 1.0
                errs[i] = errs[i] * abs(scale)

    # never calibrated, so they must not reach the merge
    if keeps is not None and any(k is not None and not k.all() for k in keeps):
        ndrop = sum(int((~k).sum()) for k in keeps if k is not None)
        wave = [w[k] for w, k in zip(wave, keeps)]
        flux = [f[k] for f, k in zip(flux, keeps)]
        if errs is not None:
            errs = [None if e is None else e[k] for e, k in zip(errs, keeps)]
        if verbose:
            print("- dropped %d pixels on the order edges" % ndrop)

    # only to get min and max wavelength
    wave_flat = np.concatenate(wave)
    flux_flat = np.concatenate(flux)
    mask = np.isfinite(flux_flat)
    wave_flat = wave_flat[mask]
    flux_flat = flux_flat[mask]
    isort = np.argsort(wave_flat)
    wave_flat = wave_flat[isort]
    flux_flat = flux_flat[isort]
    wmin = wave_flat[0]
    wmax = wave_flat[-1]

    if verbose: print("- merging orders")
    common_wl = generate_wave_grid(wmin, wmax, resolution=resolution)
    plot_resample = False
    common_flx, common_err = resample_orders(common_wl, wave, flux,
                                             flux_err=errs,
                                             plot=plot_resample)

    if DEBUG_PLOTS:
        plt.plot(common_wl, common_flx)
        plt.title("Merged, normalised")
        plt.xlabel("Wavelength  /  Angstrom")
        plt.ylabel("Flux")
        plt.tight_layout()
        plt.show()

    return common_wl, common_flx, common_err


def rolling_std(arr, window):
    cumsum = np.cumsum(np.insert(arr, 0, 0))
    cumsum_sq = np.cumsum(np.insert(arr**2, 0, 0))
    mean = (cumsum[window:] - cumsum[:-window]) / window
    mean_sq = (cumsum_sq[window:] - cumsum_sq[:-window]) / window
    std = np.sqrt(mean_sq - mean**2)
    return np.concatenate((np.zeros(window-1), std))


def rmcosmics(wl, flx):
    mean_filtered = uniform_filter1d(flx, size=10)
    std_filtered = rolling_std(flx, window=50)
    mask = flx < 3 * std_filtered + mean_filtered
    return wl[mask], flx[mask]


def estimate_resolution(orders, verbose=False, DEBUG_PLOTS=False):
    p = 0.6827
    pl = 0. + 0.5 * (1. - p)
    ph = 1. - 0.5 * (1. - p)
    all_orders = orders
    orders = [o for o in orders if len(o.cal_wl) >= 5]
    wl_med = []
    res_med = []
    res_qlo = []
    res_qhi = []
    res_all = []
    res_all_wl = []
    for o in orders:
        res_o = o.cal_wl/o.cal_wl_fwhm
        quantile_lo = np.quantile(res_o, pl)
        quantile_hi = np.quantile(res_o, ph)
        wl_med.append(np.median(o.cal_wl))
        res_med.append(np.median(res_o))
        res_qlo.append(quantile_lo)
        res_qhi.append(quantile_hi)
        res_all.extend(res_o)
        res_all_wl.extend(o.cal_wl)
    res_qlo = np.array(res_qlo)
    res_qhi = np.array(res_qhi)
    res_med = np.array(res_med)

    res_all = np.array(res_all)
    res_all_wl = np.array(res_all_wl)
    isort = np.argsort(res_all_wl)
    res_all = res_all[isort]
    res_all_wl = res_all_wl[isort]


    coeffs = []
    for o in orders:
        res_o = o.cal_wl/o.cal_wl_fwhm
        if len(res_o) < 15:
            deg = 1
        else:
            deg = 2
        coeff = polyfit_reject(o.cal_wl, res_o, deg=deg, thres=2, nit=3)
        coeffs.append(coeff)

    if DEBUG_PLOTS:
        for i, o in enumerate(orders):
            res_o = o.cal_wl/o.cal_wl_fwhm
#            plt.scatter(o.cal_wl, o.cal_wl_fwhm, zorder=10, lw=1)
            xeval = np.linspace(np.min(o.cal_wl), np.max(o.cal_wl), 100)
            poly1d_fn = np.poly1d(coeffs[i])
            plt.plot(xeval, poly1d_fn(xeval), zorder=11, lw=2, color="blue", ls="-")

            plt.scatter(o.cal_wl, res_o, zorder=10, lw=1)
            plt.plot()

        plt.plot(wl_med, res_med, color="black", lw=2, zorder=20, ls="-")
        plt.plot(wl_med, res_qlo, color="black", lw=2, zorder=20, ls="--")
        plt.plot(wl_med, res_qhi, color="black", lw=2, zorder=20, ls="--")
        plt.title("Resolving power per order")
        plt.xlabel(r"Wavelength  /  $\mathrm{\AA}$")
        plt.ylabel(r"$\lambda$  /  $\Delta \lambda$")
        plt.tight_layout()
        plt.show()

    # estimate the median resolving power

    res_all_qlo = np.quantile(res_all, pl)
    res_all_qhi = np.quantile(res_all, ph)
    res_all_med = np.median(res_all)
    res_all_min = res_all_med - res_all_qlo
    res_all_max = res_all_qhi - res_all_med
    if verbose: print("- R = %.0f^{+%.0f}_{-%.0f}" % \
                     (res_all_med, res_all_max, res_all_min))

    # orders with too few arc lines take the median
    fitted = {id(o): c for o, c in zip(orders, coeffs)}
    coeffs = [fitted.get(id(o), np.array([res_all_med])) for o in all_orders]

    dout = {"R_med": res_all_med,
            "R_lo": res_all_qlo,
            "R_hi": res_all_qhi,
            "coeffs": coeffs}

    return dout


def merge_resolution(wave_merged, orders, dres, npix=45, DEBUG_PLOTS=False):

    DEBUG_PLOTS_res = DEBUG_PLOTS
    # not necessary; already plotted
    DEBUG_PLOTS_res = False

    res_poly = []
    res_poly_wl = []
    for i, o in enumerate(orders):
        coeff = dres["coeffs"][i]
        xeval = np.linspace(np.min(o.wl), np.max(o.wl), 200)
        poly1d_fn = np.poly1d(coeff)
        yeval = poly1d_fn(xeval)
        res_poly.extend(yeval)
        res_poly_wl.extend(xeval)
        if DEBUG_PLOTS_res:
            plt.plot(xeval, yeval, lw=1.5)
    res_poly = np.array(res_poly)
    res_poly_wl = np.array(res_poly_wl)
    isort = np.argsort(res_poly_wl)
    res_poly = res_poly[isort]
    res_poly_wl = res_poly_wl[isort]
#    res_merged = resample(wave_merged, res_poly_wl, res_poly)
    res_merged = np.interp(wave_merged, res_poly_wl, res_poly)
    res_med = dres["R_med"]
    res_min = dres["R_lo"] / 3
    res_merged[res_merged<=res_min] = res_min
    # smooth
    res_merged = gaussian_filter1d(res_merged, npix,
                                   mode="constant", cval=res_med)

    if DEBUG_PLOTS_res:
        plt.plot(wave_merged, res_merged, ls="--", lw=2, color="black")
        plt.title("Resolving power")
        plt.tight_layout()
        plt.show()

    return res_merged


def _clean_scattered(spectrum, flats, comps, biases, orders, verbose=False):
    """Take the grating's scattered-light halo off the three lit frames."""
    biases = np.asarray(biases, dtype=float)
    out = []
    for frame, label in ((spectrum, "science"), (flats, "flat"),
                         (comps, "arc")):
        clean = remove_background(np.asarray(frame, dtype=float) - biases,
                                  orders, verbose=verbose, label=label)
        out.append(clean + biases)
    return out


def extract_spectrum(spectrum, flats, comps, biases, idcomp_offset="auto",
                     frame_for_slice=None,
                     normalize=True, idcomp_dir=DEFAULT_IDCOMP_DIR,
                     sampling=200, min_order_samples=6,
                     apply_barycorr=True,
                     verbose=False,
                     orders=None,
                     thar_list=None,
                     remove_scattered=True,
                     pixel_flat=True,
                     comp_times=None, arc_drift=None,
                     arc_method="global",
                     DEBUG_PLOTS=False, **kwargs):
    """Reduce one frame. `comp_times` (mid-exposure MJDs of `comps`) lets the
    wavelength zero point follow the arcs through the night; pass `orders` and
    `arc_drift` back in to reuse the night's solution."""

    radvel, bjd = get_barycorr(spectrum)
    frame_mjd = np.nan
    if isinstance(spectrum, str):
        frame_mjd = mid_exposure_mjd(fits.getheader(spectrum))
    gain, read_noise = get_detector_noise(spectrum, verbose=verbose)
    gain, read_noise = measure_detector_noise(flats, biases, gain_hdr=gain,
                                              read_noise_hdr=read_noise,
                                              verbose=verbose)

    spectrum = open_or_coadd_frame(spectrum)
    spectrum_raw = np.asarray(spectrum, dtype=float)
    n_flats = len(flats) if isinstance(flats, list) else 1
    flat_halves = _split_flats(flats, biases)
    flats = open_or_coadd_frame(flats)
    # before the scattered-light removal: the halo is real photons
    flats_raw = np.asarray(flats, dtype=float)
    comp_list = comps if isinstance(comps, list) else [comps]
    comps = combine_arcs(comps, verbose=verbose)
    comps_raw = comps
    biases = open_or_coadd_frame(biases)
    """
    # remove biases first
    spectrum = spectrum - biases
    flats = flats - biases
    comps = comps - biases
    biases -= biases
    """

    times_sigma = 2
    if orders is None:
        if frame_for_slice is None:
            frame_for_slice = flats
        else:
            if isinstance(frame_for_slice, list) and len(frame_for_slice) > 2:
                stack = [np.asarray(open_or_coadd_frame(f), dtype=float)
                         for f in frame_for_slice]
                frame_for_slice = np.median(stack, axis=0)
            else:
                frame_for_slice = open_or_coadd_frame(frame_for_slice)
            frame_for_slice = (frame_for_slice.astype(float)
                               + np.asarray(flats, dtype=float)) / 2
            """
            plt.imshow(frame_for_slice, norm="log")
            plt.gca().set_aspect('auto')
            plt.show()
            """

        # find orders in 2d image
        orders = find_orders(frame_for_slice, sampling=sampling,
                             min_order_samples=min_order_samples,
                             DEBUG_PLOTS=DEBUG_PLOTS, verbose=verbose)


        if remove_scattered:
            spectrum, flats, comps = _clean_scattered(
                spectrum, flats, comps, biases, orders, verbose=verbose)

        # extract calibration and solve dispersion relations for each identified order
        if arc_method == "global":
            orders = find_dispersion_global(orders, biases, comps, idcomp_dir,
                                            thar_list=thar_list,
                                            verbose=verbose)
        else:
            orders = find_dispersion(orders, biases, comps, idcomp_dir,
                                     idcomp_offset=idcomp_offset,
                                     thar_list=thar_list,
                                     verbose=verbose,
                                     DEBUG_PLOTS=DEBUG_PLOTS)

        # only keep orders that have a wavelength solution
        orders = [o for o in orders if o.wl is not None]
        for o in orders:
            o.wl_night = o.wl
        if comp_times is not None:
            arc_drift = measure_arc_drift(
                orders, [open_or_coadd_frame(c) for c in comp_list],
                comp_times, biases, comps_raw, verbose=verbose)
    elif remove_scattered:
        # geometry reused from an earlier frame, but this frame's halo is its own
        spectrum, flats, comps = _clean_scattered(
            spectrum, flats, comps, biases, orders, verbose=verbose)

    if flat_halves is not None:
        # the halves need the same halo off them as the master, or they share
        # structure that is not the detector
        halo = flats_raw - np.asarray(flats, dtype=float)
        flat_halves = tuple(h - halo for h in flat_halves)

    if verbose: print("- extracting orders")
    args = [(o, times_sigma) for o in orders]
    frames = {"spectrum": spectrum, "flats": flats,
              "biases": biases, "comps": comps,
              "spectrum_raw": spectrum_raw, "flats_raw": flats_raw,
              "n_flats": n_flats, "pixel_flat": pixel_flat,
              "flat_half1": None if flat_halves is None else flat_halves[0],
              "flat_half2": None if flat_halves is None else flat_halves[1],
              "gain": gain, "read_noise": read_noise}
    with shared_pool(frames) as pool:
        results = list(tqdm(pool.imap(extract_order, args), total=len(args)))
        orders = results

    drift = 0.0
    if arc_drift is not None and np.isfinite(frame_mjd):
        # held constant outside the first and last arc
        drift = float(np.interp(frame_mjd, *arc_drift))
        if verbose:
            print("- wavelength zero point moved by %+.3f km/s to the time of "
                  "this frame" % drift)
    for o in orders:
        if o.wl_night is not None:
            o.wl = o.wl_night * (1 + drift / (speed_of_light / 1000))

    if DEBUG_PLOTS:
        plt.title("Science, flat, arc, bias in each order")
        colors_sc = ["tab:red", "tab:blue"]
        colors_flat = ["tab:orange", "tab:pink"]
        colors_arc = ["tab:purple", "tab:green"]
        colors_bias = ["tab:gray", "black"]
        for k, o in enumerate(orders):
            plt.plot(o.wl, o.science, colors_sc[k%2])
            plt.plot(o.wl, o.flat, colors_flat[k%2])
            plt.plot(o.wl, o.comparison, colors_arc[k%2])
            plt.plot(o.wl, o.bias, colors_bias[k%2])
#            print(o.wl)
        plt.tight_layout()
        plt.show()

    if verbose: print("- done         ")

    if DEBUG_PLOTS:
        for o in orders:
            plt.scatter(o.cal_pix, np.log10(o.cal_wl), zorder=10, lw=1)
            plt.plot(o.pix, np.log10(o.wl), zorder=11, lw=1)
        plt.title("Dispersion relations")
        plt.xlabel("Extracted X pixel")
        plt.ylabel(r"log" "$\\lambda / \\mathrm{\\AA}$")
        plt.tight_layout()
        plt.show()

    # estimate spectral resolving power
    dres = estimate_resolution(orders, verbose=verbose, DEBUG_PLOTS=DEBUG_PLOTS)

    wave_merged, flux_merged, err_merged = merge_orders(
        orders, normalize=normalize, resolution=dres["R_med"],
        DEBUG_PLOTS=DEBUG_PLOTS, verbose=verbose)

    barycorr_applied = bool(apply_barycorr and (radvel is not None))
    if barycorr_applied:
        wave_merged = wlshift(wave_merged, radvel)

    # construct resolving power column
    res_merged = merge_resolution(wave_merged, orders, dres, DEBUG_PLOTS=DEBUG_PLOTS)


    flux_median = np.nanmedian(flux_merged)
    mask = np.isfinite(flux_merged) & (flux_merged > -flux_median)
    mask[[0, -1]] = False
    wave_merged = wave_merged[mask]
    flux_merged = flux_merged[mask]
    res_merged = res_merged[mask]
    err_merged = err_merged[mask]

    mask = mask_section(flux_merged, tlo=0, thi=0.005, return_mask=True)
    wave_merged = wave_merged[mask]
    flux_merged = flux_merged[mask]
    res_merged = res_merged[mask]
    err_merged = err_merged[mask]

    noise = err_merged
    if not np.any(np.isfinite(noise) & (noise > 0)):
        noise = estimate_noise(wave_merged, flux_merged)
    else:
        bad = ~np.isfinite(noise) | (noise <= 0)
        if bad.any():
            noise = noise.copy()
            noise[bad] = np.interp(wave_merged[bad], wave_merged[~bad],
                                   noise[~bad])

    dout = {"wave": wave_merged,
            "flux": flux_merged,
            "error": noise,
            "res": res_merged,
            "orders": orders,
            "arc_drift": arc_drift,
            "drift": drift,
            "bjd": bjd,
            "barycorr": radvel,
            "barycorr_applied": barycorr_applied}

    return dout


if __name__ == "__main__":
    # spectrum, flats, comps, biases
    bp = DEFAULT_DATA_DIR + os.sep
    idcomp_dir = DEFAULT_IDCOMP_DIR
    verbose = True
    spec = extract_spectrum(spectrum=bp+"e202409010033.fit",
                            flats=bp+"e202409010019.fit",
                            comps=bp+"e202409010029.fit",
                            biases=bp+"e202409010007.fit",
                            frame_for_slice=bp+"e202409020033.fit",
                            idcomp_dir=idcomp_dir,
                            verbose=verbose)

    plt.plot(spec["wave"], spec["flux"])
    plt.show()

