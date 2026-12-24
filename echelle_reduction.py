"""Calibrate a night and reduce its frames.

    night = calibrate_night(flats, arcs, biases, arc_times, star_images)
    spectrum = reduce_frame(path, night)
"""
import copy

import numpy as np

import astropy.units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time

import diagnostics
from blaze_model import blazes_for_orders
from calibrate import drift_velocity, find_dispersion, measure_arc_drift
from cosmics import find_cosmics
from detector import measure_detector_noise
from identify_orders import find_orders
from merge import (find_bad_columns, median_resolution, merge_orders,
                   merge_resolution, order_resolution)
from scattered import remove_background
from tellurics import zero_point
from tools import C_KMS
from water import transmission, water_column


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


def get_barycorr(header):
    """Barycentric correction (km/s) and BJD (TDB) of the middle of an
    exposure; None if the header lacks what it takes."""
    try:
        location = EarthLocation(lat=header["LATITUDE"],
                                 lon=header["LONGITUD"],
                                 height=header["HEIGHT"])
        target = SkyCoord(ra=header["RA"], dec=header["DEC"],
                          unit=(u.hourangle, u.deg))
    except KeyError:
        print("> failed to compute barycorr")
        return None, None
    time = Time(mid_exposure_mjd(header), format="mjd", scale="utc",
                location=location)
    velocity = target.radial_velocity_correction(obstime=time)
    return (velocity.to(u.km / u.s).value,
            (time.tdb + time.light_travel_time(target)).jd)


def combine_arcs(arcs):
    """Median arc of a night, without the first exposure if there are many."""
    return np.median(arcs[1:] if len(arcs) > 3 else arcs, axis=0)


def wlshift(wl, vel_corr):
    return wl * (1 + vel_corr / C_KMS)


def order_outputs(orders, max_wl=8900, margin=40, blaze_correct=True,
                  blaze_min=0.05, vel_corr=None,
                  water=(np.nan, np.nan)):
    """Per-order spectra on their own pixels: no continuum fit, no rebinning.

    Flux and error are flat-fielded already; the modelled residual blaze is
    divided out where there is one. `vel_corr` (km/s) shifts the wavelengths.
    `water` is the telluric water column and its velocity.
    `margin` pixels go at each end, where the flat fails at the detector edge;
    `bad_columns` are left out.
    """
    usable = [o for o in orders if np.min(o.wl) < max_wl]

    def cut(a):
        return a[margin:len(a) - margin]

    wave = [cut(o.wl) for o in usable]
    flux = [cut(o.science) for o in usable]
    blazes = [None] * len(usable)
    if blaze_correct:
        blazes, _ = blazes_for_orders(wave, [cut(o.flat) for o in usable],
                                      ids=[o.id for o in usable])

    bad = find_bad_columns(usable, margin) - margin

    out = []
    for o, wl, flx, blaze in zip(usable, wave, flux, blazes):
        err = cut(o.science_err)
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
        res = order_resolution(o, wl)
        fit_rms = np.nan
        if len(o.cal_wl) and not o.wl_predicted:
            pix = np.arange(len(o.wl)) + 1.0
            at_line = np.interp(o.cal_pix, pix, o.wl_night)
            fit_rms = C_KMS * float(np.sqrt(np.mean(np.square(
                (o.cal_wl - at_line) / at_line))))
        water_lines = transmission(wl, *water, res)
        if vel_corr is not None:
            wl = wlshift(wl, vel_corr)
        # an infinite error marks a saturated or lost pixel
        keep = np.isfinite(wl) & np.isfinite(flx) & ~np.isinf(err)
        keep[bad[bad < len(keep)]] = False
        rows = np.flatnonzero(keep)
        rows = rows[np.argsort(wl[rows])]
        if len(rows) == 0:
            continue
        out.append({"id": o.id,
                    "m": o.order_number,
                    "wl": wl[rows], "flux": flx[rows],
                    "error": np.where(np.isfinite(err) & (err > 0),
                                      err, np.nan)[rows],
                    "res": res[rows],
                    "water": water_lines[rows],
                    "blaze_correct": blaze is not None,
                    "n_lines": 0 if o.wl_predicted else len(o.cal_wl),
                    "fit_rms": fit_rms,
                    "predicted": bool(o.wl_predicted)})
    return sorted(out, key=lambda d: d["wl"][0])


def calibrate_night(flats, arcs, biases, arc_times, star_images,
                    verbose=False, DEBUG_PLOTS=False):
    """All that the science frames of a night share, as a dict. `star_images`
    are traced along with the flat."""
    bias, flat = np.mean(biases, axis=0), np.mean(flats, axis=0)
    arcs = [a - bias for a in arcs]
    arc = combine_arcs(arcs)
    gain, read_noise = measure_detector_noise(flats, biases, verbose=verbose)

    frame = np.mean([flat, *star_images], axis=0)
    traces = find_orders(frame, verbose=verbose)
    if DEBUG_PLOTS:
        diagnostics.traces(frame, traces)

    flat = flat - bias
    clean_flat = remove_background(flat, traces, verbose=verbose, label="flat")
    clean_arc = remove_background(arc, traces, verbose=verbose, label="arc")
    saturated = [o.saturated_columns(clean_arc + bias, reach=8)
                 for o in traces]
    orders = [o for o in find_dispersion(traces, clean_arc, saturated,
                                         verbose=verbose)
              if o.wl is not None]

    halves = None
    if len(flats) >= 2 and len(biases) >= 2:
        halo = flat - clean_flat
        # each half keeps its own biases: only the detector is common to both
        halves = [np.mean(flats[k::2], axis=0) - np.mean(biases[k::2], axis=0)
                  - halo for k in (0, 1)]
    for o in orders:
        o.wl_night = o.wl
        o.set_flat(clean_flat, halves)
    return {"bias": bias, "flat": flat, "clean_flat": clean_flat, "arc": arc,
            "gain": gain, "read_noise": read_noise,
            "traces": traces, "orders": orders,
            "arc_drift": measure_arc_drift(orders, arcs, arc_times, arc,
                                           verbose=verbose),
            "resolution": median_resolution(orders, verbose=verbose)}


def reduce_frame(path, night, normalize=True, verbose=False,
                 DEBUG_PLOTS=False):
    """Reduce one science frame with the result of `calibrate_night`."""
    with fits.open(path) as hdul:
        header, raw = hdul[0].header, np.asarray(hdul[0].data, dtype=float)
    barycorr, bjd = get_barycorr(header)
    mjd = mid_exposure_mjd(header)

    image = raw - night["bias"]
    clean = remove_background(image, night["traces"], verbose=verbose,
                              label="science")
    gain, read_noise = night["gain"], night["read_noise"]
    hits = find_cosmics(image, gain, read_noise)
    orders = [copy.copy(o) for o in night["orders"]]
    for o in orders:
        o.set_science(clean, image, o.saturated_columns(raw), gain, read_noise,
                      hits)

    drift, arc_drift = 0.0, night["arc_drift"]
    if arc_drift is not None and np.isfinite(mjd):
        moves = [drift_velocity(arc_drift, mjd, o.wl_night) for o in orders]
        for o, v in zip(orders, moves):
            o.wl = wlshift(o.wl_night, v)
        drift = float(np.median(moves))
        if verbose:
            print("- wavelength zero point moved by %+.3f km/s to the time of "
                  "this frame" % drift)
    o2_shift, o2_err, o2_bands = zero_point(
        [(o.wl, o.science, o.science_err) for o in orders])
    for o in orders:
        o.wl = o.wl / (1 + o2_shift / C_KMS)
    if verbose:
        print("- O2 bands: scale off by %+.3f +- %.3f km/s, corrected "
              "(%d measured)" % (o2_shift, o2_err, len(o2_bands)))
    water = water_column([(o.wl, o.science, o.science_err,
                           order_resolution(o, o.wl)) for o in orders])
    if verbose:
        print("- water: %.1f mm at %+.3f km/s (%d bands)" % water)

    if DEBUG_PLOTS:
        diagnostics.frames(night["bias"], night["flat"], night["arc"], image)
        diagnostics.scattered_light(
            {"Star": image, "Flat": night["flat"]},
            {"Star": clean, "Flat": night["clean_flat"]})
        diagnostics.wavelengths(orders)
        if arc_drift is not None:
            diagnostics.arc_drift(arc_drift[0], orders, mjd, lambda t, wl:
                                  drift_velocity(arc_drift, t, wl))
        diagnostics.extraction(orders)
        diagnostics.resolution(orders, order_resolution)

    wave, flux, error = merge_orders(
        orders, night["resolution"], normalize=normalize,
        DEBUG_PLOTS=DEBUG_PLOTS, verbose=verbose)
    res = merge_resolution(wave, orders)
    water_lines = transmission(wave, *water[:2], res)
    if barycorr is not None:
        wave = wlshift(wave, barycorr)

    good = np.isfinite(flux) & (flux > -np.nanmedian(flux))
    good[[0, -1]] = False
    wave, flux, error, res, water_lines = (
        a[good] for a in (wave, flux, error, res, water_lines))
    known = np.isfinite(error) & (error > 0)
    error[~known] = np.interp(wave[~known], wave[known], error[known])
    return {"wave": wave, "flux": flux, "error": error, "res": res,
            "water": water_lines, "orders": orders,
            "bjd": bjd, "barycorr": barycorr,
            "drift": drift, "arcs_interpolated": arc_drift is not None,
            "o2_shift": o2_shift, "o2_err": o2_err, "o2_bands": len(o2_bands),
            "h2o_column": water[0], "h2o_shift": water[1],
            "h2o_bands": water[2]}
