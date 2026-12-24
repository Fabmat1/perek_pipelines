"""Reduce one or more nights of Perek echelle data."""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import glob
import re
import sys
import multiprocessing
import time
import argparse
import numpy as np
from astropy.io import fits
import diagnostics
from echelle_reduction import (calibrate_night, mid_exposure_mjd,
                               order_outputs, reduce_frame)
from frames import CALIBRATIONS, clean_biases, load_night
from identify_orders import trace_images
from tools import set_ncpu, get_ncpu
from paths import DEFAULT_DATA_DIR


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_dir", nargs="*", default=[DEFAULT_DATA_DIR],
                   help="night directories (default: example night)")
    p.add_argument("-o", "--outdir", default="done",
                   help="output directory (default: %(default)s)")
    p.add_argument("-s", "--science", default=None, metavar="NAME",
                   help="only frames whose filename contains NAME")
    p.add_argument("--no-normalize", dest="normalize", action="store_false",
                   help="skip continuum normalisation")
    p.add_argument("--orders-ascii", dest="save_orders_ascii",
                   action="store_true",
                   help="also write one ASCII file per order")
    p.add_argument("--plot", dest="plot_spectra", action="store_true",
                   help="show each merged spectrum")
    p.add_argument("--debug-plots", dest="DEBUG_PLOTS", action="store_true",
                   help="show plots of every reduction step")
    p.add_argument("--ncpu", type=int, default=None, metavar="N",
                   help="worker processes (default: every core)")
    p.add_argument("-q", "--quiet", dest="verbose", action="store_false",
                   help="less output")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for d in args.data_dir:
        if not os.path.isdir(d):
            sys.exit("data directory does not exist: %s" % d)

    ncpu = set_ncpu(args.ncpu) if args.ncpu is not None else get_ncpu()
    if args.verbose:
        print("> using %d worker process%s"
              % (ncpu, "" if ncpu == 1 else "es"))

    for d in args.data_dir:
        if len(args.data_dir) > 1:
            print("> night %s" % d.rstrip(os.sep))
        reduce_night(d, fn_science=args.science,
                     outdir=args.outdir,
                     normalize=args.normalize,
                     verbose=args.verbose,
                     save_orders_ascii=args.save_orders_ascii,
                     plot_spectra=args.plot_spectra,
                     DEBUG_PLOTS=args.DEBUG_PLOTS,
                     fatal_if_empty=len(args.data_dir) == 1)


def output_stem(frame, object_name):
    """Filename stem for one reduced frame:"""
    stem = re.sub(r"\.fit$", "", frame) + "_" + object_name
    stem = re.sub(r"[^\w.+-]", "_", stem)
    return re.sub(r"_+", "_", stem).strip("_")


def add_reduction_keys(header, s):
    """Record the time and velocity corrections in an output header."""
    if s["barycorr"] is not None:
        header["BJD"] = (s["bjd"], "Barycentric JD (TDB), exposure midpoint")
        header["BARYCORR"] = (s["barycorr"], "Barycentric RV correction [km/s]")
    header["BARYAPPL"] = (s["barycorr"] is not None,
                          "BARYCORR applied to the wavelengths")
    header["ARCDRIFT"] = (s["drift"], "Median arc drift applied [km/s]")
    header["ARCINTER"] = (s["arcs_interpolated"],
                          "Zero point interpolated between arc blocks")
    header["O2SHIFT"] = (s["o2_shift"], "O2 band velocity removed [km/s]")
    header["O2ERR"] = (s["o2_err"], "Uncertainty of O2SHIFT [km/s]")
    header["O2BANDS"] = (s["o2_bands"], "O2 measurements; 0: typical offset")
    if s["h2o_bands"]:
        header["H2OCOL"] = (s["h2o_column"], "Water in the line of sight [mm]")
        header["H2OSHIFT"] = (s["h2o_shift"],
                              "Water line velocity, not applied [km/s]")
    header["H2OBANDS"] = (s["h2o_bands"], "Water bands; 0: column WATER is 1")
    header["AIRORVAC"] = ("air", "Wavelength scale")


def write_atomic(path, write):
    """Renamed when complete, so an interrupted run leaves no broken file."""
    write(path + ".part")
    os.replace(path + ".part", path)


def order_tables(s):
    """Per-order spectra, on the merged spectrum's velocity scale."""
    return order_outputs(s["orders"], vel_corr=s["barycorr"],
                         water=(s["h2o_column"], s["h2o_shift"]))


ORDER_COLUMNS = (("WAVE", "wl", "Angstrom"), ("FLUX", "flux", None),
                 ("ERROR", "error", None), ("RES", "res", None),
                 ("WATER", "water", None))


def write_orders_fits(path, tables, s, header):
    """One FITS file per frame with a table extension ORDER_NN per order."""
    header = header.copy()
    add_reduction_keys(header, s)
    header["NORMALIZ"] = (False, "Continuum normalised")
    header["NORDERS"] = (len(tables), "Number of order extensions")
    hdul = fits.HDUList([fits.PrimaryHDU(header=header)])
    for d in tables:
        hdu = fits.BinTableHDU.from_columns(
            [fits.Column(name=name, array=d[key], format="D", unit=unit)
             for name, key, unit in ORDER_COLUMNS],
            name="ORDER_%02d" % d["m"])
        hdr = hdu.header
        hdr["ORDER"] = (d["m"], "Physical echelle order number")
        hdr["ORDERIDX"] = (int(d["id"]), "Order index on the detector")
        hdr["BLAZECOR"] = (d["blaze_correct"], "Residual blaze divided out")
        hdr["WAVEPRED"] = (d["predicted"],
                           "Solution predicted from neighbours")
        hdr["WAVENLIN"] = (d["n_lines"],
                           "Arc lines in the wavelength solution")
        # FITS cannot store a NaN card value
        if np.isfinite(d["fit_rms"]):
            hdr["WAVERMS"] = (d["fit_rms"], "Arc line residual rms [km/s]")
        hdul.append(hdu)
    write_atomic(path, lambda p: hdul.writeto(p, overwrite=True))


def write_orders_ascii(odir, tables):
    """One text file per order, named by physical order number."""
    os.makedirs(odir, exist_ok=True)
    for d in tables:
        data = np.column_stack([d[key] for _, key, _ in ORDER_COLUMNS])
        write_atomic(
            os.path.join(odir, "order_m%02d.dat" % d["m"]),
            lambda p: np.savetxt(p, data, fmt="%.6f %.8g %.8g %.1f %.5f",
                                 header=" ".join(c[0] for c in ORDER_COLUMNS)))


def reduce_night(dir, fn_science=None,
                 outdir="done",
                 verbose=True,
                 normalize=True,
                 save_orders_ascii=False,
                 plot_spectra=False,
                 DEBUG_PLOTS=False,
                 fatal_if_empty=True):
    """Reduce the science frames of one night that have no output yet."""

    night = load_night(dir, verbose=verbose)
    biases = clean_biases([f[2] for f in night["zero"]])
    flats = [f[2] for f in night["flat"]]
    comps = [f[2] for f in night["comp"]]
    comp_times = [mid_exposure_mjd(f[1]) for f in night["comp"]]
    all_science = [f[0] for f in night["science"]]
    wanted = [f for f in night["science"]
              if fn_science is None or fn_science in f[0]]
    science = [f[0] for f in wanted]
    scname = [f[1]["OBJECT"].strip().replace(" ", "_") for f in wanted]

    missing = [k for k in CALIBRATIONS if not night[k]]
    if len(science) == 0 or missing:
        if len(science) and missing:
            msg = "no usable %s frames in %s" % (" or ".join(missing), dir)
        elif fn_science is not None:
            msg = "did not find %s in %s" % (fn_science, dir)
        else:
            msg = "no science frames found in %s" % dir
        if fatal_if_empty:
            sys.exit(msg)
        print("> skipping %s: %s" % (dir, msg))
        return

    os.makedirs(outdir, exist_ok=True)

    star_images = trace_images(
        [os.path.join(dir, sc) for sc in night["trace"] or all_science],
        bias=np.median(biases, axis=0), verbose=verbose)

    calibration = None
    for i in range(len(science)):
        fp = science[i]
        name = scname[i]

        stem = output_stem(fp, name)
        fp_save = os.path.join(outdir, stem)
        fp_save_fits = fp_save + ".fits"
        fp_save_ascii = fp_save + ".dat"
        # not beside the merged spectra, which are read as "*.fits"
        fp_orders = os.path.join(outdir, "orders", stem)
        outputs = [fp_save_fits, fp_save_ascii, fp_orders + ".fits"]
        ascii_missing = save_orders_ascii and not glob.glob(
            os.path.join(glob.escape(fp_orders), "order_m*.dat"))
        if ascii_missing or not all(os.path.exists(p) for p in outputs):
            print("> reducing %s (%s)" % (fp, name))
            tstart = time.time()
            if calibration is None:
                calibration = calibrate_night(
                    flats, comps, biases, comp_times, star_images,
                    verbose=verbose, DEBUG_PLOTS=DEBUG_PLOTS)
            s = reduce_frame(os.path.join(dir, fp), calibration,
                             normalize=normalize, verbose=verbose,
                             DEBUG_PLOTS=DEBUG_PLOTS)
            tstop = time.time()
            print("> done in %.1f s" % (tstop-tstart))

            mask_good = np.isfinite(s["error"]) & (s["error"] > 0)
            if np.any(mask_good):
                SNR = float(np.nanmedian(s["flux"][mask_good]/s["error"][mask_good]))
            else:
                SNR = float("nan")
            print("> median SNR = %.1f" % SNR)

            # steal the original header
            with fits.open(os.path.join(dir, fp)) as hdul:
                header = hdul[0].header
            add_reduction_keys(header, s)
            # FITS cannot store a NaN card value
            if np.isfinite(SNR):
                header["SNR"] = SNR
            primary_hdu = fits.PrimaryHDU(header=header)
            fits_cols = [fits.Column(name=key, array=s[key], format='D') for key in s if type(s[key]) == np.ndarray]
            table_hdu = fits.BinTableHDU.from_columns(fits_cols, name="SCIENCE")
            hdul = fits.HDUList([primary_hdu, table_hdu])
            hdul.writeto(fp_save_fits, overwrite=True)
            print("> saved to", fp_save_fits)

            d_save = np.vstack([s["wave"], s["flux"], s["error"], s["res"],
                                s["water"]]).T
            np.savetxt(fp_save_ascii, d_save, fmt="%1.6f")
            print("> saved to", fp_save_ascii)

            os.makedirs(os.path.dirname(fp_orders), exist_ok=True)
            tables = order_tables(s)
            write_orders_fits(fp_orders + ".fits", tables, s,
                              fits.getheader(os.path.join(dir, fp)))
            print("> saved %d orders to %s.fits" % (len(tables), fp_orders))
            if save_orders_ascii:
                write_orders_ascii(fp_orders, tables)
                print("> saved %d order files to %s" % (len(tables), fp_orders))

            if plot_spectra or DEBUG_PLOTS:
                diagnostics.merged(s["wave"], s["flux"], s["error"])
        else:
            print("> skipped %s (%s)" % (fp, name))


if __name__ == "__main__":
    # Windows re-imports this module in every worker; freeze_support() is what
    # keeps a frozen build from re-running the reduction instead
    multiprocessing.freeze_support()
    main()
