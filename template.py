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
import pandas as pd
from astropy.io import fits
from matplotlib import pyplot as plt
from echelle_reduction import (extract_spectrum, order_outputs,
                               mid_exposure_mjd)
from identify_orders import select_trace_frames
from resample_backend import BACKEND
from calibrate import load_thar_list
from tools import set_ncpu, get_ncpu
from paths import (DEFAULT_IDCOMP_DIR, DEFAULT_THAR_LIST, DEFAULT_DATA_DIR,
                   MURPHY_THAR_LIST, select_idcomp_dir)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data_dir", nargs="*", default=[DEFAULT_DATA_DIR],
                   help="one or more directories with the .fit frames, one "
                        "per night; they are reduced one after another "
                        "(default: the bundled example night)")
    p.add_argument("-o", "--outdir", default="done",
                   help="where to write reduced spectra (default: %(default)s)")
    p.add_argument("-s", "--science", default=None, metavar="NAME",
                   help="only reduce science frames whose filename contains "
                        "NAME (default: all of them)")
    p.add_argument("--idcomp-dir", default="auto",
                   help="reference line set, or \"auto\" (by date)")
    p.add_argument("--idcomp-offset", default="auto", metavar="PX",
                   help="cross-dispersion shift in pixels between the idcomp "
                        "reference and this night; \"auto\" measures it from "
                        "the data (default: %(default)s)")
    p.add_argument("--frame-for-slice", default="auto", metavar="FRAME",
                   help='frame used to trace the orders: "auto" to stack the '
                        'science frames with the most signal in the bluest '
                        'orders, "science" to use all of them, "flat" to use '
                        'only the flat, or a path to a FITS file '
                        '(default: %(default)s)')
    p.add_argument("--trace-stack", type=int, default=4, metavar="N",
                   help="how many science frames \"auto\" stacks to trace on; "
                        "the blue cutoff is set by the best frame, the rest "
                        "guard against cosmics and a bad pick "
                        "(default: %(default)s)")
    p.add_argument("--arc-method", choices=("global", "per-order"),
                   default="global",
                   help="one wavelength surface, or every order alone "
                        "(default: %(default)s)")
    p.add_argument("--thar-list", default=None, metavar="LIST",
                   help='ThAr catalogue: "lovis", "murphy", "both", or '
                        'comma-separated paths (default: full atlas)')
    p.add_argument("--no-normalize", dest="normalize", action="store_false",
                   help="skip continuum normalisation")
    p.add_argument("--no-scattered", dest="remove_scattered",
                   action="store_false",
                   help="keep the grating's scattered-light halo. It is only "
                        "2-3%% of a red order but comparable to the signal in "
                        "the blue, where leaving it in stops flat division "
                        "removing the blaze and makes the order ends droop")
    p.add_argument("--no-fits", dest="save_as_fits", action="store_false",
                   help="do not write the .fits output")
    p.add_argument("--no-ascii", dest="save_as_ascii", action="store_false",
                   help="do not write the .dat output")
    p.add_argument("--no-orders", dest="save_orders", action="store_false",
                   help="do not write the per-order .fit files")
    p.add_argument("--plot", dest="plot_spectra", action="store_true",
                   help="show the merged spectrum for each frame")
    p.add_argument("--debug-plots", dest="DEBUG_PLOTS", action="store_true",
                   help="show diagnostic plots from every reduction step")
    p.add_argument("--ncpu", type=int, default=None, metavar="N",
                   help="worker processes to use (default: every core). Pass "
                        "this to turn the worker count down on a shared "
                        "machine; asking for more workers than you have free "
                        "cores makes them contend rather than run")
    p.add_argument("-q", "--quiet", dest="verbose", action="store_false",
                   help="less output")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    data_dirs = args.data_dir or [DEFAULT_DATA_DIR]
    for d in data_dirs:
        if not os.path.isdir(d):
            sys.exit("data directory does not exist: %s" % d)
    if args.idcomp_dir != "auto" and not os.path.isdir(args.idcomp_dir):
        sys.exit("idcomp directory does not exist: %s" % args.idcomp_dir)

    frame_for_slice = args.frame_for_slice
    if frame_for_slice not in ("auto", "science", "flat") \
            and not os.path.exists(frame_for_slice):
        print(frame_for_slice + " does not exist")
        frame_for_slice = None

    thar_list = None
    if args.thar_list is not None:
        names = {"lovis": DEFAULT_THAR_LIST, "murphy": MURPHY_THAR_LIST}
        spec = "lovis,murphy" if args.thar_list == "both" else args.thar_list
        wanted = [w.strip() for w in spec.split(",") if w.strip()]
        paths = [names.get(w, w) for w in wanted]
        for p in paths:
            if not os.path.exists(p):
                sys.exit("ThAr line list does not exist: %s" % p)
        thar_list = load_thar_list(*paths)
        if args.verbose:
            print("> ThAr lines: %d covering %.0f-%.0f A"
                  % (len(thar_list), thar_list["wave_air"].min(),
                     thar_list["wave_air"].max()))

    # only override the default (every core) when --ncpu was actually given
    ncpu = set_ncpu(args.ncpu) if args.ncpu is not None else get_ncpu()
    if args.verbose:
        print("> resampling backend: %s" % BACKEND)
        print("> using %d worker process%s"
              % (ncpu, "" if ncpu == 1 else "es"))

    idcomp_offset = args.idcomp_offset
    if idcomp_offset != "auto":
        try:
            idcomp_offset = float(idcomp_offset)
        except ValueError:
            sys.exit('--idcomp-offset must be a number or "auto"')

    for d in data_dirs:
        if len(data_dirs) > 1:
            print("> night %s" % d.rstrip(os.sep))
        idcomp_dir = args.idcomp_dir
        if idcomp_dir == "auto":
            idcomp_dir = idcomp_dir_for_night(d, verbose=args.verbose)
        reduce_night(d, idcomp_dir,
                     fn_science=args.science,
                     idcomp_offset=idcomp_offset,
                     frame_for_slice=frame_for_slice,
                     trace_stack=args.trace_stack,
                     outdir=args.outdir,
                     normalize=args.normalize,
                     remove_scattered=args.remove_scattered,
                     verbose=args.verbose,
                     save_as_fits=args.save_as_fits,
                     save_as_ascii=args.save_as_ascii,
                     save_orders=args.save_orders,
                     thar_list=thar_list,
                     arc_method=args.arc_method,
                     plot_spectra=args.plot_spectra,
                     DEBUG_PLOTS=args.DEBUG_PLOTS,
                     fatal_if_empty=len(data_dirs) == 1)


def night_date(dir):
    """DATE-OBS of the night, taken from the first frame that carries one."""
    for file in sorted(os.listdir(dir)):
        if not file.endswith(".fit"):
            continue
        try:
            with fits.open(os.path.join(dir, file)) as hdul:
                date_obs = hdul[0].header.get("DATE-OBS")
        except Exception:
            continue
        if date_obs:
            return str(date_obs)
    return None


def idcomp_dir_for_night(dir, verbose=True):
    """Resolve --idcomp-dir auto for one night."""
    date_obs = night_date(dir)
    if date_obs is None:
        if verbose:
            print("- no DATE-OBS in %s; using the default idcomp set" % dir)
        return DEFAULT_IDCOMP_DIR
    chosen = select_idcomp_dir(date_obs)
    if verbose:
        print("- idcomp set for %s: %s" % (date_obs[:10],
                                           os.path.basename(chosen)))
    return chosen


def output_stem(frame, object_name):
    """Filename stem for one reduced frame:"""
    stem = re.sub(r"\.fit$", "", frame) + "_" + object_name
    stem = re.sub(r"[^\w.+-]", "_", stem)
    return re.sub(r"_+", "_", stem).strip("_")


def add_reduction_keys(header, s):
    """Record the time and velocity corrections in an output header."""
    if s["bjd"] is not None:
        header["BJD"] = (s["bjd"], "Barycentric JD (TDB), exposure midpoint")
    if s.get("barycorr") is not None:
        header["BARYCORR"] = (s["barycorr"], "Barycentric RV correction [km/s]")
    header["BARYAPPL"] = (bool(s.get("barycorr_applied", False)),
                          "BARYCORR applied to the wavelengths")
    header["ARCDRIFT"] = (s["drift"], "Arc drift applied to wavelengths [km/s]")
    header["ARCINTER"] = (s["arc_drift"] is not None,
                          "Zero point interpolated between arc blocks")


def order_files(odir):
    return sorted(glob.glob(os.path.join(glob.escape(odir), "order_m*.fit")))


def write_orders(odir, s, header):
    """One FITS table per order, named by physical order number."""
    tables = order_outputs(
        s["orders"], verbose=False,
        vel_corr=s["barycorr"] if s["barycorr_applied"] else None)
    os.makedirs(odir, exist_ok=True)
    written = []
    for d in tables:
        if d["m"] is None:
            continue
        hdr = header.copy()
        add_reduction_keys(hdr, s)
        hdr["ORDER"] = (d["m"], "Physical echelle order number")
        hdr["ORDERIDX"] = (int(d["id"]), "Order index on the detector")
        hdr["NORMALIZ"] = (False, "Continuum normalised")
        hdr["BLAZECOR"] = (d["blaze_correct"], "Residual blaze divided out")
        hdr["WAVEPRED"] = (d["predicted"], "Solution predicted from neighbours")
        hdr["WAVENLIN"] = (d["n_lines"], "Arc lines in the wavelength solution")
        # FITS cannot store a NaN card value
        if np.isfinite(d["fit_rms"]):
            hdr["WAVERMS"] = (d["fit_rms"], "Arc line residual rms [km/s]")
        cols = [fits.Column(name=name, array=d[key], format="D")
                for name, key in (("WAVE", "wl"), ("FLUX", "flux"),
                                  ("ERROR", "error"), ("RES", "res"))]
        path = os.path.join(odir, "order_m%02d.fit" % d["m"])
        # renamed when complete, so an interrupted run leaves no broken file
        fits.HDUList([fits.PrimaryHDU(header=hdr),
                      fits.BinTableHDU.from_columns(cols, name="SCIENCE")]
                     ).writeto(path + ".part", overwrite=True)
        os.replace(path + ".part", path)
        written.append(path)
    return written


def reduce_night(dir, idcomp_dir, fn_science=None,
                 idcomp_offset="auto",
                 frame_for_slice=None,
                 trace_stack=4,
                 outdir="done",
                 verbose=True,
                 normalize=True,
                 remove_scattered=True,
                 thar_list=None,
                 arc_method="global",
                 save_as_fits=True,
                 save_as_ascii=True,
                 save_orders=True,
                 plot_spectra=False,
                 DEBUG_PLOTS=False,
                 fatal_if_empty=True):

    flats = []
    biases = []
    comps = []
    comp_times = []

    science = []
    scname = []
    all_science = []

    for file in sorted(os.listdir(dir)):
        if file.endswith(".fit"):
            with fits.open(os.path.join(dir, file)) as hdul:
                header = dict(hdul[0].header)
                ftype = header["OBJECT"]
                data = np.asarray(hdul[0].data) if ftype in ("zero", "flat", "comp") else None
            if ftype == "zero":
                biases.append(data)
            elif ftype == "flat":
                flats.append(data)
            elif ftype == "comp":
                comps.append(data)
                comp_times.append(mid_exposure_mjd(header))
            else:
                all_science.append(file)
                if (fn_science is None) or (fn_science in file):
                    science.append(file)
                    scname.append(ftype.strip().replace(" ", "_"))

    if len(science) == 0:
        if fn_science is not None:
            msg = "did not find %s in %s" % (fn_science, dir)
        else:
            msg = "no science frames found in %s" % dir
        if fatal_if_empty:
            sys.exit(msg)
        print("> skipping %s: %s" % (dir, msg))
        return

    os.makedirs(outdir, exist_ok=True)

    trace_frames = None
    if frame_for_slice == "auto":
        bias_ref = np.median(biases, axis=0) if len(biases) else None
        # the flat tells blue from red: it falls away towards the blue
        flat_ref = np.median(flats, axis=0) if len(flats) else None
        trace_frames = select_trace_frames(
            [os.path.join(dir, sc) for sc in all_science],
            bias=bias_ref, nstack=trace_stack, verbose=verbose,
            flat=flat_ref)
        if not trace_frames:
            if verbose:
                print("- no usable science frame to trace on; using the flat")
            trace_frames = None

    orders = None
    arc_drift = None
    for i in range(len(science)):
        fp = science[i]
        name = scname[i]

        stem = output_stem(fp, name)
        fp_save = os.path.join(outdir, stem)
        fp_save_fits = fp_save + ".fits"
        fp_save_ascii = fp_save + ".dat"
        odir = os.path.join(outdir, "orders_" + stem)
        orders_missing = save_orders and not order_files(odir)
        if (save_as_fits and (not os.path.exists(fp_save_fits))) or \
           (save_as_ascii and (not os.path.exists(fp_save_ascii))) or \
           orders_missing:
            print("> reducing %s (%s)" % (fp, name))
            tstart = time.time()
            if frame_for_slice == "auto":
                frame_for_slice_i = trace_frames
            elif frame_for_slice == "science":
                frame_for_slice_i = [os.path.join(dir, sc) for sc in science]
            elif frame_for_slice == "flat":
                frame_for_slice_i = None
            else:
                frame_for_slice_i = frame_for_slice
            s = extract_spectrum(os.path.join(dir, fp), flats, comps, biases,
                                 idcomp_offset=idcomp_offset,
                                 frame_for_slice=frame_for_slice_i,
                                 orders=orders,
                                 comp_times=comp_times, arc_drift=arc_drift,
                                 normalize=normalize,
                                 remove_scattered=remove_scattered,
                                 idcomp_dir=idcomp_dir,
                                 thar_list=thar_list,
                                 arc_method=arc_method,
                                 verbose=verbose,
                                 DEBUG_PLOTS=DEBUG_PLOTS)
            tstop = time.time()
            print("> done in %.1f s" % (tstop-tstart))
            orders = s["orders"]
            arc_drift = s["arc_drift"]

            mask_good = np.isfinite(s["error"]) & (s["error"] > 0)
            if np.any(mask_good):
                SNR = float(np.nanmedian(s["flux"][mask_good]/s["error"][mask_good]))
            else:
                SNR = float("nan")
            print("> median SNR = %.1f" % SNR)

            if save_as_fits:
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
            if save_as_ascii:
                d_save = np.vstack([s["wave"], s["flux"], s["error"], s["res"]]).T
                np.savetxt(fp_save_ascii, d_save, fmt="%1.6f")
                print("> saved to", fp_save_ascii)
            if save_orders:
                written = write_orders(odir, s,
                                       fits.getheader(os.path.join(dir, fp)))
                print("> saved %d order files to %s" % (len(written), odir))

            if plot_spectra:
                plt.plot(s["wave"], s["flux"], linewidth=1, color="black")
                plt.plot(s["wave"], s["error"], linewidth=1, color="gray")
                plt.ylim((0, 2))
                plt.legend()
                plt.title("Merged spectrum")
                plt.xlabel("Wavelength / Angstrom")
                plt.ylabel("Normalised flux")
                plt.tight_layout()
                plt.show()
        else:
            print("> skipped %s (%s)" % (fp, name))


if __name__ == "__main__":
    # Windows re-imports this module in every worker; freeze_support() is what
    # keeps a frozen build from re-running the reduction instead
    multiprocessing.freeze_support()
    main()
