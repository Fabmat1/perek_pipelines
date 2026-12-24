"""Plots of the reduction, one per step, in the order of the pipeline.

Usage: python template.py NIGHT --science FRAME --debug-plots
"""
import numpy as np
from matplotlib import pyplot as plt

DATA, ALTERNATE, MODEL = "#2a78d6", "#1baf7a", "#eb6834"
INK, MUTED = "black", "0.65"
WAVELENGTH = "Wavelength (Å)"


def _finish(fig):
    fig.tight_layout()
    plt.show()


def _image(ax, image, title, qlo=1, qhi=99.7):
    lo, hi = np.percentile(image, [qlo, qhi])
    scaled = np.arcsinh((image - lo) / max(0.02 * (hi - lo), 1))
    ax.imshow(scaled, cmap="gray", aspect="auto", interpolation="nearest",
              vmax=np.arcsinh((hi - lo) / max(0.02 * (hi - lo), 1)))
    ax.set_title(title)


def _middle(orders, wave):
    """Index of the order whose centre is nearest to a wavelength."""
    return int(np.argmin([abs(np.median(o.wl) - wave) for o in orders]))


def frames(bias, flat, arc, science):
    fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    _image(axs[0, 0], bias, "Bias")
    _image(axs[0, 1], flat - bias, "Flat")
    _image(axs[1, 0], arc - bias, "Arc")
    _image(axs[1, 1], science - bias, "Star")
    for ax in axs[1]:
        ax.set_xlabel("Column")
    for ax in axs[:, 0]:
        ax.set_ylabel("Row")
    _finish(fig)


def traces(frame, orders):
    """All traces, and the extraction apertures in a small region."""
    ny, nx = frame.shape
    x = np.arange(nx)
    rows = np.array([o.evaluate(x) for o in orders])
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    for ax, lw in zip(axs, (0.5, 1.5)):
        _image(ax, frame, "", qlo=5, qhi=99.5)
        ax.set_xlabel("Column")
        for y in rows:
            ax.plot(x, y, color=MODEL, lw=lw)
    axs[0].set(title="Orders", ylabel="Row", xlim=(0, nx),
               ylim=(min(rows.max() + 40, ny), max(rows.min() - 40, 0)))
    middle = rows[len(rows) // 2, nx // 2]
    for o in orders:
        columns, y, weight = o.aperture(ny, nx)
        used = weight > 0
        lo = np.where(used, y, ny).min(axis=1) - 0.5
        hi = np.where(used, y, 0).max(axis=1) + 0.5
        axs[1].fill_between(columns, lo, hi, color=DATA, alpha=0.3, lw=0)
    axs[1].set(title="Apertures", xlim=(nx // 2 - 60, nx // 2 + 60),
               ylim=(middle + 40, middle - 40))
    _finish(fig)


def scattered_light(raw, clean, halfcol=20):
    """Cut across the orders; `raw` and `clean` are {name: image}."""
    fig, axs = plt.subplots(len(raw), 1, figsize=(11, 3.2 * len(raw)),
                            sharex=True, squeeze=False)
    for ax, name in zip(axs[:, 0], raw):
        mid = raw[name].shape[1] // 2
        cut = slice(mid - halfcol, mid + halfcol)
        light = np.median(raw[name][:, cut], axis=1)
        halo = np.median((raw[name] - clean[name])[:, cut], axis=1)
        ax.plot(light, color=DATA, lw=0.8, label=name)
        ax.plot(halo, color=MODEL, lw=2, label="Scattered light")
        ax.set_yscale("log")
        ax.set_ylim(max(0.5 * np.percentile(halo, 5), 0.5), 2 * light.max())
        ax.set_ylabel("Counts")
        ax.legend(loc="upper left", frameon=False)
    axs[0, 0].set_title("Scattered light")
    axs[-1, 0].set_xlabel("Row")
    _finish(fig)


def extraction(orders):
    """Extracted counts of star, flat and arc; neighbours alternate."""
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ax, name in zip(axs, ("Star", "Flat", "Arc")):
        top = []
        for k, o in enumerate(orders):
            y = {"Star": o.science * o.flat, "Flat": o.flat,
                 "Arc": o.arc}[name]
            ax.plot(o.wl, y, color=(DATA, ALTERNATE)[k % 2], lw=0.7)
            top.append(np.nanpercentile(y, 99.5))
        ax.set(ylabel="Counts", title=name, ylim=(0, 1.1 * max(top)))
    axs[-1].set_xlabel(WAVELENGTH)
    _finish(fig)


def wavelengths(orders):
    fig, axs = plt.subplots(2, 1, figsize=(9, 8), height_ratios=[2, 1])
    for k, o in enumerate(orders):
        axs[0].plot(np.arange(len(o.wl_night)), o.wl_night, color=MUTED, lw=0.8)
        if o.cal_wl is None or len(o.cal_wl) == 0:
            continue
        column = o.cal_pix - 1                  # line positions count from 1
        axs[0].plot(column, o.cal_wl, ".", color=DATA, ms=4)
        fit = np.interp(column, np.arange(len(o.wl_night)), o.wl_night)
        axs[1].plot(o.cal_wl, (o.cal_wl / fit - 1) * 299792.458, ".",
                    color=DATA, ms=3)
    axs[0].set(title="Wavelength solution", xlabel="Column",
               ylabel=WAVELENGTH)
    axs[1].axhline(0, color=INK, lw=0.8)
    axs[1].set(xlabel=WAVELENGTH, ylabel="Residual (km/s)", ylim=(-1, 1))
    _finish(fig)


def arc_drift(blocks, orders, mjd, velocity):
    """Drift through the night; `velocity(mjd, wave)` is the one applied."""
    if not np.isfinite(mjd):
        return
    day = np.floor(min(blocks.min(), mjd))
    lo, hi = min(blocks.min(), mjd), max(blocks.max(), mjd)
    times = np.linspace(lo - 0.01, hi + 0.01, 60)
    fig, ax = plt.subplots(figsize=(8, 5))
    for wave, color in ((4200, DATA), (5500, ALTERNATE), (7500, MODEL)):
        wl = orders[_middle(orders, wave)].wl_night

        def middle(t):
            return float(velocity(t, wl)[len(wl) // 2])

        ax.plot((times - day) * 24, [middle(t) for t in times], color=color,
                lw=2, label="%d Å" % wave)
        ax.plot((blocks - day) * 24, [middle(t) for t in blocks], "o",
                color=color, ms=8)
    ax.axvline((mjd - day) * 24, color=INK, ls="--", lw=1, label="Star")
    ax.set(title="Arc drift", xlabel="UT (h)", ylabel="Shift (km/s)")
    ax.legend(frameon=False)
    _finish(fig)


def resolution(orders, model):
    """Arc lines, and `model(order, wavelengths)` along each order."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for o in orders:
        ax.plot(o.cal_wl, o.cal_wl / o.cal_wl_fwhm, ".", color=MUTED, ms=4)
        ax.plot(o.wl, model(o, o.wl), color=DATA, lw=2)
    ax.set(title="Resolving power", xlabel=WAVELENGTH,
           ylabel="λ / Δλ", ylim=(0, None))
    _finish(fig)


def blaze(waves, flats, blazes):
    """Flats and the blaze that they leave in the star."""
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for k, (wl, flat) in enumerate(zip(waves, flats)):
        color = (DATA, ALTERNATE)[k % 2]
        if flat is not None:
            axs[0].plot(wl[30:-30], flat[30:-30], color=color, lw=1)
        if blazes is not None and blazes[k] is not None:
            axs[1].plot(wl, blazes[k], color=color, lw=1)
    axs[0].set(title="Flat", ylabel="Counts", yscale="log")
    axs[1].set(title="Blaze model", xlabel=WAVELENGTH, ylim=(0, 1.2))
    _finish(fig)


def continuum(waves, fluxes, continua, keeps, centre=4400, norders=5):
    """Continuum fit of a few neighbouring orders."""
    near = np.argsort([abs(np.median(w) - centre) for w in waves])[:norders]
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    top = 0
    for j, i in enumerate(sorted(near)):
        color = (DATA, ALTERNATE)[j % 2]
        w, f, c, k = waves[i], fluxes[i], continua[i], keeps[i]
        used = np.where(k, f, np.nan)
        axs[0].plot(w, f, color=MUTED, lw=0.7)
        axs[0].plot(w, used, color=color, lw=0.7)
        axs[0].plot(w, np.where(k, c, np.nan), color=MODEL, lw=2,
                    label=None if j else "Continuum")
        axs[1].plot(w, used / c, color=color, lw=0.7)
        top = max(top, np.nanmax(np.where(k, c, np.nan)))
    axs[0].set(title="Flat-fielded orders", ylabel="Flux", ylim=(0, 1.3 * top))
    axs[0].legend(frameon=False)
    axs[1].axhline(1, color=INK, lw=0.8)
    axs[1].set(title="Normalised orders", xlabel=WAVELENGTH, ylabel="Flux",
               ylim=(0, 1.3))
    _finish(fig)


def merged(wave, flux, error):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(wave, flux, color=INK, lw=0.6, label="Flux")
    ax.plot(wave, error, color=MODEL, lw=0.8, label="Error")
    ax.set(title="Merged spectrum", xlabel=WAVELENGTH, ylabel="Flux",
           ylim=(-0.05, 1.5))
    ax.legend(loc="upper right", frameon=False)
    _finish(fig)
