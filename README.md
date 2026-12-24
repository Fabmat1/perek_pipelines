# Perek echelle reduction pipeline

Data reduction for echelle spectra from the Perek 2m telescope.

## Install

```
git clone <repository-url>
cd perek_pipelines
uv sync
```

Without uv:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows use `.venv\Scripts\pip` and `.venv\Scripts\python`.

## Run

```
uv run python template.py                          # bundled example night
uv run python template.py /path/to/20250903        # one night
uv run python template.py 20250903 --science e202509030022 --plot
```

Input is a directory of `.fit` frames; the `OBJECT` keyword sorts them into
`zero`, `flat`, `comp` and science. Output goes to `done/` as FITS tables and
text (`wavelength  flux  error  resolution`).

`uv run python template.py --help` lists all options:

| option | effect |
| --- | --- |
| `-o, --outdir DIR` | where to write (default `done`) |
| `-s, --science NAME` | only frames whose filename contains NAME |
| `--idcomp-dir DIR` | line-list set; `auto` picks it by date |
| `--idcomp-offset PX` | force the cross-dispersion shift |
| `--frame-for-slice` | `auto`, `flat`, `science`, or a FITS path |
| `--trace-stack N` | frames stacked to trace on (default 4) |
| `--arc-method` | `global` (default) or `per-order` |
| `--thar-list LIST` | ThAr catalogue: `lovis`, `murphy`, `both`, or paths (default: `thar_atlas.csv`) |
| `--ncpu N` | worker processes (default: every core) |
| `--no-normalize` | skip continuum normalisation in the merged spectrum |
| `--no-orders` | do not write the per-order FITS files |
| `--debug-plots` | diagnostic plots from every step |

## Per-order output

Each frame also writes `orders_<frame>_<object>/order_mNN.fit`, one table per
order with `WAVE`, `FLUX`, `ERROR` and `RES`. NN is the physical order number,
so it means the same order on every night. Pixels are the detector's own: no
rebinning, no continuum fit, no scaling between orders; 40 pixels are cut at
each end, where the flat fails. `FLUX` is divided by
the flat and by the modelled residual blaze (`BLAZECOR`).

| keyword | meaning |
| --- | --- |
| `BARYAPPL`, `BARYCORR` | barycentric correction applied; its value in km/s |
| `ARCDRIFT` | arc zero-point drift applied, km/s |
| `ARCINTER` | drift interpolated between two or more arc blocks |
| `WAVERMS`, `WAVENLIN` | arc line residual in km/s, and number of lines |
| `WAVEPRED` | solution predicted from the neighbouring orders |

`--no-orders` turns this off; `--no-fits --no-ascii` writes only this.

## Order tracing

The orders are traced on a few bright frames plus the flat, then one smooth
surface `y(x, order)` is fitted to the light of all of them. It fills gaps and
adds the faint blue orders for as long as there is light along the predicted
trace.

## Wavelength calibration

All orders are solved together: one smooth surface `m*lambda(x, m)` is fitted
to ~1400 ThAr lines. A reference line set only provides the starting point.
The order numbers and the shift against it are found by counting matching
lines, so any set works for any year. Check these two lines of the output:

```
- arc: 1380 lines in orders m = 36-93, scatter 0.129 km/s, shift -4.0 px against the seed
  80% of the strong lines match the catalogue, 12% for the next best numbering
```

The run stops with an error if the numbering is ambiguous or less than 30%
match. `--arc-method per-order` fits a cubic to every order alone, as before;
only there does it matter that the set matches the epoch.

`thar_atlas.csv` holds 15688 Th and Ar lines with intensities, 3700-10690 A:
Lovis & Pepe (2007), completed with Redman et al. (2014, Th) and NIST ASD (Ar).
Those two supply the red and the brightest lines, which Lovis & Pepe lack.
Lines are picked from it for every arc:

- lines that a neighbour shifts by more than 3% of the line width, at the width
  measured in that part of the spectrum, are not used;
- arc peaks on or next to saturated pixels are not used (bright argon lines
  bleed through up to 14 orders);
- fainter lines get less weight, since weak unlisted neighbours pull them more.

Two IRAF `identify` reference sets are bundled; any directory of `identify`
records works.

```
idcomp_2307   53 orders, 1569 lines, 3819-8709 A   for 2020 to 2025-11-12
idcomp_2026   54 orders,  925 lines, 3827-8962 A   for 2026-08-26 onwards
```

The spectrograph changed between those two dates (orders moved ~10 px in both
directions). `--idcomp-dir auto` picks by `DATE-OBS`, see `IDCOMP_SETS` in
`paths.py`.

## Optional: faster resampling

```
uv run python -m numpy.f2py -c -m pyresample_spectres resample_spectres.f90
```

Needs `gfortran`; picked up automatically once built, ~10x faster than
`spectres`. `template.py` reports the backend in use.

## Tests

```
pytest tests/          # or: python tests/test_pipeline.py
```

## Notes

- **`GAIN` and `READNOIS` in the FITS header are wrong.** They read 2 e-/ADU
  and 10 e- on every frame of every night. Measured on 20250903 and 20260829:
  gain **1.40 e-/ADU** (1.36-1.43, photon transfer on flat pairs), read noise
  **2.1 ADU = 3.0 e-** (bias pair). `measure_detector_noise` measures both
  from the night's own calibration frames and falls back to the header only if
  there are fewer than four flats or four biases; it prints what it used.
  Header values understate the photon sigma by 1.2 and overstate the
  read-noise floor 2.4x.
- The `error` column is the propagated photon error divided by the same
  continuum as the flux, so it scales as sqrt(flux). `estimate_noise` is only
  the fallback.
- Sky is not subtracted. In the faintest blue orders it fills in absorption
  lines below a few tens of counts.
- The flat divides pixel by pixel where it is bright enough to measure a pixel
  response and smoothed where it is not; the weight is set per order by
  `_pattern_and_noise` and reaches 0 below ~4800 A.
- Both ends of every order are cut 1.5 A. The red end keeps a -2 to -4% tail
  out to ~4 A that this does not reach; it is the residual order-join step.
- Detector columns 556, 571 and 1842 lose charge and leave one-pixel dips in
  faint spectra. They are detected per exposure and left out.
- Arc lines are 3-4 px wide in most orders but 6-9 px below ~4000 A, so the
  resolution drops there.
- The line scatter of 0.10-0.17 km/s is not noise: the same lines are off by
  the same amount on every night (blends).
- The wavelength zero point follows the arcs: it is interpolated in time
  between arc blocks, and held constant outside them. It drifts by up to
  0.7 km/s a night, so take arcs at both ends of the night.
