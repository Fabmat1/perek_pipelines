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
| `--thar-list LIST` | refine against `lovis`, `murphy`, `both`, or paths |
| `--ncpu N` | worker processes (default: every core) |
| `--no-normalize` | skip continuum normalisation |
| `--debug-plots` | diagnostic plots from every step |

## Line lists

Two IRAF `identify` reference sets are bundled; any directory of `identify`
records works.

```
idcomp_2307   53 orders, 1615 lines, 3811-8772 A   taken 2023-07
idcomp_2026   50 orders,  881 lines, 3967-8962 A   taken 2026-08
```

`--idcomp-dir auto` (the default) picks by`DATE-OBS`; 
epoch boundaries are in `IDCOMP_SETS` in `paths.py`. The run
prints the two shifts it measures against the chosen set:

```
- idcomp offset = -26.03 px (residual 0.14 px, 22.6x better than next candidate)
- dispersion shift = -14.4 px (range -17.8..-12.8 over 53 orders, 1 replaced by the trend)
```

Both are ~0 when the set matches the epoch. A first residual near the order
spacing (~15 px), or a ratio near 1, means the identification is unreliable.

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
- `idcomp_2026` starts at 3963 A, losing Ca II K, H8 and H9, and gains one
  order out to 8966 A.
- `--thar-list` buys coverage, not precision; the reported residual and R both
  go up without the solution getting worse.
- Orders that fail to solve are dropped, not interpolated.
- No raw frames exist between 20250903 and 20260826, so the epoch boundary is
  not pinned down.
