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
uv run python template.py /path/to/20250903        # one or more nights
uv run python template.py 20250903 --science e202509030022 --plot
```

A night is a directory of `.fit` frames; the `OBJECT` keyword sorts them into
`zero`, `flat`, `comp` and science, and all four are needed. Take arcs at both
ends of the night. Unusable frames are left out and listed. Frames that already
have output are skipped.

| option | effect |
| --- | --- |
| `-o, --outdir DIR` | output directory (default `done`) |
| `-s, --science NAME` | only frames whose filename contains NAME |
| `--no-normalize` | skip continuum normalisation |
| `--orders-ascii` | also write one ASCII file per order |
| `--plot` | show each merged spectrum |
| `--debug-plots` | show plots of every reduction step |
| `--ncpu N` | worker processes (default: every core) |
| `-q, --quiet` | less output |

## Output

- `<frame>_<object>.fits`, `.dat`: merged, normalised spectrum (wavelength,
  flux, error, resolution, water transmission).
- `orders/<frame>_<object>.fits`: one extension `ORDER_NN` per order, with
  `WAVE`, `FLUX`, `ERROR`, `RES` and `WATER`. NN is the physical order number. The
  orders are flat-fielded but not normalised or rebinned.

```python
with fits.open(path) as f:
    halpha = f["ORDER_54"].data
```

Wavelengths are in air, in Angstrom, and barycentric if `BARYAPPL` is true.

| keyword | meaning |
| --- | --- |
| `BJD` | barycentric JD (TDB) of mid-exposure |
| `BARYCORR` | barycentric correction, km/s |
| `ARCDRIFT` | arc drift applied, km/s |
| `O2SHIFT`, `O2ERR` | O2 zero-point error removed and its uncertainty, km/s |
| `O2BANDS` | number of O2 measurements used |
| `H2OCOL`, `H2OBANDS` | water in the line of sight (mm), number of bands used |
| `H2OSHIFT` | velocity of the water lines, km/s; a check, not applied |
| `WAVERMS`, `WAVENLIN` | arc line residual (km/s) and number of lines, per order |
| `WAVEPRED` | order solution predicted from its neighbours |

## Wavelength calibration

One smooth surface is fitted to the ThAr lines of all orders, and follows the
arcs through the night. The remaining zero-point error is measured from the
telluric O2 A and B bands of each spectrum and removed; faint spectra get the
typical offset instead.

The run stops if the order numbers are ambiguous. `arc_seed.json` is the
starting point for every night.

## Telluric water lines

The flux is not corrected. `WATER` is the transmission of the water lines at
the resolution of each pixel, so flux and error divided by it are free of them:

```python
flux = data["FLUX"] / data["WATER"]
```

`WATER` is NaN where less than 20% of the light gets through, and 1 everywhere
if the water could not be measured (`H2OBANDS` = 0). O2 lines are not included.
The model comes from Moehler et al. (2014, A&A 568, A9).

## Notes

- `GAIN` and `READNOIS` in the raw headers are wrong; both are measured from
  the flats and biases.
- Scattered light is subtracted, sky is not.
- Saturated pixels and bad detector columns are left out.
- Cosmic-ray hits are repaired from the order profile, or left out if they
  cover most of it. Emission lines are kept, including those of the sky.

## Tests

```
pytest tests/
```
