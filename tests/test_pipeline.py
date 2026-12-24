"""Regression tests for the reduction pipeline."""
import os
import sys
import tempfile

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cosmics import find_cosmics
from continuum import edge_keep, fit_continuum, poly_normalization
from detector import GAIN, READ_NOISE, measure_detector_noise
from echelle_reduction import order_outputs
from frames import (clean_biases, cross_profile, displaced, load_night,
                    profile_shift, FLAT_OFFSET)
from identify_orders import find_orders, select_trace_frames, trace_images
from merge import _bin_edges, merge_resolution, rebin
from orders import FIXED_PATTERN, SpectralOrder, flat_field, pixel_response
import tools
from template import output_stem
from scattered import remove_background
from blaze_model import blazes_for_orders, residual_continuum


def _normalise(wl, flx, windows, neighbours=()):
    """Normalised flux, kept pixels and errors of an order with neighbours."""
    orders = sorted([(wl, flx)] + list(neighbours), key=lambda o: o[0][0])
    k = [o[0] is wl for o in orders].index(True)
    errs = [np.full(len(w), 1.0) for w, _ in orders]
    norm, keep = poly_normalization(
        [w for w, _ in orders], [f for _, f in orders], errs=errs,
        ignore_windows=windows)
    return norm[k], keep[k], errs[k]


def _fake_order(npix=64, ncol=200, centre=40.0, width=4.0):
    """A SpectralOrder with a flat trace, enough to extract along."""
    o = SpectralOrder(1)
    o.solution = [0.0, 0.0, 0.0, centre]          # cubic -> constant row
    o.pixel_x = np.arange(ncol, dtype=float)
    o.order_width = np.full(ncol, width)
    return o


def test_ignore_window_at_order_end_keeps_pixels_without_a_neighbour():
    """The O2 A-band case:"""
    wl = np.linspace(7505.0, 7631.0, 2000)
    flx = np.ones_like(wl) * 100.0
    flx[wl > 7590] *= 0.3                       # deep telluric absorption

    _, keep, _ = _normalise(wl, flx, [(7590.0, 7660.0)])

    # everything except the reddest `edge_width`, which is cut on purpose
    tail = (wl > 7598.0) & (wl < wl.max() - 1.5)
    assert keep[tail].all(), (
        "pixels past the start of the ignore window were dropped even though "
        "no neighbouring order covers them: lost %.1f A"
        % (wl[tail & ~keep].max() - wl[tail & ~keep].min()))
    assert not keep[-1], "the deliberate red-edge cut went missing"


def test_ignore_window_at_order_end_drops_pixels_when_a_neighbour_covers_them():
    """Where an adjacent order did measure those wavelengths, the extrapolated
    continuum is still discarded in its favour -- that was the point of the
    check and it has to keep working."""
    wl = np.linspace(7505.0, 7631.0, 2000)
    flx = np.ones_like(wl) * 100.0
    flx[wl > 7590] *= 0.3

    neighbour_wl = np.linspace(7560.0, 7700.0, 2000)
    neighbour_flx = np.ones_like(neighbour_wl) * 100.0

    _, keep, _ = _normalise(wl, flx, [(7590.0, 7660.0)],
                            neighbours=[(neighbour_wl, neighbour_flx)])

    assert not keep[wl > 7600.0].any(), \
        "a covered, extrapolated tail should be left to the neighbouring order"


def test_interior_ignore_window_never_drops_anything():
    """H-alpha sits in an ignore window in the middle of its order."""
    wl = np.linspace(6532.0, 6642.0, 2000)
    flx = np.ones_like(wl) * 100.0
    flx[(wl > 6555) & (wl < 6570)] *= 0.4

    _, keep, _ = _normalise(wl, flx, [(6540.0, 6590.0)])

    halpha = (wl > 6540.0) & (wl < 6590.0)
    assert keep[halpha].all(), "H-alpha was deleted from its own order"


def test_an_ignore_window_covering_a_whole_order_drops_it_instead_of_crashing():
    wl = np.linspace(3876.0, 3941.0, 2000)
    flx = np.ones_like(wl) * 100.0

    _, keep, err = _normalise(wl, flx, [(3860.0, 3960.0)])

    assert not keep.any()
    assert np.isfinite(err).all()


def test_extracted_variance_matches_analytic_sum_of_squared_weights():
    gain, read_noise = 2.0, 10.0
    ny, nx = 80, 50
    rng = np.random.default_rng(0)
    bias = np.full((ny, nx), 110.0)
    raw = bias + rng.uniform(50.0, 5000.0, size=(ny, nx))

    o = _fake_order(ncol=nx)
    var = o.extract_variance(raw - bias, gain, read_noise)

    columns, y_pixels, weights = o.aperture(ny, nx)
    counts = raw[y_pixels, columns[:, None]] - bias[y_pixels, columns[:, None]]
    expected = np.einsum(
        "ij,ij->i",
        np.maximum(counts, 0.0) / gain + (read_noise / gain) ** 2,
        np.square(weights))

    assert np.allclose(var, expected)


def test_extraction_weights_sum_to_one_so_variance_needs_sum_of_squares():
    """The extracted value is a weighted mean, not a sum."""
    ny, nx = 80, 20
    o = _fake_order(ncol=nx)
    _, _, weights = o.aperture(ny, nx)

    assert np.allclose(weights.sum(axis=1), 1.0)
    sumw2 = np.square(weights).sum(axis=1)
    assert (sumw2 < 0.5).all(), \
        "sum(w^2) should be well below 1 for a multi-pixel aperture"


def test_variance_uses_gain_and_read_noise():
    """Doubling the gain halves the photon term; the read-noise floor is set by
    read_noise/gain in ADU."""
    ny, nx = 60, 10
    bright = np.full((ny, nx), 10000.0)
    o = _fake_order(ncol=nx)

    v1 = o.extract_variance(bright, 1.0, 0.0).copy()
    v2 = o.extract_variance(bright, 2.0, 0.0).copy()
    assert np.allclose(v2, v1 / 2.0)

    dark = np.zeros((ny, nx))
    floor = o.extract_variance(dark, 2.0, 10.0)
    _, _, weights = o.aperture(ny, nx)
    assert np.allclose(floor, (10.0 / 2.0) ** 2 * np.square(weights).sum(axis=1))


def test_variance_never_negative_below_bias():
    ny, nx = 60, 10
    bias = np.full((ny, nx), 110.0)
    below = np.full((ny, nx), 50.0)          # reads under bias
    o = _fake_order(ncol=nx)
    var = o.extract_variance(below - bias, 2.0, 10.0)
    assert (var > 0).all() and np.isfinite(var).all()


def test_parallel_map_keeps_the_order_and_needs_no_pool_for_one_worker():
    ncpu = tools.get_ncpu()
    try:
        tools.set_ncpu(2)
        assert tools.parallel_map(abs, range(-9, 0)) == list(range(9, 0, -1))
        tools.set_ncpu(1)
        # a lambda cannot be sent to another process
        assert tools.parallel_map(lambda x: x + 1, [1, 2]) == [2, 3]
        assert tools._POOL is None
    finally:
        tools.set_ncpu(ncpu)


def _crowded_order(wl, slope=0.2, share=1.2, seed=2):
    """Continuum, and flux with lines on most pixels like a K giant's."""
    x = np.linspace(-1, 1, len(wl))
    cont = 100 * np.exp(slope * x - 0.1 * x ** 2)
    rng = np.random.default_rng(seed)
    depth = np.convolve(rng.exponential(1.0, len(wl))
                        * (rng.random(len(wl)) < 0.12),
                        np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2), "same")
    return cont, cont * np.exp(-share * depth)


def test_continuum_runs_along_the_top_of_crowded_lines_at_any_noise():
    wl = np.linspace(4400.0, 4465.0, 2000)
    x = np.linspace(-1, 1, len(wl))
    for seed in range(4):
        cont, flux = _crowded_order(wl, seed=seed)
        assert np.median(flux / cont) < 0.85
        for sigma in (1.0, 5.0, 10.0, 20.0):
            noisy = flux + np.random.default_rng(seed).normal(0, sigma,
                                                              len(wl))
            coef = fit_continuum(x, noisy, np.full(len(wl), sigma))[:-1]
            fit = np.exp(np.polynomial.legendre.legval(x, coef))
            assert np.abs(np.median(fit / cont) - 1) < 0.08, (seed, sigma)


def test_continuum_of_a_line_free_order_is_its_mean():
    x = np.linspace(-1, 1, 2000)
    flux = 100 + np.random.default_rng(3).normal(0, 3, len(x))
    flux[[300, 301, 1500]] = 5000                                 # cosmics
    coef = fit_continuum(x, flux, np.full(len(x), 3.0))[:-1]
    fit = np.exp(np.polynomial.legendre.legval(x, coef))
    assert np.abs(fit / 100 - 1).max() < 0.01


def test_photon_noise_does_not_pull_the_continuum_down():
    waves = [np.linspace(a, a + 90, 2000) for a in 5000 + 70.0 * np.arange(6)]
    rng = np.random.default_rng(5)
    fluxes = [rng.poisson(12, 2000) + rng.normal(0, 2, 2000) for _ in waves]
    errs = [np.sqrt(np.maximum(f, 0) + 4) for f in fluxes]
    norm, keep = poly_normalization(waves, fluxes, errs=errs)
    for n, k in zip(norm, keep):
        assert abs(np.mean(n[k]) - 1) < 0.03


def test_a_deep_band_beside_an_ignore_window_does_not_bend_the_continuum():
    """The G band of cool stars, next to the H-gamma window."""
    waves = [np.linspace(a, a + 68, 2000) for a in 4100 + 51.0 * np.arange(9)]
    pairs = [_crowded_order(w, seed=k) for k, w in enumerate(waves)]
    fluxes = [f.copy() for _, f in pairs]
    k = 4                                                   # 4304-4372 A
    fluxes[k][waves[k] < 4314] *= 0.4
    norm, keep = poly_normalization(
        waves, fluxes, errs=[np.full(2000, 2.0) for _ in waves],
        ignore_windows=[(4320, 4355)])
    used = pairs[k][0] * norm[k] / fluxes[k]
    assert np.abs(used[keep[k]] - 1).max() < 0.12


def test_normalize_marks_a_zero_continuum_instead_of_dividing_by_it():
    wl = np.linspace(4000.0, 4100.0, 500)
    flx = np.zeros_like(wl)
    norm, keep, _ = _normalise(wl, flx, [])
    assert not np.isnan(norm[keep]).any(), \
        "pixels kept for the merge must have a usable normalisation"


def test_edge_keep_cuts_both_ends():
    wl = np.linspace(5000.0, 5100.0, 1000)
    flx = np.ones_like(wl)
    keep = edge_keep(wl, flx, width=1.5, blue_width=1.5)
    assert not keep[0] and not keep[-1]
    assert wl[keep].max() < wl.max() - 1.4
    assert wl[keep].min() > wl.min() + 1.4


def test_edge_keep_blue_width_zero_leaves_the_blue_end_alone():
    wl = np.linspace(5000.0, 5100.0, 1000)
    flx = np.ones_like(wl)
    keep = edge_keep(wl, flx, width=1.5, blue_width=0.0)
    assert keep[0] and not keep[-1]


def test_output_stem_strips_glob_characters_from_the_object_name():
    stem = output_stem("e202608290033.fit", "*_alp_xyz")
    assert "*" not in stem
    assert stem == "e202608290033_alp_xyz"


def test_output_stem_keeps_the_designation_of_a_variable_star():
    assert output_stem("e202608270038.fit", "V*_AB_Xyz") == "e202608270038_V_AB_Xyz"


def test_output_stem_leaves_ordinary_names_alone():
    assert output_stem("e202409010033.fit", "BD+00_0000") == "e202409010033_BD+00_0000"


def test_output_stem_only_drops_the_trailing_extension():
    # ".fit" also appears inside the name here
    assert output_stem("fit.fit", "XY_1") == "fit_XY_1"


def _order_block(n=2048, nm=50):
    """Orders that follow the grating relation exactly."""
    out = []
    x = np.linspace(-1, 1, n)
    for i, m in enumerate(range(40, 40 + nm)):
        o = SpectralOrder(i + 1)
        o.order_number = m
        o.wl = (355900.0 - 2600.0 * x - 90.0 * x ** 2 + 0.5 * (m - 65) * x) / m
        o.wl_night = o.wl
        o.science = np.full(n, 2.0)
        o.science_err = np.full(n, 0.2)
        o.flat = np.full(n, 100.0)
        o.cal_pix = np.linspace(10, n - 10, 20)
        o.cal_wl = np.interp(o.cal_pix, np.arange(n) + 1.0, o.wl)
        o.cal_wl_fwhm = o.cal_wl / 30000.0
        out.append(o)
    return out


def test_order_outputs_keep_native_pixels_and_do_not_flat_field_twice():
    o = _order_block()
    out = order_outputs(o, margin=2, blaze_correct=False, max_wl=1e5)
    assert len(out) == len(o)
    by_id = {d["id"]: d for d in out}
    d = by_id[10]
    assert d["m"] == 49
    assert np.allclose(d["wl"], np.sort(o[9].wl[2:-2]))
    assert np.allclose(d["flux"], 2.0) and np.allclose(d["error"], 0.2)
    assert np.allclose(d["res"], 30000.0)
    assert d["fit_rms"] < 1e-6 and d["n_lines"] == 20


def test_order_outputs_divide_flux_and_error_by_the_blaze():
    from unittest.mock import patch

    def fake(wls, flats, ids=None):
        assert [len(w) for w in wls] == [len(f) for f in flats]
        return [np.full(len(w), 0.5) for w in wls], ids

    with patch("echelle_reduction.blazes_for_orders", fake):
        d = order_outputs(_order_block(), max_wl=1e5)[0]
    assert np.allclose(d["flux"], 4.0) and np.allclose(d["error"], 0.4)
    assert d["blaze_correct"]


def test_order_outputs_apply_the_barycentric_shift():
    from echelle_reduction import wlshift

    o = _order_block()
    a = order_outputs(o, blaze_correct=False, max_wl=1e5)[0]
    b = order_outputs(o, blaze_correct=False, max_wl=1e5, vel_corr=30.0)[0]
    assert np.allclose(b["wl"], wlshift(a["wl"], 30.0))
    assert np.allclose(b["wl"] / a["wl"], 1 + 30.0 / 299792.458, atol=1e-12,
                       rtol=0)


def test_order_files_hold_every_order_in_fits_and_ascii():
    from astropy.io import fits
    from template import order_tables, write_orders_ascii, write_orders_fits

    orders = _order_block()
    s = {"orders": orders, "barycorr": 20.0,
         "bjd": 2460000.5, "drift": 0.1, "arcs_interpolated": False,
         "o2_shift": -0.2, "o2_err": 0.1, "o2_bands": 0,
         "h2o_column": np.nan, "h2o_shift": np.nan, "h2o_bands": 0}
    tables = order_tables(s)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.fits")
        write_orders_fits(path, tables, s, fits.Header({"OBJECT": "x"}))
        write_orders_ascii(os.path.join(tmp, "a"), tables)
        assert sorted(os.listdir(tmp)) == ["a", "a.fits"]
        assert len(os.listdir(os.path.join(tmp, "a"))) == len(tables)
        with fits.open(path) as hdul:
            assert hdul[0].header["BARYCORR"] == 20.0
            assert len(hdul) == hdul[0].header["NORDERS"] + 1 == len(tables) + 1
            for d in tables:
                hdu = hdul["ORDER_%02d" % d["m"]]
                assert hdu.header["ORDER"] == d["m"]
                assert np.array_equal(hdu.data["WAVE"], d["wl"])
                assert np.all(hdu.data["WATER"] == 1)
                text = np.loadtxt(os.path.join(tmp, "a",
                                               "order_m%02d.dat" % d["m"]))
                assert np.allclose(text[:, 0], d["wl"], atol=1e-6)
                assert np.allclose(text[:, 1:3].T, [d["flux"], d["error"]])


def test_bad_columns_are_found_but_lines_are_not():
    from merge import bad_columns
    rng = np.random.default_rng(3)
    x = np.arange(2000)
    flux = 1000 + rng.normal(0, 10, (30, 2000))
    error = np.full(flux.shape, 10.0)
    flux[5:12, 556] -= 150                      # trap, several orders
    flux[20, 900] = 0                           # one order only
    for i in (3, 4, 5):                         # real lines, same column
        flux[i] -= 800 * np.exp(-0.5 * ((x - 1300) / 1.5) ** 2)
    assert bad_columns(flux, error).tolist() == [556]


# --- global arc solution ----------------------------------------------------

def _moved_arc(shift=0.0, tilt=0.0, row_shift=0.0, scale=1.0, seed=0):
    """Extracted orders holding catalogue lines, moved against `_arc_seed`."""
    from arc_solution import FWHM
    rng = np.random.default_rng(seed)
    cat = np.sort(np.random.default_rng(5).uniform(3800, 9000, 3500))
    n = 2048
    pix = np.arange(n) + 1.0
    spectra, rows, truth = [], [], []
    for m in range(45, 90):
        u = 2 * (m - 45) / 44 - 1
        wl = _arc_wave(pix - shift - tilt * u, m)
        y = rng.normal(0, 2.0, n)
        for w in cat[(cat > wl.min()) & (cat < wl.max())]:
            c = np.interp(w, wl[::-1], pix[::-1])
            y += scale * 10 ** rng.uniform(1.5, 4) * np.exp(
                -0.5 * ((pix - c) / (4.0 / FWHM)) ** 2)
        spectra.append(y)
        rows.append(_arc_row(m) + row_shift)
        truth.append(wl)
    return spectra, np.array(rows), truth, cat


def _arc_wave(x, m):
    v = (x - 1024.5) / 1024
    return (355900.0 - 2600.0 * v - 90.0 * v ** 2 + 0.5 * (m - 65) * v) / m


def _arc_row(m):
    return 1600.0 - 12.0 * (m - 45) - 0.1 * (m - 45) ** 2


def _arc_seed():
    from arc_solution import DEGREE, Seed, Surface
    m, x = np.meshgrid(np.arange(45.0, 90), np.linspace(60, 1980, 15))
    surface = Surface(2048, (45, 89), DEGREE).fit(
        x.ravel(), m.ravel(), _arc_wave(x, m).ravel())
    rows = _arc_row(np.arange(45.0, 90))
    return Seed(surface, np.polyfit(rows - rows.mean(), np.arange(45, 90), 4),
                rows.mean())


def _arc_error(solution, truth):
    pix = np.arange(2048) + 1.0
    return max(np.max(np.abs(solution["surface"](pix, m) - wl) / wl)
               for m, wl in zip(range(45, 90), truth)) * 299792.458


def test_global_arc_solution_follows_a_moved_spectrograph():
    from arc_solution import solve_arc
    seed = _arc_seed()
    for shift, tilt, dy in ((0, 0, 0), (17.3, 2.5, -30), (-21.0, -3.0, 26)):
        spectra, rows, truth, cat = _moved_arc(shift, tilt, dy)
        sol = solve_arc(spectra, rows, seed, cat)
        assert np.array_equal(sol["m"], np.arange(45, 90))
        assert _arc_error(sol, truth) < 0.3


def test_global_arc_solution_with_missing_and_false_traces():
    from arc_solution import solve_arc
    spectra, rows, truth, cat = _moved_arc(5.0, 1.0, 8.0)
    m = np.arange(45, 90).astype(float)
    keep = np.setdiff1d(np.arange(45), [3, 4, 17, 30, 44])
    spectra = [spectra[i] for i in keep] + [0.5 * (spectra[20] + spectra[21])]
    rows = np.append(rows[keep], 0.5 * (rows[20] + rows[21]))
    sol = solve_arc(spectra, rows, _arc_seed(), cat)
    assert np.array_equal(sol["m"][:-1], m[keep])
    assert np.isnan(sol["m"][-1])
    assert _arc_error(sol, truth) < 0.3


def test_global_arc_solution_refuses_noise():
    import pytest
    from arc_solution import solve_arc
    rng = np.random.default_rng(2)
    _, rows, _, cat = _moved_arc()
    with pytest.raises(ValueError):
        solve_arc([rng.normal(0, 2, 2048) for _ in rows], rows, _arc_seed(),
                  cat)


def test_bundled_seed_describes_an_echelle():
    from arc_solution import load_seed
    from paths import ARC_SEED
    seed = load_seed(ARC_SEED)
    x = np.arange(2048) + 1.0
    for m in range(40, 94):
        wave = seed.surface(x, m)
        assert (np.diff(wave) < 0).all(), m
        assert abs(m * wave[1024] - 355800) < 500, m
    order = seed.order_at(np.arange(780, 1600))
    assert (np.abs(np.diff(order)) > 0).all()
    assert min(order) < 45 and max(order) > 85


def test_merged_resolution_averages_the_orders_that_overlap():
    orders = _order_block()[:3]
    for o, res in zip(orders, (20000.0, 30000.0, 40000.0)):
        o.cal_wl_fwhm = o.cal_wl / res
    out = merge_resolution(np.linspace(orders[2].wl.min(), orders[0].wl.max(),
                                       5000), orders)
    assert np.isclose(out[0], 40000) and np.isclose(out[-1], 20000)
    assert out.min() > 19999 and out.max() < 40001


def test_unblended_lines_depend_on_the_resolution():
    from arc_solution import bright_lines, unblended_lines
    wave = np.array([5000.0, 5000.2, 5010.0, 5020.0, 5020.2])
    intensity = np.array([1000.0, 500.0, 800.0, 1e5, 1.0])
    sharp = unblended_lines(wave, intensity, np.full(5, 0.05), 0.002)
    broad = unblended_lines(wave, intensity, np.full(5, 0.20), 0.006)
    assert sharp.all()
    # a neighbour of 1e-5 does no harm, but is itself lost
    assert broad.tolist() == [False, False, True, True, False]
    assert bright_lines(wave, intensity, nblock=1, nkeep=2).tolist() \
        == [5000.0, 5020.0]


def test_saturated_peaks_are_left_out():
    from arc_solution import measure_order
    x = np.arange(2048)
    y = np.random.default_rng(1).normal(0, 2, 2048)
    for c in range(100, 2000, 100):
        y += 1000 * np.exp(-0.5 * ((x - c) / 1.6) ** 2)
    bad = np.zeros(2048, bool)
    bad[490:511] = True
    centres = measure_order(y, saturated=bad)[:, 0] - 1
    assert len(centres) == 18
    assert np.abs(centres - 500).min() > 50


def test_bundled_atlas_holds_the_brightest_lines():
    import pandas as pd
    from paths import THAR_ATLAS
    atlas = pd.read_csv(THAR_ATLAS)
    wave = atlas["wave_air"].to_numpy()
    assert (np.diff(wave) >= 0).all()
    for line in (4426.001, 4806.020, 5587.026, 6416.307, 6965.431, 8264.522):
        near = np.abs(wave - line) < 0.003
        assert atlas["intensity"][near].max() > 1e5, line


# --- trace surface ---------------------------------------------------------

def _trace_row(x, k):
    u = (x - 1024) / 1024
    return 200 + 16 * k + 0.12 * k ** 2 - (30 + 0.2 * k) * u ** 2 + 6 * u


def _trace_frame(brightness, npix=2048, seed=4):
    rng = np.random.default_rng(seed)
    rows, x = np.arange(1000)[:, None], np.arange(npix)
    frame = rng.normal(100, 2, (1000, npix))
    for k, amp in enumerate(brightness):
        frame += amp * np.exp(-0.5 * ((rows - _trace_row(x, k)) / 1.7) ** 2)
    return frame


def _trace(k, offset=0.0, columns=(5, 2040)):
    x = np.linspace(*columns, 100)
    return x, _trace_row(x, k) + offset, np.full(100, 4.0)


def test_find_orders_follows_curved_orders():
    frame = _trace_frame([200.0] * 26)
    frame += np.random.default_rng(3).normal(100, 1, frame.shape)
    out = find_orders(frame)
    assert len(out) == 26
    x = np.arange(20, 2030)
    for k, o in enumerate(out):
        assert np.abs(o.evaluate(x) - _trace_row(x, k)).max() < 0.3, k
        assert np.abs(o.order_width - 4.0).max() < 0.6, k


def test_trace_surface_fills_gaps_and_finds_faint_orders():
    from trace_surface import regular_orders
    # 32 orders with light; the last ones are faint and were not traced
    frame = _trace_frame([300.0] * 26 + [40, 30, 20, 15, 10, 8])
    found = [k for k in range(2, 27) if k not in (7, 15, 16)]
    orders = [_trace(k) for k in found]
    orders.append(_trace(10.5))               # between two orders
    orders[5] = _trace(found[5], columns=(5, 600))
    out = regular_orders(orders, frame)
    assert len(out) == 32
    x = np.arange(20, 2030)
    for k, o in enumerate(out):
        assert np.abs(np.polyval(o.solution, x)
                      - _trace_row(x, k)).max() < 0.3, k


def test_trace_surface_stops_where_the_light_does():
    from trace_surface import regular_orders
    frame = _trace_frame([0, 0, 0] + [200.0] * 22 + [0, 0, 0])
    out = regular_orders([_trace(k) for k in range(3, 25)], frame)
    assert len(out) == 22


def test_arc_drift_recovers_a_known_shift_and_its_sign():
    from calibrate import measure_arc_drift, drift_velocity

    ny, nx = 400, 2048
    rng = np.random.default_rng(1)
    pix = np.arange(nx, dtype=float)
    orders = _order_block()[:12]
    lines = [np.sort(rng.uniform(40, nx - 40, 40)) for _ in orders]

    def frame(shift):
        img = np.zeros((ny, nx))
        for k, o in enumerate(orders):
            spec = sum(5000 * np.exp(-0.5 * ((pix - c - shift) / 1.5) ** 2)
                       for c in lines[k])
            y0 = 30 * (k + 1)
            for y in range(y0 - 4, y0 + 5):
                img[y] += spec * np.exp(-0.5 * ((y - y0) / 1.5) ** 2)
        return img

    for k, o in enumerate(orders):
        o.solution = np.array([0.0, 0.0, 0.0, 30.0 * (k + 1)])
        o.pixel_x, o.order_width = np.arange(nx), np.full(nx, 3.5)

    base, late = frame(0.0), frame(0.3)
    times = [60000.0, 60000.001, 60000.4, 60000.401]
    drift = measure_arc_drift(orders, [base, base, late, late], times,
                              base)
    mjd = drift[0]
    v = [np.median([drift_velocity(drift, t, o.wl) for o in orders])
         for t in mjd]
    # the same wavelength lands 0.3 px further on
    kms = np.median([np.median(np.gradient(o.wl) / o.wl) for o in orders]) \
        * 299792.458
    assert len(mjd) == 2
    assert abs(v[0]) < 0.01
    assert abs(v[1] + 0.3 * kms) < 0.02
    assert measure_arc_drift(orders, [base, late], times[:2], base) is None
    # a block that no surface describes keeps only its median shift
    coef = measure_arc_drift(orders, [base, base, late, late], times,
                             base, max_scatter=-1)[1]
    assert abs(coef[1, 0] - 0.3) < 0.02 and (coef[:, 1:] == 0).all()


def test_drift_surface_follows_the_detector_and_the_time():
    from calibrate import _drift_basis, _fit_drift, drift_velocity
    rng = np.random.default_rng(4)
    pix = np.tile([256.0, 768.0, 1280.0, 1792.0], 50)
    wave = np.repeat(np.geomspace(3900, 9000, 50), 4)
    true = np.array([0.2, -0.1, 0.05, 0.03, 0.08, -0.04])
    v = _drift_basis(pix, wave, 2048) @ true + rng.normal(0, 0.02, 200)
    v[::17] += 2.0
    v[5] = np.nan
    err = np.full(200, 0.02)
    v[180:] += rng.normal(0, 0.5, 20)
    err[180:] = 0.5
    coef, scatter = _fit_drift(pix, wave, v, err, 2048)
    assert np.abs(coef - true).max() < 0.02 and scatter < 0.04
    drift = (np.array([1.0, 2.0]), np.array([np.zeros(6), coef]))
    wl = np.linspace(6000, 6100, 2048)
    late = drift_velocity(drift, 5.0, wl)
    assert np.allclose(drift_velocity(drift, 1.5, wl), 0.5 * late)
    assert np.ptp(late) > 0.05
    few, _ = _fit_drift(pix[:20], wave[:20], v[:20], err[:20], 2048)
    assert (few[1:] == 0).all()


_IDCOMP_RECORD = """begin\tidentify tzc01 - Ap 1
\taplow\t%(lo).2f
\taphigh\t%(hi).2f
\tfeatures\t%(n)d
%(rows)s\tfunction chebyshev
\torder 4
"""


# --------------------------------------------------------------------------

def _blaze_orders(nord=8, npix=600):
    """Orders on the grating invariant, with bright flats."""
    wls, flats, sci, ids = [], [], [], []
    for k in range(nord):
        m = 40 - k
        centre = 355800.0 / m
        wls.append(np.linspace(centre * 0.994, centre * 1.006, npix))
        flats.append(np.full(npix, 500.0))
        sci.append(np.full(npix, 100.0))
        ids.append(k + 1)
    return wls, flats, sci, ids


def test_residual_continuum_is_supplied_for_bright_flat_orders():
    wls, flats, sci, ids = _blaze_orders()
    out, applied = blazes_for_orders(wls, flats, ids=ids)
    assert applied
    for b in out:
        if b is None:
            continue
        good = b[np.isfinite(b)]
        # a bright flat records the blaze, so only the mismatch is left
        assert 0.5 < good.min() and good.max() < 1.5


def test_faint_flat_orders_get_the_whole_blaze():
    wls, flats, _, ids = _blaze_orders()
    x = 355800.0 / 93 * np.linspace(0.994, 1.006, 600)
    out, _ = blazes_for_orders(wls + [x], flats + [np.full(600, 1.0)],
                               ids=ids + [99])
    assert np.nanmin(out[-1]) < 0.7


def test_residual_false_restores_the_old_faint_flat_only_behaviour():
    wls, flats, sci, ids = _blaze_orders()
    _, applied = blazes_for_orders(wls, flats, ids=ids, residual=False)
    assert applied == []


def test_residual_continuum_declines_across_the_order():
    wls, _, _, _ = _blaze_orders(nord=1)
    c = residual_continuum(wls[0], 40, 355800.0)
    assert c is not None
    good = c[np.isfinite(c)]
    assert good[0] > good[-1]


def test_residual_continuum_is_not_extrapolated_past_the_measured_phases():
    wl = np.linspace(9200.0, 9300.0, 600)      # X ~ +1.4, off the end
    assert residual_continuum(wl, 40, 355800.0) is None

    # an order straddling the edge keeps only the measured part
    centre = 355800.0 / 40
    straddle = np.linspace(centre * 0.980, centre * 1.020, 600)
    c = residual_continuum(straddle, 40, 355800.0)
    assert c is not None and not np.isfinite(c).all()


def _main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:
            failed += 1
            print("FAIL %s: %s" % (name, exc))
        else:
            print("ok   %s" % name)
    print("\n%d/%d passed" % (len(tests) - failed, len(tests)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())


def test_rebin_weights_flux_and_variance_by_the_overlap():
    """Flux is sum(a flux), variance is sum(a^2 var), not sum(a var)."""
    rng = np.random.default_rng(3)
    wave_in = np.linspace(5000.0, 5100.0, 2000)
    flux, var = rng.uniform(0.5, 2.0, (2, len(wave_in)))
    for nout in (700, 1300, 5000):
        wave_out = np.linspace(4999.0, 5095.0, nout)
        out, var_out = rebin(wave_out, wave_in, flux, var)
        ein, eout = _bin_edges(wave_in), _bin_edges(wave_out)
        for k in range(0, nout, 97):
            if eout[k] < ein[0]:
                assert out[k] == 0 and np.isinf(var_out[k])
                continue
            a = np.clip(np.minimum(ein[1:], eout[k + 1])
                        - np.maximum(ein[:-1], eout[k]), 0.0, None)
            a = a / a.sum()
            assert np.isclose(out[k], np.sum(a * flux))
            assert np.isclose(var_out[k], np.sum(np.square(a) * var))


def test_measure_detector_noise_recovers_a_known_gain(tmp_path=None):
    """A synthetic photon-transfer pair."""
    gain, read_adu = 1.4, 2.1
    rng = np.random.default_rng(11)
    shape = (400, 400)
    level = np.linspace(200.0, 20000.0, shape[1])[None, :] * np.ones(shape)

    def frame(seed):
        r = np.random.default_rng(seed)
        return (500.0 + r.normal(0.0, read_adu, shape)
                + r.poisson(level * gain) / gain)

    biases = [500.0 + rng.normal(0.0, read_adu, shape) for _ in range(2)]
    flats = [frame(1), frame(2)]

    g, rn = measure_detector_noise(flats, biases)

    assert abs(g - gain) < 0.1 * gain
    assert abs(rn / g - read_adu) < 0.3 * read_adu


def _order_image(shift=0.0, level=20000.0, tilt=0.0, shape=(600, 400)):
    """Curved orders on a dark background, moved by `shift` rows."""
    y, x = np.mgrid[:shape[0], :shape[1]].astype(float)
    row = y - shift - 6 * ((x - 200) / 200) ** 2
    phase = (row + 8) % 16 - 8
    height = level * (0.2 + 0.8 * row / shape[0]) * (1 + tilt * y / shape[0])
    return np.clip(height, 0, None) * np.exp(-0.5 * (phase / 2.0) ** 2)


def _exposure(image, seed, gain=1.4, read_adu=2.1, bias=110.0):
    r = np.random.default_rng(seed)
    return (bias + r.normal(0, read_adu, image.shape)
            + r.poisson(image * gain) / gain)


def test_gain_survives_flats_that_move_between_exposures():
    biases = [_exposure(np.zeros((600, 400)), k) for k in (1, 2)]
    flats = [_exposure(_order_image(d), 10 + k)
             for k, d in enumerate((-0.9, -0.6, -0.4, -0.3))]
    gain, read_noise = measure_detector_noise(flats, biases)
    assert abs(gain - 1.4) < 0.1
    assert abs(read_noise - 1.4 * 2.1) < 0.3


def test_profile_shift_recovers_a_shift_and_its_sign():
    ref = cross_profile(_order_image())
    for d in (-1.6, 0.3, 2.2):
        assert abs(profile_shift(cross_profile(_order_image(d)), ref) - d) < 0.1


def test_displaced_flats_are_flagged_only_if_enough_others_remain():
    star = [cross_profile(_order_image(-FLAT_OFFSET, tilt=2.0))] * 2
    flats = [cross_profile(_order_image(d)) for d in (0, 0.1, 0, -1.5, -1.8)]
    off, offset = displaced(flats, star)
    assert off.tolist() == [False, False, False, True, True]
    assert abs(offset[3] + 1.5) < 0.15
    assert not displaced(flats[1:], star)[0].any()
    assert not displaced(flats, [])[0].any()


def test_clean_biases_removes_a_cosmic_and_nothing_else():
    biases = [np.round(_exposure(np.zeros((100, 100)), k)).astype(np.uint16)
              for k in range(5)]
    hit = [b.copy() for b in biases]
    hit[2][40, 50] = 3000
    out = clean_biases(hit)
    assert out[2][40, 50] < 125
    out[2][40, 50] = biases[2][40, 50]
    assert all((a == b).all() for a, b in zip(out, biases))


def test_load_night_leaves_out_the_unusable_files():
    from astropy.io import fits
    good = np.full((600, 400), 110, np.uint16)
    with tempfile.TemporaryDirectory() as d:
        def write(name, kind, data):
            fits.PrimaryHDU(data, fits.Header({"OBJECT": kind})).writeto(
                os.path.join(d, name))
        write("a1.fit", "zero", good)
        write("a2.fit", "zero", good)
        write("b1.fit", "flat", np.round(_order_image() + 110).astype(np.uint16))
        write("b2.fit", "flat", np.full((600, 400), 65535, np.uint16))
        write("c1.fit", "HD 1", np.round(_order_image() + 110).astype(np.uint16))
        write("c2.fit", "HD 2", np.ones(1000, np.float32))
        with open(os.path.join(d, "a2.fit"), "r+b") as fh:
            fh.truncate(100000)
        night = load_night(d, verbose=False)
    assert [f[0] for f in night["zero"]] == ["a1.fit"]
    assert [f[0] for f in night["flat"]] == ["b1.fit"]
    assert [f[0] for f in night["science"]] == ["c1.fit"]
    assert dict(night["rejected"]) == {
        "a2.fit": "truncated or unreadable", "b2.fit": "saturated",
        "c2.fit": "not a 2-D image"}


def test_saturated_science_pixels_are_left_out_of_the_orders():
    o = _fake_order()
    image = np.full((64, 200), 1000.0)
    image[40, 77] = 65535
    assert np.flatnonzero(o.saturated_columns(image)).tolist() == [77]


def test_detector_noise_has_defaults_for_a_night_without_pairs():
    assert measure_detector_noise([np.zeros((4, 4))], []) == (GAIN, READ_NOISE)


def _science_order(counts, divisor=10000.0, pattern=0.0, gain=1.4):
    """An order that is `counts` bright, without read noise."""
    o = _fake_order(ncol=len(counts))
    o.divisor, o.pattern = np.full(len(counts), divisor), pattern
    image = np.tile(counts, (64, 1))
    o.set_science(image, image, np.zeros(len(counts), bool), gain, 0.0)
    return o


def test_science_error_scales_as_sqrt_flux_not_as_a_flat_continuum_level():
    """A line core must be quoted a smaller absolute error than the
    continuum beside it."""
    counts = np.full(400, 5000.0)
    counts[180:220] *= 0.4                       # an absorption line
    o = _science_order(counts)
    assert np.isclose(o.science_err[200] / o.science_err[300], np.sqrt(0.4))


def test_fixed_pattern_term_is_proportional_to_the_flux():
    o = _science_order(np.linspace(1e3, 1e4, 400), pattern=0.01, gain=1e12)
    assert np.allclose(o.science_err, 0.01 * o.science)


def test_flat_without_halves_leaves_the_whole_pattern_as_an_error():
    flat = np.full(400, 1000.0)
    smooth, divisor, pattern = flat_field(flat)
    assert np.allclose(divisor, 1000.0) and np.array_equal(smooth, divisor)
    assert pattern == FIXED_PATTERN


def _half_flats(n=2000, level=8000.0, pattern_amp=0.002, flat_noise=0.001,
                seed=0):
    """Two half flats with a common response and separate noise."""
    rng = np.random.default_rng(seed)
    resp = 1.0 + rng.normal(0.0, pattern_amp, n)
    # each half is its own average of exposures, so its noise is independent
    return [level * resp * (1 + rng.normal(0, flat_noise * np.sqrt(2), n))
            for _ in range(2)], resp


def test_faint_flat_is_smoothed_further_than_a_bright_one():
    noise = np.random.default_rng(4).normal(0, 1.0, 2000)
    for level in (3.0, 3000.0):
        smooth = flat_field(level + noise)[0]
        assert np.std(smooth) / level < 0.05, level


def test_half_flat_covariance_recovers_the_response_and_the_noise():
    """Covariance is the response, scatter is response plus noise."""
    halves, _ = _half_flats(pattern_amp=0.004, flat_noise=0.002)
    p, sigma = pixel_response(*halves)
    assert abs(p - 0.004) < 0.25 * 0.004
    assert abs(sigma - 0.002) < 0.25 * 0.002


def test_half_flat_covariance_reports_nothing_when_there_is_nothing():
    """A flat with no response at all must not manufacture one out of noise."""
    halves, _ = _half_flats(pattern_amp=0.0, flat_noise=0.02, seed=4)
    p, sigma = pixel_response(*halves)
    assert p == 0.0, "found a %.4f response in a flat that has none" % p
    assert abs(sigma - 0.02) < 0.25 * 0.02


def test_pixel_flat_removes_the_response_it_can_measure():
    """A well-measured response comes out of the flux and the error."""
    halves, resp = _half_flats(pattern_amp=0.004, flat_noise=0.0005, seed=1)
    _, divisor, pattern = flat_field(np.mean(halves, axis=0), halves)
    left = np.std(8000.0 * resp / divisor)
    assert left < 0.3 * 0.004, "the response is still in the flux (%.5f)" % left
    assert pattern < 0.4 * 0.004


def test_pixel_flat_error_is_never_worse_than_no_pixel_flat():
    for noise in (0.0005, 0.002, 0.005, 0.02, 0.1):
        halves, _ = _half_flats(pattern_amp=0.004, flat_noise=noise, seed=3)
        p, s = pixel_response(*halves)
        pattern = flat_field(np.mean(halves, axis=0), halves)[2]
        assert pattern <= max(p, FIXED_PATTERN) * 1.001, noise


def test_pixel_flat_leaves_a_flat_it_cannot_measure_alone():
    """A flat too noisy to see its own response must not be divided by."""
    halves, _ = _half_flats(pattern_amp=0.002, flat_noise=0.05, seed=2)
    flat = np.mean(halves, axis=0)
    smooth, divisor, pattern = flat_field(flat, halves)
    assert np.allclose(divisor, smooth, rtol=5e-3)
    assert np.array_equal(smooth, flat_field(flat)[0])
    assert abs(pattern - FIXED_PATTERN) < 0.2 * FIXED_PATTERN


class _Curve:
    solution = (0,)

    def __init__(self, row):
        self.row = row

    def evaluate(self, x):
        return self.row + 15 * ((np.asarray(x, dtype=float) - 200) / 200) ** 2


def _o2_orders(velocity, snr, seed=1):
    """Two orders holding the O2 bands, on a scale that is off by `velocity`."""
    from scipy.ndimage import gaussian_filter1d
    from tellurics import STEP, optical_depth

    rng = np.random.default_rng(seed)
    out = []
    for band, lo, hi in (("B", 6785, 6895), ("A", 7507, 7628)):
        grid, tau = optical_depth(band)
        model = gaussian_filter1d(np.exp(-1.4 * tau), 9 / 2.3548 / STEP)
        true = np.linspace(lo, hi, 1965)
        flux = np.interp(true, grid, model) * (1 + 0.1 * np.sin(true / 60))
        out.append((true * (1 + velocity / 299792.458),
                    flux + rng.normal(0, 1 / snr, len(true)),
                    np.full(len(true), 1 / snr)))
    return out


def test_o2_bands_recover_a_shift_and_its_sign():
    from tellurics import zero_point

    for true in (-1.5, 0.3):
        _, _, bands = zero_point(_o2_orders(true, 100))
        assert sorted(b[0] for b in bands) == ["A", "B"]
        assert all(abs(v - true) < 0.08 for _, v, _ in bands)
    low, high = (zero_point(_o2_orders(v, 100))[0] for v in (-0.4, 0.0))
    assert low < -0.3 and high > -0.1


def test_o2_zero_point_falls_back_to_the_typical_offset():
    from tellurics import PRIOR, PRIOR_SIGMA, zero_point

    assert np.allclose(zero_point([])[:2], (PRIOR, PRIOR_SIGMA))
    for seed in range(10):
        v, err, _ = zero_point(_o2_orders(0.0, 1.5, seed))
        assert abs(v - PRIOR) < 0.2 and err <= PRIOR_SIGMA


def test_order_wings_stay_out_of_the_scattered_light():
    y, _ = np.mgrid[:500, :400].astype(float)
    x = np.arange(400)
    orders = [_Curve(r) for r in np.arange(60, 440, 10.3)]
    light = sum(3000 * np.exp(-0.5 * ((y - o.evaluate(x)) / 1.6) ** 2)
                for o in orders)
    clean = remove_background(20 + light, orders)
    left = (clean - light)[100:400, 50:-50]
    assert abs(left.mean()) < 0.01 * 3000


def test_scattered_light_model_does_not_depend_on_the_noise():
    y, x = np.mgrid[:500, :400].astype(float)
    orders = [_Curve(r) for r in range(60, 440, 16)]
    halo = 8 + 4 * np.exp(-0.5 * ((y - 250) / 150) ** 2)
    light = sum(3 * np.exp(-0.5 * ((y - o.evaluate(x)) / 1.3) ** 2)
                for o in orders)
    noise = np.random.default_rng(4).normal(0, 1, halo.shape)
    for nframes in (1, 3, 10):
        sigma = 3 / nframes ** 0.5
        clean = remove_background(halo + light + noise * sigma, orders)
        left = (clean - light)[80:420, 30:-30]
        assert abs(left.mean()) < 0.15 * sigma


def _lit_order(spectrum, noise=3.0, line=None):
    """Image of one order at row 40, 4 pixels wide, with a tilted `line`."""
    rng = np.random.default_rng(4)
    ncol = len(spectrum)
    y, x = np.mgrid[:64, :ncol]
    image = np.asarray(spectrum) * np.exp(-0.5 * ((y - 40) / 1.7) ** 2)
    if line:
        at, peak = line
        image += peak * np.exp(-0.5 * ((x - at - 0.5 * (y - 40)) / 1.3) ** 2
                               - 0.5 * ((y - 40) / 1.7) ** 2)
    image = rng.poisson(image).astype(float)
    return image + rng.normal(0, noise, image.shape)


def test_cosmic_rays_are_found_on_and_beside_an_order():
    image = _lit_order(np.full(200, 500.0))
    hits = [(40, 60), (42, 100), (10, 150)]
    for at in hits:
        image[at] += 1500
    mask = find_cosmics(image, 1.0, 3.0)
    assert all(mask[at] for at in hits)
    assert mask.sum() <= 9 * len(hits) + 9


def test_a_long_track_is_followed_to_its_end():
    image = _lit_order(np.full(200, 100.0))
    track = np.arange(12) // 3 + 38, np.arange(90, 102)
    image[track] += 800
    assert find_cosmics(image, 1.0, 3.0)[track].mean() > 0.8


def test_emission_lines_are_no_cosmic_rays():
    for level, peak in ((5, 500), (200, 5000), (200, 40000)):
        image = _lit_order(np.full(200, float(level)), line=(100, peak))
        assert not find_cosmics(image, 1.0, 3.0)[34:47, 90:111].any()


def test_molecular_band_heads_are_no_cosmic_rays():
    x = np.arange(200)
    bands = 5000 * (1 - 0.8 * np.exp(-(x % 50) / 15))
    assert not find_cosmics(_lit_order(bands), 1.0, 3.0)[34:47].any()


def test_flux_under_a_cosmic_ray_is_recovered():
    o = _fake_order()
    o.divisor, o.pattern = np.ones(200), 0.0
    image = _lit_order(np.full(200, 2000.0))
    none = np.zeros(200, bool)
    o.set_science(image, image, none, 1.0, 3.0)
    truth, error = o.science, o.science_err
    hit = image.copy()
    hit[42, 100] += 5000
    o.set_science(hit, hit, none, 1.0, 3.0, find_cosmics(hit, 1.0, 3.0))
    assert abs(o.science[100] - truth[100]) < 4 * o.science_err[100]
    assert o.science_err[100] > error[100]
    assert np.array_equal(np.delete(o.science, 100), np.delete(truth, 100))


def test_column_lost_to_a_cosmic_ray_gets_an_infinite_error():
    o = _fake_order()
    o.divisor, o.pattern = np.ones(200), 0.0
    image = _lit_order(np.full(200, 100.0))
    hits = np.zeros(image.shape, bool)
    hits[:, 100] = True
    o.set_science(image, image, np.zeros(200, bool), 1.0, 3.0, hits)
    assert np.flatnonzero(np.isinf(o.science_err)).tolist() == [100]
    assert np.isfinite(o.science).all()


def test_the_bluest_frame_is_traced_even_when_it_is_faint():
    rng = np.random.default_rng(5)
    y = np.arange(800)
    rows = np.arange(40, 780, 20)

    def frame(peak, first):
        cut = sum(peak * np.exp(-0.5 * ((y - r) / 1.7) ** 2)
                  for r in rows if r >= first)
        return cut[:, None] + rng.normal(0, 1, (800, 60))

    with tempfile.TemporaryDirectory() as d:
        files = []
        for i, image in enumerate([frame(9000, 200), frame(8000, 180),
                                   frame(500, 40), frame(300, 100)]):
            files.append(os.path.join(d, "%d.fits" % i))
            fits.writeto(files[-1], image)
        bright, blue = select_trace_frames(files, 0.0, nstack=2)
        images = trace_images(files, 0.0)
    assert list(bright) == [0, 1] and blue == 2
    assert len(images) == 2 and images[0].shape == (800, 60)


def _water_orders(column, velocity, snr, seed=0):
    """Orders over two of the red water bands, with a sloping continuum."""
    from water import transmission
    rng, out = np.random.default_rng(seed), []
    for lo, hi in ((5880., 5976.), (7200., 7317.)):
        wave = np.linspace(lo, hi, 1967)
        res = np.linspace(27000., 33000., len(wave))
        flux = transmission(wave, column, velocity, res) \
            * np.linspace(900., 1100., len(wave))
        error = np.full(len(wave), 1000. / snr)
        out.append((wave, flux + rng.normal(0, error), error, res))
    return out


def test_water_column_and_velocity_are_recovered():
    from water import water_column

    for column in (5., 40.):
        found, v, bands = water_column(_water_orders(column, 0.2, 100))
        assert bands == 2
        assert abs(found / column - 1) < 0.05 and abs(v - 0.2) < 0.35


def test_water_is_left_alone_where_it_cannot_be_measured():
    from water import transmission, water_column

    column, v, bands = water_column(_water_orders(10., 0., 0.5)[:1])
    assert bands == 0
    wave = np.linspace(7200., 7300., 500)
    assert np.all(transmission(wave, column, v, np.full(500, 3e4)) == 1)


def test_water_transmission_uses_the_resolution_of_each_pixel():
    from water import transmission

    wave = np.linspace(7200., 7315., 4000)
    low, high = (transmission(wave, 6., 0., np.full(4000, r))
                 for r in (15000., 40000.))
    both = transmission(wave, 6., 0., np.where(wave < 7250, 15000., 40000.))
    assert np.allclose(both[wave < 7250], low[wave < 7250], atol=2e-3)
    assert np.allclose(both[wave >= 7250], high[wave >= 7250], atol=2e-3)


def test_water_model_leaves_the_o2_band_heads_alone():
    from water import transmission

    wave = np.linspace(7594., 7620., 2000)
    assert transmission(wave, 40., 0., np.full(2000, 3e4)).min() > 0.9


def test_water_lines_too_deep_to_divide_out_are_nan():
    from water import MIN_TRANSMISSION, transmission

    wave = np.linspace(7200., 7315., 4000)
    t = transmission(wave, 55., 0., np.full(4000, 3e4))
    assert np.isnan(t).any() and np.nanmin(t) >= MIN_TRANSMISSION
    assert np.isfinite(transmission(wave, 4., 0., np.full(4000, 3e4))).all()
