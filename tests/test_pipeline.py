"""Regression tests for the reduction pipeline."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from echelle_reduction import (normalize_single_order, _fit_continuum,
                               get_detector_noise, measure_detector_noise,
                               edge_keep, resample_variance, _bin_edges,
                               order_outputs)
from resample_backend import resample
from identify_orders import trace_windows, FALLBACK_WINDOWS
from orders import SpectralOrder, gaussian_pixel_weights_2d
from calibrate import (fit_dispersion, parse_idcomp,
                       solve_dispersion_shift, solve_dispersion_shifts)
import tools
from tools import shared, publish_shared, polynomial
import grating
from template import output_stem
from paths import select_idcomp_dir
from blaze_model import blazes_for_orders, residual_continuum


def _norm_args(wl, flx, ignore_windows, neighbours=(), extrapolated_out=True,
               blue_edge_width=1.5):
    """The positional argument tuple `normalize_single_order` expects."""
    return (0, wl, flx, 3, ignore_windows, 31, 0.25,
            1.5, blue_edge_width, [(w, f, None) for w, f in neighbours], 3.0,
            extrapolated_out, 8.0, 6.0, 4,
            None, 0.20, False)


def _fake_order(npix=64, ncol=200, centre=40.0, width=4.0):
    """A SpectralOrder with a flat trace, enough to extract along."""
    o = SpectralOrder(1)
    o.solution = [0.0, 0.0, 0.0, centre]          # cubic -> constant row
    o.pixel_x = np.arange(ncol, dtype=float)
    o.order_width = np.full(ncol, width)
    o.generate_width_fcn()
    return o


def test_ignore_window_at_order_end_keeps_pixels_without_a_neighbour():
    """The O2 A-band case:"""
    wl = np.linspace(7505.0, 7631.0, 2000)
    flx = np.ones_like(wl) * 100.0
    flx[wl > 7590] *= 0.3                       # deep telluric absorption

    _, _, _, keep, _ = normalize_single_order(
        _norm_args(wl, flx, [(7590.0, 7660.0)]))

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

    _, _, _, keep, _ = normalize_single_order(
        _norm_args(wl, flx, [(7590.0, 7660.0)],
                   neighbours=[(neighbour_wl, neighbour_flx)]))

    assert not keep[wl > 7600.0].any(), \
        "a covered, extrapolated tail should be left to the neighbouring order"


def test_interior_ignore_window_never_drops_anything():
    """H-alpha sits in an ignore window in the middle of its order."""
    wl = np.linspace(6532.0, 6642.0, 2000)
    flx = np.ones_like(wl) * 100.0
    flx[(wl > 6555) & (wl < 6570)] *= 0.4

    _, _, _, keep, _ = normalize_single_order(
        _norm_args(wl, flx, [(6540.0, 6590.0)]))

    halpha = (wl > 6540.0) & (wl < 6590.0)
    assert keep[halpha].all(), "H-alpha was deleted from its own order"


def test_an_ignore_window_covering_a_whole_order_drops_it_instead_of_crashing():
    wl = np.linspace(3876.0, 3941.0, 2000)
    flx = np.ones_like(wl) * 100.0

    i, norm, cont, keep, _ = normalize_single_order(
        _norm_args(wl, flx, [(3860.0, 3960.0)]))

    assert not keep.any()
    # the errors are divided by it, so it still has to be safe
    assert np.isfinite(cont).all() and (cont != 0).all()


def test_extracted_variance_matches_analytic_sum_of_squared_weights():
    gain, read_noise = 2.0, 10.0
    ny, nx = 80, 50
    rng = np.random.default_rng(0)
    bias = np.full((ny, nx), 110.0)
    raw = bias + rng.uniform(50.0, 5000.0, size=(ny, nx))

    o = _fake_order(ncol=nx)
    var = o.extract_variance_along_order(raw, bias, gain, read_noise)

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
    bias = np.zeros((ny, nx))
    bright = np.full((ny, nx), 10000.0)
    o = _fake_order(ncol=nx)

    v1 = o.extract_variance_along_order(bright, bias, 1.0, 0.0).copy()
    v2 = o.extract_variance_along_order(bright, bias, 2.0, 0.0).copy()
    assert np.allclose(v2, v1 / 2.0)

    dark = np.zeros((ny, nx))
    floor = o.extract_variance_along_order(dark, bias, 2.0, 10.0)
    _, _, weights = o.aperture(ny, nx)
    assert np.allclose(floor, (10.0 / 2.0) ** 2 * np.square(weights).sum(axis=1))


def test_variance_never_negative_below_bias():
    ny, nx = 60, 10
    bias = np.full((ny, nx), 110.0)
    below = np.full((ny, nx), 50.0)          # reads under bias
    o = _fake_order(ncol=nx)
    var = o.extract_variance_along_order(below, bias, 2.0, 10.0)
    assert (var > 0).all() and np.isfinite(var).all()


def test_get_detector_noise_reads_header_and_falls_back(tmpdir=None):
    from astropy.io import fits
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "frame.fit")
        hdu = fits.PrimaryHDU(np.zeros((4, 4), dtype=np.int16))
        hdu.header["GAIN"] = 2
        hdu.header["READNOIS"] = 10
        hdu.writeto(path)
        assert get_detector_noise(path) == (2.0, 10.0)

        path2 = os.path.join(d, "bare.fit")
        fits.PrimaryHDU(np.zeros((4, 4), dtype=np.int16)).writeto(path2)
        assert get_detector_noise(path2) == (1.0, 0.0)

    # an array rather than a path: nothing to read, so the defaults stand
    assert get_detector_noise(np.zeros((4, 4))) == (1.0, 0.0)


def test_fit_dispersion_mask_lines_up_with_unsorted_input():
    """`fit_dispersion` sorts internally; the mask it returns has to index the
    caller's unsorted arrays."""
    rng = np.random.default_rng(1)
    x = np.arange(50, 2000, 40, dtype=float)
    y = polynomial(x, 1e-9, -1e-6, 0.05, 4000.0)
    yerr = np.full_like(x, 0.01)

    # one obvious outlier, then shuffle so sorted != input order
    y[7] += 5.0
    perm = rng.permutation(len(x))
    x, y, yerr = x[perm], y[perm], yerr[perm]
    bad = int(np.where(perm == 7)[0][0])

    out = fit_dispersion(x, y, yerr)
    mask = out["mask_good"]
    assert not mask[bad], "the clipped line is not the one that was rejected"
    assert mask.sum() >= len(x) - 3


def _synthetic_profile(ny, rows, amps):
    p = np.zeros(ny)
    for r, a in zip(rows, amps):
        p += a * np.exp(-0.5 * ((np.arange(ny) - r) / 2.0) ** 2)
    return p


def test_trace_windows_locates_the_order_block_and_orients_on_the_flat():
    ny = 2000
    rows = np.arange(700, 1660, 20)
    # one frame bright in the blue, one bright in the red
    blue_amps = np.linspace(300, 20, len(rows))
    red_amps = np.linspace(20, 300, len(rows))
    profiles = [_synthetic_profile(ny, rows, blue_amps) + 1.0,
                _synthetic_profile(ny, rows, red_amps) + 1.0]
    # the flat is bright in the red, dark in the blue
    flat = _synthetic_profile(ny, rows, np.linspace(5, 5000, len(rows)))

    win, measured = trace_windows(profiles, flat_profile=flat)
    assert measured
    assert 650 < win["blue"][0] < 760, win
    assert 1550 < win["red"][1] < 1700, win
    assert win["blue"][1] < win["red"][0]
    # the noise window must not sit on the orders
    assert win["noise"][1] <= win["blue"][0]


def test_trace_windows_flips_when_the_flat_is_bright_at_low_rows():
    ny = 2000
    rows = np.arange(700, 1660, 20)
    profiles = [_synthetic_profile(ny, rows, np.full(len(rows), 100.0)) + 1.0]
    flat = _synthetic_profile(ny, rows, np.linspace(5000, 5, len(rows)))

    win, measured = trace_windows(profiles, flat_profile=flat)
    assert measured
    assert win["blue"][0] > win["red"][1], \
        "with a red-bright flat at low rows the blue end is the high one"


def test_trace_windows_falls_back_when_nothing_is_detectable():
    flat_noise = [np.zeros(2000)]
    win, measured = trace_windows(flat_noise)
    assert not measured
    assert win == FALLBACK_WINDOWS


def _echo_payload(key):
    """Pool worker: hand back what `shared()` sees for one key."""
    value = shared(key)
    if isinstance(value, np.ndarray):
        return value.shape, value.dtype.str, float(np.sum(value))
    return value


def test_a_payload_survives_the_trip_through_shared_memory():
    """Shapes, dtypes and nesting have to come back exactly as they went in.

    Payloads go to the workers as raw bytes in a shared block now, not as a
    pickle, so this is the round trip the whole pool rests on."""
    payload = {"zerod": np.array(3.5),
               "empty": np.zeros(0),
               "f32": np.arange(6, dtype=np.float32).reshape(2, 3),
               "bools": np.array([True, False]),
               "nested": {"pairs": [(1, 2), np.arange(3)]},
               "plain": "not an array"}
    shm = tools._publish_segment(payload)
    try:
        back = tools._attach_segment(shm.name)
        assert back["zerod"].shape == ()
        assert back["empty"].shape == (0,)
        assert back["f32"].dtype == np.float32
        np.testing.assert_array_equal(back["f32"], payload["f32"])
        np.testing.assert_array_equal(back["bools"], payload["bools"])
        np.testing.assert_array_equal(back["nested"]["pairs"][1], np.arange(3))
        assert back["nested"]["pairs"][0] == (1, 2)
        assert back["plain"] == "not an array"
        assert not back["f32"].flags.writeable   # the block is shared
    finally:
        tools._release_segments()
        shm.close()
        shm.unlink()


def test_the_pool_sees_each_payload_and_not_the_one_before_it():
    """The pool outlives a payload, so a stale block must not leak into it."""
    ncpu = tools.get_ncpu()
    tools.set_ncpu(2)
    try:
        with tools.shared_pool({"img": np.arange(10, dtype=float)}) as pool:
            first = pool.map(_echo_payload, ["img"] * 3)
        with tools.shared_pool({"img": np.arange(10, dtype=float) + 100}) as pool:
            second = list(pool.imap(_echo_payload, ["img"] * 3))
    finally:
        tools.set_ncpu(ncpu)
    assert first == [((10,), "<f8", 45.0)] * 3
    assert second == [((10,), "<f8", 1045.0)] * 3


def test_one_worker_runs_in_this_process_instead_of_opening_a_pool():
    ncpu = tools.get_ncpu()
    tools.set_ncpu(1)
    try:
        with tools.shared_pool({"img": np.arange(4, dtype=float)}) as pool:
            assert list(pool.imap(_echo_payload, ["img"])) == [((4,), "<f8", 6.0)]
    finally:
        tools.set_ncpu(ncpu)


def test_shared_raises_on_a_missing_key_but_honours_an_explicit_default():
    publish_shared({"present": 1})
    assert shared("present") == 1
    assert shared("absent", 42) == 42
    try:
        shared("absent")
    except KeyError:
        pass
    else:
        raise AssertionError("a missing key should raise without a default")


def test_fit_continuum_survives_an_order_with_almost_no_points():
    wl = np.linspace(4000.0, 4010.0, 4)
    flx = np.array([1.0, 1.1, 0.9, 1.0])
    cont = _fit_continuum(wl, flx, 3)
    assert np.isfinite(cont(wl)).all()


def test_normalize_marks_a_zero_continuum_instead_of_dividing_by_it():
    wl = np.linspace(4000.0, 4100.0, 500)
    flx = np.zeros_like(wl)
    _, norm, _, keep, _ = normalize_single_order(_norm_args(wl, flx, []))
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
        o.wl = (355900.0 - 2600.0 * x - 90.0 * x ** 2 + 0.5 * (m - 65) * x) / m
        o.wl_night = o.wl
        o.science = np.full(n, 2.0)
        o.science_err = np.full(n, 0.2)
        o.flat = np.full(n, 100.0)
        o.cal_pix = np.linspace(10, n - 10, 20)
        o.cal_wl = np.interp(o.cal_pix, np.arange(n) + 1.0, o.wl)
        o.cal_wl_fwhm = o.cal_wl / 30000.0
        o.dispersion_ok = True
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

    def fake(wls, flats, sciences, ids=None):
        assert [len(w) for w in wls] == [len(f) for f in flats]
        return [np.full(len(w), 0.5) for w in wls], ids

    with patch("blaze_model.blazes_for_orders", fake):
        d = order_outputs(_order_block(), max_wl=1e5)[0]
    assert np.allclose(d["flux"], 4.0) and np.allclose(d["error"], 0.4)
    assert d["blaze_correct"]


def test_order_outputs_apply_the_barycentric_shift():
    from echelle_reduction import wlshift

    o = _order_block()
    a = order_outputs(o, blaze_correct=False, max_wl=1e5)[0]
    b = order_outputs(o, blaze_correct=False, max_wl=1e5, vel_corr=30.0)[0]
    assert np.allclose(b["wl"], wlshift(a["wl"], 30.0))


def test_repair_replaces_only_the_order_that_breaks_the_grating_relation():
    from grating import repair_from_neighbours

    orders = _order_block()
    truth = [o.wl.copy() for o in orders]
    assert repair_from_neighbours(orders) == []

    # 9 km/s off with a tilt, as a misidentified arc line set gives
    x = np.linspace(-1, 1, len(truth[9]))
    orders[9].wl = truth[9] * (1 + (9.0 + 6.0 * x) / 299792.458)
    assert repair_from_neighbours(orders) == [10]
    assert orders[9].wl_predicted
    for o, t in zip(orders, truth):
        assert np.max(np.abs(o.wl - t) / t) * 299792.458 < 0.05


def test_bad_columns_are_found_but_lines_are_not():
    from echelle_reduction import bad_columns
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


def _arc_seed(spoil=()):
    """Reference tables; orders in `spoil` are misidentified by 100 km/s."""
    from arc_solution import seed_from_tables
    tables = {}
    for m in range(45, 90):
        x = np.linspace(60, 1980, 15)
        wave = _arc_wave(x, m)
        if m in spoil:
            wave = wave * (1 + 100 / 299792.458)
        tables[_arc_row(m)] = np.column_stack([x, wave, wave])
    return seed_from_tables(tables)


def _arc_error(solution, truth):
    pix = np.arange(2048) + 1.0
    return max(np.max(np.abs(solution["surface"](pix, m) - wl) / wl)
               for m, wl in zip(range(45, 90), truth)) * 299792.458


def test_global_arc_solution_follows_a_moved_spectrograph():
    from arc_solution import solve_arc
    seed = _arc_seed(spoil=(52, 89))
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


def test_bundled_line_sets_agree_with_the_grating_relation():
    from arc_solution import seed_from_tables
    from calibrate import read_idcomp_dir
    from grating import order_numbers
    from paths import IDCOMP_SETS
    for _, path in IDCOMP_SETS:
        tables = read_idcomp_dir(path)
        surface = seed_from_tables(tables).surface
        m = order_numbers([np.polyval(np.polyfit(t[:, 0] - 1024, t[:, 2], 2), 0)
                           for t in tables.values()])
        for t, mm in zip(tables.values(), m):
            v = (surface(t[:, 0], mm) - t[:, 2]) / t[:, 2] * 299792.458
            assert np.sqrt(np.mean(v ** 2)) < 1.0, (path, mm)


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
    from calibrate import load_thar_list
    from paths import THAR_ATLAS
    atlas = load_thar_list(THAR_ATLAS)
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


def _trace_order(i, k, offset=0.0, columns=(5, 2040)):
    from orders import SpectralOrder
    o = SpectralOrder(i)
    o.pixel_x = np.linspace(*columns, 100)
    o.pixel_y = _trace_row(o.pixel_x, k) + offset
    o.order_width = np.full(100, 4.0)
    o.pixel_mask_good = np.ones(100, bool)
    o.solution = np.polyfit(o.pixel_x, o.pixel_y, 3)
    return o


def test_trace_surface_fills_gaps_and_finds_faint_orders():
    from trace_surface import regular_orders
    # 32 orders with light; the last ones are faint and were not traced
    frame = _trace_frame([300.0] * 26 + [40, 30, 20, 15, 10, 8])
    found = [k for k in range(2, 27) if k not in (7, 15, 16)]
    orders = [_trace_order(i, k) for i, k in enumerate(found)]
    orders.append(_trace_order(90, 10.5))               # between two orders
    orders[5] = _trace_order(5, found[5], offset=0.0, columns=(5, 600))
    out = regular_orders(orders, frame)
    assert len(out) == 32
    x = np.arange(20, 2030)
    for k, o in enumerate(out):
        assert np.abs(np.polyval(o.solution, x)
                      - _trace_row(x, k)).max() < 0.3, k


def test_trace_surface_stops_where_the_light_does():
    from trace_surface import regular_orders
    frame = _trace_frame([0, 0, 0] + [200.0] * 22 + [0, 0, 0])
    out = regular_orders([_trace_order(k, k) for k in range(3, 25)], frame)
    assert len(out) == 22


def test_arc_drift_recovers_a_known_shift_and_its_sign():
    from calibrate import measure_arc_drift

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
        o.w_fcn = lambda c: np.full(len(c), 3.5)

    base, late = frame(0.0), frame(0.3)
    zero = np.zeros((ny, nx))
    times = [60000.0, 60000.001, 60000.4, 60000.401]
    mjd, v = measure_arc_drift(orders, [base, base, late, late], times,
                               zero, base)
    # the same wavelength lands 0.3 px further on
    kms = np.median([np.median(np.gradient(o.wl) / o.wl) for o in orders]) \
        * 299792.458
    assert len(mjd) == 2
    assert abs(v[0]) < 0.01
    assert abs(v[1] + 0.3 * kms) < 0.02
    assert measure_arc_drift(orders, [base, late], times[:2], zero, base) is None


_IDCOMP_RECORD = """begin\tidentify tzc01 - Ap 1
\taplow\t%(lo).2f
\taphigh\t%(hi).2f
\tfeatures\t%(n)d
%(rows)s\tfunction chebyshev
\torder 4
"""


def _idcomp_text(records):
    out = []
    for lo, hi, waves in records:
        rows = "".join("\t%10.2f %s  %s   4.0 1 1 \n" % (100.0 * (i + 1), w, w)
                       for i, w in enumerate(waves))
        out.append(_IDCOMP_RECORD % dict(lo=lo, hi=hi, n=len(waves), rows=rows))
    return "".join(out)


def test_parse_idcomp_keeps_only_the_last_record():
    import tempfile
    text = _idcomp_text([(853.04, 861.27, ["4027.0091", "4024.8025"]),
                         (853.04, 861.27, ["4027.0091", "4024.8025",
                                           "4022.0674"])])
    with tempfile.NamedTemporaryFile("w", suffix=".idcomp", delete=False) as fh:
        fh.write(text)
        path = fh.name
    try:
        aplow, aphigh, table = parse_idcomp(path)
    finally:
        os.unlink(path)
    assert (aplow, aphigh) == (853.04, 861.27)
    assert table.shape == (3, 6)


def test_parse_idcomp_returns_an_empty_table_for_a_file_that_is_not_a_list():
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write("import glob\nprint('not an idcomp file')\n")
        path = fh.name
    try:
        aplow, aphigh, table = parse_idcomp(path)
    finally:
        os.unlink(path)
    assert aplow is None and aphigh is None
    assert table.shape == (0, 6)


_CENTRES = (
    8678.625, 8473.728, 8276.686, 8088.606, 7908.878, 7736.961,
    7572.368, 7414.629, 7262.925, 7118.081, 6978.527, 6844.344,
    6715.224, 6590.885, 6471.071, 6355.534, 6244.051, 6136.411,
    6032.424, 5931.901, 5834.675, 5740.584, 5649.480, 5561.226,
    5475.686, 5392.738, 5312.268, 5234.176, 5158.323, 5084.651,
    5013.056, 4943.447, 4875.747, 4809.876, 4745.763, 4683.339,
    4622.534, 4563.289, 4505.544, 4449.244, 4394.334, 4340.763,
    4288.482, 4237.446, 4187.612, 4138.933, 4091.377, 4044.897,
    3999.462, 3955.223, 3911.616, 3869.126, 3827.221,
)
_DISPERSIONS = (
    -0.083525, -0.068963, -0.067354, -0.065838, -0.064361, -0.062970,
    -0.061621, -0.060339, -0.059886, -0.057920, -0.056778, -0.055689,
    -0.054635, -0.053626, -0.052647, -0.051701, -0.050797, -0.049919,
    -0.049069, -0.048256, -0.047461, -0.046695, -0.045955, -0.045233,
    -0.044535, -0.043861, -0.043207, -0.042586, -0.041949, -0.041350,
    -0.040769, -0.040196, -0.039642, -0.039103, -0.038582, -0.038072,
    -0.037571, -0.037088, -0.036608, -0.036151, -0.035702, -0.035263,
    -0.034834, -0.034412, -0.034000, -0.033602, -0.033219, -0.032845,
    -0.032472, -0.031946, -0.031736, -0.031367, -0.030575,
)
#: m of the first entry above; the block runs 93 down to 41
_M_REDDEST = 41.0


class _Order:
    """The three attributes `enforce_invariant` reads and writes."""

    def __init__(self, oid, wl):
        self.id = oid
        self.wl = wl
        self.dispersion_ok = True


def _real_orders(skip=(), npix=2048):
    """The reference block as orders, reddest first, `skip` left out."""
    x = np.arange(npix, dtype=float) - npix / 2.0
    curve = (x ** 2 - float(np.mean(x ** 2))) / npix ** 2
    out = []
    for i, (cen, disp) in enumerate(zip(_CENTRES, _DISPERSIONS)):
        if i in skip:
            continue
        out.append(_Order(i, cen + disp * x + 4.0 * disp * curve))
    return out


def _centres(orders):
    return np.array([float(np.median(o.wl)) for o in orders])


def test_invariant_recovers_m_lambda_from_the_bundled_reference_list():
    K = grating.invariant(_CENTRES)
    # m*lambda = 355981 A on 20260829; the 2023 list sits within a few hundred
    assert 355000 < K < 357000, K
    m = K / np.asarray(_CENTRES)
    assert np.max(np.abs(m - np.round(m))) < 0.05, \
        "K/lambda has to land near an integer or no order can be placed"


def test_invariant_is_unmoved_by_a_diverged_order():
    """A cubic through a dozen seed lines can report a centre of 10^7 A."""
    clean = grating.invariant(_CENTRES)
    with_runaway = grating.invariant(list(_CENTRES) + [1.0e7])
    assert abs(with_runaway - clean) / clean < 1e-6, \
        "one diverged order moved the invariant"


def test_invariant_is_unmoved_by_orders_missing_from_the_list():
    """Unsolved orders are dropped before `enforce_invariant` sees them, so the
    list arrives with holes in it."""
    kept = [c for i, c in enumerate(_CENTRES) if i not in (7, 8, 20, 33, 34)]
    assert abs(grating.invariant(kept) - grating.invariant(_CENTRES)) < 50.0


def test_invariant_returns_nan_when_it_cannot_be_measured():
    assert not np.isfinite(grating.invariant([5000.0, 5100.0]))       # too few
    assert not np.isfinite(grating.invariant([1.0, 2.0, 3.0, 4.0]))   # not orders
    assert not np.isfinite(grating.invariant([5000.0] * 10))          # no spacing


def test_order_numbers_are_consecutive_on_the_bundled_reference_list():
    m = grating.order_numbers(_CENTRES)
    assert np.isfinite(m).all(), "every reference order has to be placed"
    assert np.array_equal(m, np.arange(len(m)) + _M_REDDEST), \
        "the reference block is m = 41 (reddest) up to 93 (bluest), unbroken"


def test_order_numbers_survive_an_order_missing_from_the_middle():
    """The gap regression."""
    full = grating.order_numbers(_CENTRES)
    gap_at = 25
    kept = [c for i, c in enumerate(_CENTRES) if i != gap_at]
    m = grating.order_numbers(kept)
    expected = np.delete(full, gap_at)
    assert np.array_equal(m, expected), \
        "m shifted by %s past the gap" % np.unique(m - expected)


def test_order_numbers_of_healthy_orders_are_unmoved_by_a_diverged_neighbour():
    """The runaway regression."""
    full = grating.order_numbers(_CENTRES)
    hurt = list(_CENTRES)
    hurt[10] = 1.0e7
    m = grating.order_numbers(hurt)
    healthy = np.arange(len(hurt)) != 10
    assert np.array_equal(m[healthy], full[healthy]), \
        "a diverged order moved its neighbours by %s" \
        % np.unique(m[healthy] - full[healthy])


def test_order_numbers_refuses_to_place_a_diverged_order():
    """No integer is better than a wrong one:"""
    hurt = list(_CENTRES)
    hurt[10] = 1.0e7
    hurt[20] = 0.5 * (_CENTRES[20] + _CENTRES[21])   # halfway to its neighbour
    m = grating.order_numbers(hurt)
    assert not np.isfinite(m[10]), "a 10^7 A centre was given an order number"
    assert not np.isfinite(m[20]), \
        "an order halfway between two orders was placed on one of them"


def test_order_numbers_follow_the_input_order_not_the_sorted_one():
    """The result indexes the caller's list, which is in detector order, not
    wavelength order."""
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(_CENTRES))
    shuffled = np.asarray(_CENTRES)[perm]
    m = grating.order_numbers(shuffled)
    assert np.array_equal(m, grating.order_numbers(_CENTRES)[perm])


def test_order_numbers_honours_the_valid_mask_for_the_scale():
    """`valid` keeps an order from setting K."""
    hurt = list(_CENTRES)
    hurt[3] = 6.0e6
    valid = np.ones(len(hurt), bool)
    valid[3] = False
    m = grating.order_numbers(hurt, valid=valid)
    healthy = np.arange(len(hurt)) != 3
    assert np.array_equal(m[healthy], grating.order_numbers(_CENTRES)[healthy])


def test_order_numbers_returns_all_nan_on_degenerate_input():
    for bad in ([], [np.nan] * 20, [0.0] * 20, [-5000.0] * 20):
        m = grating.order_numbers(bad)
        assert len(m) == len(bad)
        assert not np.isfinite(m).any(), bad


def test_fit_grating_recovers_a_quadratic_in_m_exactly():
    m = np.arange(41.0, 94.0)
    wc = (355981.0 + 0.5 * m - 0.002 * m ** 2) / m
    disp = (-140.0 - 0.1 * m) / m ** 2
    model = grating.fit_grating(m, wc, disp)
    assert np.allclose(np.polyval(model["p_wl"], m), m * wc)
    assert np.allclose(np.polyval(model["p_disp"], m), disp * m ** 2)
    assert model["scatter_wl"] < 1e-6 and model["scatter_disp"] < 1e-6


def test_fit_grating_scatter_tracks_the_noise_it_was_given():
    """`scatter_wl` sets the tolerance every order is then judged against, so
    it has to measure the spread of the orders rather than anything else."""
    m = np.arange(41.0, 94.0)
    rng = np.random.default_rng(5)
    wc = 355981.0 / m
    for sigma in (1.0, 10.0):
        noisy = (355981.0 + rng.normal(0.0, sigma, m.size)) / m
        got = grating.fit_grating(m, noisy, -140.0 / m ** 2)["scatter_wl"]
        assert 0.4 * sigma < got < 2.5 * sigma, (sigma, got)
    assert grating.fit_grating(m, wc, -140.0 / m ** 2)["scatter_wl"] < 1e-6


def test_enforce_invariant_leaves_a_consistent_night_alone():
    orders = _real_orders()
    before = [o.wl.copy() for o in orders]
    assert grating.enforce_invariant(orders) == 0
    assert all(np.array_equal(o.wl, b) for o, b in zip(orders, before))
    assert all(o.dispersion_ok for o in orders)


def test_enforce_invariant_restores_a_stray_zero_point():
    """The one thing the module is for:"""
    orders = _real_orders()
    stray = 20
    truth = orders[stray].wl.copy()
    orders[stray].wl = orders[stray].wl + 3.0

    assert grating.enforce_invariant(orders) == 1
    err = float(np.max(np.abs(orders[stray].wl - truth)))
    assert err < 1.0, "the stray is still %.2f A out after the refit" % err


def test_enforce_invariant_touches_only_the_stray():
    """The regression that mattered:"""
    orders = _real_orders()
    orders[10].wl = orders[10].wl * 30.0
    before = {o.id: o.wl.copy() for o in orders}

    grating.enforce_invariant(orders)

    rewritten = [o.id for o in orders if not np.array_equal(o.wl, before[o.id])]
    assert rewritten == [], "healthy orders rewritten: %s" % rewritten


def test_enforce_invariant_drops_a_diverged_order_instead_of_replacing_its_scale():
    """Its centre is not one order's spacing from anything, so there is no
    telling which order to restore it to."""
    orders = _real_orders()
    orders[10].wl = orders[10].wl * 30.0
    before = orders[10].wl.copy()

    grating.enforce_invariant(orders)

    assert not orders[10].dispersion_ok, "a diverged order was left usable"
    assert np.array_equal(orders[10].wl, before), \
        "a diverged order was refit to a guessed position"
    assert all(o.dispersion_ok for o in orders if o.id != 10)


def test_enforce_invariant_flags_a_non_monotonic_order():
    """A relation that folds inside the detector has the wrong shape, not the
    wrong scale, so no rescaling repairs it."""
    orders = _real_orders()
    folded = 30
    x = np.arange(len(orders[folded].wl), dtype=float)
    disp = _DISPERSIONS[folded]
    period = len(x) / 8.0
    wobble = 2.0 * abs(disp) * period / (2 * np.pi)
    orders[folded].wl = orders[folded].wl + wobble * np.sin(2 * np.pi * x / period)

    grating.enforce_invariant(orders)

    assert not orders[folded].dispersion_ok, "a folded order was left usable"
    assert all(o.dispersion_ok for o in orders if o.id != folded)


def _run_verbose(orders, **kw):
    """`enforce_invariant`'s report, which is all the user sees of it."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        n = grating.enforce_invariant(orders, verbose=True, **kw)
    return n, buf.getvalue()


def test_enforce_invariant_reports_a_consistent_night():
    n, out = _run_verbose(_real_orders())
    assert n == 0
    assert "all 53 orders consistent" in out, out
    assert "m*lambda = 3559" in out, out


def test_enforce_invariant_reports_the_order_it_corrected():
    orders = _real_orders()
    orders[20].wl = orders[20].wl + 3.0
    n, out = _run_verbose(orders)
    assert n == 1
    assert "order 20 off the grating relation" in out, out
    assert "scale restored" in out, out
    assert "consistent" not in out, "it claimed the night was clean anyway"


def test_enforce_invariant_reports_an_order_it_could_not_place():
    orders = _real_orders()
    orders[10].wl = orders[10].wl * 30.0
    n, out = _run_verbose(orders)
    assert "order 10 cannot be placed" in out, out
    assert "consistent" not in out, \
        "an unplaceable order must not be reported as a clean night"


def test_enforce_invariant_reports_a_non_monotonic_order():
    orders = _real_orders()
    x = np.arange(len(orders[30].wl), dtype=float)
    period = len(x) / 8.0
    wobble = 2.0 * abs(_DISPERSIONS[30]) * period / (2 * np.pi)
    orders[30].wl = orders[30].wl + wobble * np.sin(2 * np.pi * x / period)
    n, out = _run_verbose(orders)
    assert "order 30 dispersion is not monotonic" in out, out


def test_order_numbers_ignores_a_valid_mask_that_leaves_too_little():
    """A mask that excludes almost everything cannot set the scale, so it is
    dropped rather than obeyed into a meaningless answer."""
    valid = np.zeros(len(_CENTRES), bool)
    valid[:2] = True
    m = grating.order_numbers(_CENTRES, valid=valid)
    assert np.array_equal(m, grating.order_numbers(_CENTRES))


def test_enforce_invariant_does_nothing_with_too_few_orders():
    """Below `min_orders` there is nothing to measure the relation from, and a
    handful of orders must not be talked into agreeing with each other."""
    orders = _real_orders()[:6]
    before = [o.wl.copy() for o in orders]
    assert grating.enforce_invariant(orders) == 0
    assert all(np.array_equal(o.wl, b) for o, b in zip(orders, before))


def test_enforce_invariant_is_not_confused_by_a_gap_in_the_order_list():
    """Unsolved orders never reach here, so holes are the normal case."""
    orders = _real_orders(skip=(0, 17, 18, 40))
    before = [o.wl.copy() for o in orders]
    assert grating.enforce_invariant(orders) == 0
    assert all(np.array_equal(o.wl, b) for o, b in zip(orders, before))
    assert all(o.dispersion_ok for o in orders)


def _synthetic_arc(line_px, npix=2048, sigma=1.6):
    """An arc with a Gaussian line at each position, on a low pedestal."""
    x = np.arange(npix) + 1.0
    arc = np.full(npix, 0.02)
    for c in line_px:
        arc += np.exp(-0.5 * ((x - c) / sigma) ** 2)
    return arc


def test_idcomp_set_is_chosen_by_the_night_and_not_by_the_default():
    assert select_idcomp_dir("2024-09-01").endswith("idcomp_2307")
    assert select_idcomp_dir("2025-09-03").endswith("idcomp_2307")
    assert select_idcomp_dir("2026-08-29").endswith("idcomp_2026")
    # a full timestamp works as well as a bare date
    assert select_idcomp_dir("2026-08-29T22:19:09").endswith("idcomp_2026")
    # and the boundary is where it says it is
    assert select_idcomp_dir("2025-12-31").endswith("idcomp_2307")
    assert select_idcomp_dir("2026-01-01").endswith("idcomp_2026")


def test_dispersion_shift_recovers_a_drift_larger_than_the_fit_window():
    rng = np.random.default_rng(0)
    true_px = np.sort(rng.uniform(60, 1990, 22))
    arc = _synthetic_arc(true_px)
    seeds = true_px - 14.0
    shift, residual, quality = solve_dispersion_shift(seeds, arc)
    assert abs(shift - 14.0) < 0.3
    assert residual < 0.5
    assert quality > 2


def test_dispersion_shift_is_zero_when_the_seeds_already_match():
    rng = np.random.default_rng(1)
    true_px = np.sort(rng.uniform(60, 1990, 22))
    arc = _synthetic_arc(true_px)
    shift, residual, _ = solve_dispersion_shift(true_px, arc)
    assert abs(shift) < 0.2
    assert residual < 0.5


def test_dispersion_shift_gives_up_rather_than_guessing():
    # too few seeds to place anything: return no shift, not a random one
    arc = _synthetic_arc([100.0, 400.0, 900.0])
    shift, residual, _ = solve_dispersion_shift(np.array([90.0, 390.0]), arc)
    assert shift == 0.0
    assert np.isnan(residual)


class _FakeOrder:
    def __init__(self, comparison, pixel_y_cen):
        self.comparison = comparison
        self.pixel_y_cen = pixel_y_cen
        self.id = int(pixel_y_cen)


def test_dispersion_shifts_replace_an_order_that_disagrees_with_the_detector():
    rng = np.random.default_rng(2)
    orders, linelists, avg_aps, pairs = [], {}, [], []
    for i in range(8):
        true_px = np.sort(rng.uniform(60, 1990, 20))
        drift = 10.0 + 0.5 * i                     # a smooth trend
        arc = _synthetic_arc(true_px)
        orders.append(_FakeOrder(arc, 800.0 + 15.0 * i))
        table = np.zeros((len(true_px), 6))
        table[:, 0] = true_px - drift
        avg_aps.append(800.0 + 15.0 * i)
        linelists[avg_aps[i]] = table
        pairs.append((i, i))
    shifts = solve_dispersion_shifts(pairs, orders, linelists,
                                     np.array(avg_aps))
    assert len(shifts) == 8
    for i in range(8):
        assert abs(shifts[i] - (10.0 + 0.5 * i)) < 0.4


def test_dispersion_shifts_returns_nothing_when_no_order_is_measurable():
    orders = [_FakeOrder(np.full(2048, 0.02), 900.0)]
    table = np.zeros((3, 6))
    table[:, 0] = [100.0, 400.0, 900.0]
    shifts = solve_dispersion_shifts([(0, 0)], orders, {900.0: table},
                                     np.array([900.0]))
    assert shifts == {}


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
    out, applied = blazes_for_orders(wls, flats, sci, ids=ids)
    assert applied
    for b in out:
        if b is None:
            continue
        good = b[np.isfinite(b)]
        # a bright flat records the blaze, so only the mismatch is left
        assert 0.5 < good.min() and good.max() < 1.5


def test_residual_false_restores_the_old_faint_flat_only_behaviour():
    wls, flats, sci, ids = _blaze_orders()
    _, applied = blazes_for_orders(wls, flats, sci, ids=ids, residual=False)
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


def test_resample_variance_matches_the_overlap_weights_of_the_flux_rebin():
    """Variance under a rebin is sum(a^2 var), not sum(a var)."""
    wave_in = np.linspace(5000.0, 5100.0, 2000)
    wave_out = np.linspace(5005.0, 5095.0, 1300)
    rng = np.random.default_rng(3)
    var_in = rng.uniform(0.5, 2.0, len(wave_in))

    got = resample_variance(wave_out, wave_in, var_in)

    ein, eout = _bin_edges(wave_in), _bin_edges(wave_out)
    for k in (0, 17, 650, len(wave_out) - 1):
        overlap = np.clip(np.minimum(ein[1:], eout[k + 1])
                          - np.maximum(ein[:-1], eout[k]), 0.0, None)
        a = overlap / overlap.sum()
        assert np.isclose(got[k], np.sum(np.square(a) * var_in))


def test_resampling_sigma_as_a_flux_overstates_the_error():
    """Pushing sigma through the flux resampler overestimates it."""
    wave_in = np.linspace(5000.0, 5100.0, 2000)
    wave_out = np.linspace(5005.0, 5095.0, 1300)
    sigma_in = np.full(len(wave_in), 1.0)

    as_flux = resample(wave_out, wave_in, sigma_in, fill=0.0)
    as_variance = np.sqrt(resample_variance(wave_out, wave_in,
                                            np.square(sigma_in)))

    mid = slice(20, -20)
    assert np.allclose(as_flux[mid], 1.0, atol=1e-6)
    assert np.median(as_flux[mid] / as_variance[mid]) > 1.2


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

    g, rn = measure_detector_noise(flats, biases, gain_hdr=2.0,
                                   read_noise_hdr=10.0)

    assert abs(g - gain) < 0.1 * gain
    assert abs(rn / g - read_adu) < 0.3 * read_adu


def test_measure_detector_noise_falls_back_to_the_header():
    assert measure_detector_noise([np.zeros((4, 4))], None, gain_hdr=2.0,
                                  read_noise_hdr=10.0) == (2.0, 10.0)


def test_science_error_scales_as_sqrt_flux_not_as_a_flat_continuum_level():
    """A line core must be quoted a smaller absolute error than the
    continuum beside it."""
    n = 400
    o = SpectralOrder(1)
    flat = np.full(n, 10000.0)
    profile = np.ones(n)
    profile[180:220] = 0.4                       # an absorption line
    counts = 5000.0 * profile
    o.flat = flat.copy()
    o.bias = np.zeros(n)
    o.science = counts.copy()
    o.science_var = counts / 1.4                 # pure photon noise, gain 1.4
    o.apply_corrections(fixed_pattern=0.0)

    core, cont = slice(190, 210), slice(300, 380)
    ratio = np.median(o.science_err[core]) / np.median(o.science_err[cont])
    assert abs(ratio - np.sqrt(0.4)) < 0.02, \
        "quoted error should fall as sqrt(flux) into the line, got %.3f" % ratio


def _flat_order(n=400, flat_level=1000.0, science=2000.0, flat_var=None,
                pattern=None):
    o = SpectralOrder(1)
    flat = np.full(n, flat_level)
    if pattern is not None:
        flat = flat * pattern
    o.flat = flat
    o.bias = np.zeros(n)
    o.science = np.full(n, science) * (1.0 if pattern is None else pattern)
    o.science_var = np.zeros(n)                  # isolate the pattern term
    o.flat_var = None if flat_var is None else np.full(n, flat_var)
    return o


def test_fixed_pattern_term_is_proportional_to_the_flux():
    """With no pixel flat to divide by, the whole pattern is an error."""
    o = _flat_order()
    o.apply_corrections(fixed_pattern=0.01, pixel_flat=False)

    assert np.allclose(o.science_err, 0.01 * 2.0)


def test_pixel_flat_divides_the_response_out_when_the_flat_is_noiseless():
    """A perfect pixel flat removes the pattern from flux and error."""
    rng = np.random.default_rng(5)
    pattern = 1.0 + rng.normal(0.0, 0.01, 400)
    o = _flat_order(flat_var=1e-12, pattern=pattern)
    o.apply_corrections(fixed_pattern=0.01, pixel_flat=True)

    assert np.allclose(o.science, 2.0, rtol=1e-4), \
        "the pattern should divide out of the flux"
    assert np.median(o.science_err) < 0.01 * 0.01 * 2.0


def test_pixel_flat_turns_itself_off_when_the_flat_is_too_faint():
    """A flat whose noise swamps the response is left smoothed."""
    rng = np.random.default_rng(6)
    pattern = 1.0 + rng.normal(0.0, 0.01, 400)
    # flat noise 20x the response it is meant to measure
    o = _flat_order(flat_var=(0.2 * 1000.0) ** 2, pattern=pattern)
    o.apply_corrections(fixed_pattern=0.01, pixel_flat=True)

    assert np.max(np.abs(o.pixel_flat_weight)) < 0.01
    assert abs(np.median(o.science_err) / (0.01 * 2.0) - 1.0) < 0.05


def test_pixel_flat_shrinkage_never_makes_the_error_worse():
    """The shrunk estimator beats both extremes at every flat brightness."""
    p = 0.01
    for rel in (0.001, 0.003, 0.01, 0.03, 0.1, 1.0):
        o = _flat_order(flat_var=(rel * 1000.0) ** 2)
        o.apply_corrections(fixed_pattern=p, pixel_flat=True)
        got = float(np.median(o.science_err)) / 2.0
        expected = p * rel / np.sqrt(p ** 2 + rel ** 2)
        assert abs(got - expected) < 0.05 * expected
        assert got <= p * 1.001


def _halved_order(n=2000, level=8000.0, pattern_amp=0.002, flat_noise=0.001,
                  seed=0):
    """An order whose flat carries a known response through known noise."""
    rng = np.random.default_rng(seed)
    resp = 1.0 + rng.normal(0.0, pattern_amp, n)
    o = SpectralOrder(1)
    o.bias = np.zeros(n)
    # each half is its own average of exposures, so its noise is independent
    o.flat_half1 = level * resp * (1 + rng.normal(0, flat_noise * np.sqrt(2), n))
    o.flat_half2 = level * resp * (1 + rng.normal(0, flat_noise * np.sqrt(2), n))
    o.flat = 0.5 * (o.flat_half1 + o.flat_half2)
    o.science = np.full(n, 2.0) * o.flat
    o.science_var = np.zeros(n)
    return o, resp


def test_half_flat_covariance_recovers_the_response_and_the_noise():
    """Covariance is the response, scatter is response plus noise."""
    o, _ = _halved_order(pattern_amp=0.004, flat_noise=0.002)
    p, sigma = o._pattern_and_noise(np.asarray(o.flat, float), 25, 0.0026)

    assert abs(p - 0.004) < 0.25 * 0.004
    assert abs(sigma - 0.002) < 0.25 * 0.002


def test_half_flat_covariance_reports_nothing_when_there_is_nothing():
    """A flat with no response at all must not manufacture one out of noise."""
    o, _ = _halved_order(pattern_amp=0.0, flat_noise=0.02, seed=4)
    p, sigma = o._pattern_and_noise(np.asarray(o.flat, float), 25, 0.0026)

    assert p == 0.0, "found a %.4f response in a flat that has none" % p
    assert abs(sigma - 0.02) < 0.25 * 0.02


def test_pixel_flat_removes_the_response_it_can_measure():
    """A well-measured response comes out of the flux and the error."""
    o, resp = _halved_order(pattern_amp=0.004, flat_noise=0.0005, seed=1)
    o.apply_corrections(fixed_pattern=0.0026, pixel_flat=True)

    assert o.pixel_flat_weight > 0.9
    left = np.std(o.science / 2.0 - 1.0)
    assert left < 0.3 * 0.004, "the response is still in the flux (%.5f)" % left
    assert np.median(o.science_err) / 2.0 < 0.4 * 0.004


def test_pixel_flat_leaves_a_flat_it_cannot_measure_alone():
    """A flat too noisy to see its own response must not be divided by."""
    from scipy.ndimage import median_filter
    o, _ = _halved_order(pattern_amp=0.002, flat_noise=0.05, seed=2)
    o.apply_corrections(fixed_pattern=0.0026, pixel_flat=True)
    smoothed = o.flat.copy()                      # what it divided by

    assert o.pixel_flat_weight < 0.05
    o2, _ = _halved_order(pattern_amp=0.002, flat_noise=0.05, seed=2)
    o2.apply_corrections(fixed_pattern=0.0026, pixel_flat=False)
    assert np.allclose(o.science, o2.science, rtol=1e-6)
    assert np.allclose(smoothed, o2.flat)
    assert abs(np.median(o.science_err) / 2.0 - 0.0026) < 0.2 * 0.0026
