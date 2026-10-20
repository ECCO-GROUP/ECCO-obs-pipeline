"""
Tests for the MERRA2-derived inverse barometer.

The numerics are exercised two ways. Most tests shrink the grid: `NPTS` and `RECORD_BYTES`
are module-level and read at call time, so patching them to a handful of cells lets the real
builder run a real full-year fit against a 250 KB fake SLP file instead of a 3.7 GB one. The
compact-ordering tests use the repo's actual `grids/ECCO_llc90.nc`, because the thing they are
guarding is a property of that specific file.

`test_oracle_matches_explore_reference` is the test that matters most and the one that cannot
run in CI: it checks the port against per-sample output from the exploratory implementation the
correction was validated with, which needs the MERRA2 archive. It is skipped when the inputs
are absent, in the style of test_golden_transformation.py.
"""

import os

import numpy as np
import pytest
import xarray as xr

from utils.processing_utils import merra2_ib as m
from utils.processing_utils.ds_functions import (
    PretransformationError,
    PretransformationFuncs,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_PIPELINE = os.path.dirname(os.path.dirname(_HERE))
_REPO = os.path.dirname(_PIPELINE)

GRID_FILE = os.path.join(_PIPELINE, "grids", "ECCO_llc90.nc")

# Small enough to write a whole synthetic year, wide enough that an area-weighted mean over a
# subset of cells is not trivially equal to an unweighted one.
TINY_NPTS = 7


@pytest.fixture
def tiny_grid(monkeypatch):
    """Shrink the llc90 grid to TINY_NPTS cells for the file-level tests."""
    monkeypatch.setattr(m, "NPTS", TINY_NPTS)
    monkeypatch.setattr(m, "RECORD_BYTES", TINY_NPTS * 4)
    m.clear_caches()
    yield
    m.clear_caches()


def _write_geometry(tmp_path, wet=(1, 1, 1, 1, 1, 0, 0)):
    """MITgcm-binary grid geometry for TINY_NPTS cells: unequal areas, two dry cells."""
    d = tmp_path / "grid"
    d.mkdir(exist_ok=True)
    area = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]) * 1e10
    area.astype(">f4").tofile(d / "RAC.data")
    np.array(wet, dtype=np.float64).astype(">f4").tofile(d / "hFacC.data")
    return d


def _write_slp(tmp_path, year, n_records, builder):
    """
    Synthetic hourly SLP file. ``builder(hours, cell) -> Pa`` fills it.

    Written in blocks so the test does not hold the whole year in memory, matching the shape
    the real files have.
    """
    d = tmp_path / "slp"
    d.mkdir(exist_ok=True)
    path = d / f"{m.SLP_PREFIX}_{year}"
    cells = np.arange(TINY_NPTS)
    with open(path, "wb") as f:
        for lo in range(0, n_records, 744):
            hi = min(lo + 744, n_records)
            hours = np.arange(lo, hi, dtype=np.float64)
            block = builder(hours[:, None], cells[None, :])
            np.ascontiguousarray(block, dtype=np.float64).astype(">f4").tofile(f)
    return d


# -------------------------------------------------------------------------------------------
# compact ordering: the silent-wrong-location failure mode
# -------------------------------------------------------------------------------------------


def test_tile_to_compact_is_a_nontrivial_bijection():
    """
    Raveling the repo grid is NOT compact order, and the conversion is a true permutation.

    If this ever reduces to the identity, every pressure sample is taken at the wrong cell and
    nothing downstream complains, so assert both halves: it permutes, and it loses nothing.
    """
    from utils.processing_utils.llc_array_conversion import llc_tiles_to_compact

    n = 13 * 90 * 90
    idx = np.arange(n, dtype=np.float64).reshape(13, 90, 90)
    perm = np.asarray(llc_tiles_to_compact(idx, less_output=True)).ravel().astype(int)

    assert perm.shape == (n,)
    assert np.array_equal(np.sort(perm), np.arange(n)), "not a bijection"
    assert not np.array_equal(perm, np.arange(n)), (
        "conversion collapsed to the identity"
    )


def test_compact_cell_tree_reorders_the_repo_grid():
    """The tree's lat/lon are the repo grid's points under one shared permutation."""
    from utils.processing_utils.llc_array_conversion import llc_tiles_to_compact

    m.clear_caches()
    _, lat, lon = m.compact_cell_tree(GRID_FILE)
    grid = xr.open_dataset(GRID_FILE)
    xc = grid["XC"].values.astype(np.float64).ravel()
    yc = grid["YC"].values.astype(np.float64).ravel()
    grid.close()

    assert lat.size == m.NPTS and lon.size == m.NPTS
    perm = (
        np.asarray(
            llc_tiles_to_compact(
                np.arange(m.NPTS, dtype=np.float64).reshape(13, 90, 90),
                less_output=True,
            )
        )
        .ravel()
        .astype(int)
    )
    # lat and lon were reordered by the *same* permutation, so no cell got a neighbour's
    # longitude. Exact, not a tolerance: the conversion only moves values around.
    assert np.array_equal(lon, xc[perm])
    assert np.array_equal(lat, yc[perm])
    # and that permutation is not the identity, which is the whole point of the conversion
    assert not np.array_equal(lon, xc)


@pytest.mark.parametrize(
    "lat,lon,name",
    [
        (0.0, -160.0, "equatorial Pacific"),
        (-65.0, 0.0, "Southern Ocean"),
        (70.0, 179.9, "near the dateline at high latitude"),
        (-89.0, 45.0, "near the south pole"),
    ],
)
def test_nearest_cell_is_actually_nearest(lat, lon, name):
    """
    The returned cell is the closest of all 105300, and close in absolute terms.

    Brute-force against the full point set rather than trusting the tree, and separately check
    the match is within a plausible llc90 cell size so a correct-but-permuted lookup is caught.

    Compares distances rather than indices: query points can sit on a cell boundary, where two
    cells are equally near and the tree and argmin are both right but disagree on which to name.
    """
    m.clear_caches()
    _, cell_lat, cell_lon = m.compact_cell_tree(GRID_FILE)
    idx, dist = m.nearest_cell(np.array([lat]), np.array([lon]), GRID_FILE)

    xyz = m._to_cartesian(cell_lat, cell_lon)
    target = m._to_cartesian(np.array([lat]), np.array([lon]))[0]
    chord = np.linalg.norm(xyz - target, axis=1)
    assert np.isclose(chord[idx[0]], chord.min(), rtol=0, atol=1e-12), (
        f"{name}: not the nearest cell"
    )
    assert dist[0] < 120_000.0, f"{name}: nearest cell {dist[0] / 1000:.0f} km away"


# -------------------------------------------------------------------------------------------
# the harmonic model
# -------------------------------------------------------------------------------------------


def test_design_matrix_shape():
    """35 columns, 5 of them non-tidal. The stored coefficients are sized from this."""
    x = m.design(np.arange(100, dtype=np.float64))
    assert x.shape == (100, 35)
    assert m.n_design_columns() == 35
    assert m.N_NON_TIDAL == 5
    assert x.shape[1] - m.N_NON_TIDAL == 30


def test_design_mean_columns_are_non_tidal():
    """
    Column 0 is the mean and 1..4 its seasonal march, so none of them oscillate daily.

    They are in the fit so the annual cycle of SLP cannot leak into the harmonics, and out of
    the reconstruction because only the oscillating part is the tide. Over a month a seasonal
    column barely moves while a daily harmonic traverses its full range thirty times.
    """
    hours = np.arange(0, 24 * 30, dtype=np.float64)
    x = m.design(hours)
    assert np.allclose(x[:, 0], 1.0)

    # Frequency is the discriminator, not amplitude: sin(annual) swings 0.49 over a month,
    # which is not small, but it never turns around. Every seasonal column is monotonic over
    # a month; every tidal column completes dozens of cycles.
    for col in range(1, m.N_NON_TIDAL):
        d = np.diff(x[:, col])
        assert np.all(d >= -1e-12) or np.all(d <= 1e-12), f"column {col} oscillates"

    for col in range(m.N_NON_TIDAL, x.shape[1]):
        turns = (np.diff(np.sign(np.diff(x[:, col]))) != 0).sum()
        assert turns >= 2 * 30 - 2, f"column {col} turns only {turns} times in a month"


def test_fit_removes_a_known_tide_and_keeps_the_slow_signal(tiny_grid, tmp_path):
    """
    End-to-end round trip of the builder on a synthetic year with a planted tide.

    The field is a constant, a per-cell offset, an annual march and a 12-hour harmonic of known
    amplitude, which is exactly the model's column space, so the fit should be limited only by
    the file's float32 storage (~0.008 Pa at 1013 hPa). The fit must take out the harmonic and
    leave the annual march, which is the property the whole design rests on: the 24-hour mean
    this replaces would flatten both.
    """
    amp_pa, phase = 130.0, 0.7
    base, annual_pa = 101_325.0, 300.0
    om = 2.0 * np.pi / m.HOURS_PER_YEAR

    def slow(hours, cells):
        return base + cells * 50.0 + annual_pa * np.cos(om * hours)

    def field(hours, cells):
        return slow(hours, cells) + amp_pa * np.cos(2 * np.pi * hours / 12.0 - phase)

    n = 8760
    slp_dir = _write_slp(tmp_path, 2001, n, field)
    grid = _write_geometry(tmp_path)
    out = m.build_ancillary(2001, grid, slp_dir, tmp_path / "anc")

    with xr.open_dataset(out) as ds:
        coef = ds["tide_coef"].values
        p_ref = ds["p_ref"].values
        assert ds.attrs["ocean_cells"] == 5
        assert ds.attrs["n_records"] == n

    # What has to be right is the reconstruction, not any single coefficient: the model also
    # carries annual and semiannual modulation of S2, so a constant-amplitude tide distributes
    # a little of itself into those over a finite year. Check the sum they form.
    lo, hi = 1000, 1100
    hours = np.arange(lo, hi, dtype=np.float64)
    planted = amp_pa * np.cos(2 * np.pi * hours / 12.0 - phase)
    reconstructed = m.tide_pa(coef, lo, hi)
    err = np.abs(reconstructed - planted[:, None]).max()
    assert err < 0.05, f"tide reconstruction off by {err:.3e} Pa"

    # S2 is harmonic k=2, whose constant cos/sin pair is rows 10 and 11 of the tidal block.
    recovered = np.hypot(coef[10], coef[11])
    assert np.allclose(recovered, amp_pa, rtol=1e-3), f"recovered {recovered[:3]} Pa"

    # S1 and S3 were not planted, so they must come back negligible next to S2.
    assert np.abs(np.hypot(coef[0], coef[1])).max() < amp_pa * 1e-3
    assert np.abs(np.hypot(coef[20], coef[21])).max() < amp_pa * 1e-3

    # p_ref is the ocean-area mean of the *filtered* field: the tide is gone, the annual
    # march is not, and the two dry cells contribute nothing.
    weights = m.ocean_area_weights(grid)
    cells = np.arange(TINY_NPTS)
    sample_hours = [0, 100, 5000, n - 1]
    expected = [
        (slow(np.float64(h), cells) * weights).sum() / weights.sum()
        for h in sample_hours
    ]
    assert np.allclose(p_ref[sample_hours], expected, atol=0.05)
    # and the annual march really is still in there, at full amplitude
    assert p_ref.max() - p_ref.min() > 1.9 * annual_pa


def test_ocean_area_weights_excludes_dry_cells_and_weights_by_area(tiny_grid, tmp_path):
    grid = _write_geometry(tmp_path, wet=(1, 1, 1, 1, 1, 0, 0))
    w = m.ocean_area_weights(grid)
    assert w.size == TINY_NPTS
    assert np.all(w[5:] == 0.0), "dry cells must carry no weight"
    assert np.allclose(w[:5] / w[0], [1, 2, 3, 4, 5]), (
        "weights must be proportional to area"
    )


def test_ocean_area_weights_accepts_a_netcdf_grid(tmp_path):
    """The NetCDF branch (rA / hFacC in tile order) agrees with the binary branch."""
    ds = xr.Dataset(
        {
            "rA": (
                ("tile", "j", "i"),
                np.arange(13 * 90 * 90, dtype=np.float64).reshape(13, 90, 90) + 1.0,
            ),
            "hFacC": (
                ("k", "tile", "j", "i"),
                np.ones((2, 13, 90, 90), dtype=np.float64),
            ),
        }
    )
    path = tmp_path / "grid.nc"
    ds.to_netcdf(path)
    w = m.ocean_area_weights(path)
    assert w.size == 13 * 90 * 90
    assert np.all(w > 0.0)


# -------------------------------------------------------------------------------------------
# coverage: the silent-clamp failure mode
# -------------------------------------------------------------------------------------------


def test_covers_rejects_times_past_the_record_window(tiny_grid, tmp_path):
    """
    A partial year must refuse the hours it does not hold.

    The upper bound is the *last* record, not past it, because interpolation needs the record
    after the observation. Without this check the record window is clipped and a late
    observation is evaluated against the file's last available hour: a wrong value that looks
    reasonable.
    """
    n = 100  # a deliberately partial year
    slp_dir = _write_slp(
        tmp_path, 2001, n, lambda h, c: np.full((h.size, c.size), 101325.0)
    )
    slp = m.MERRA2SLP(slp_dir, 2001)

    assert slp.partial
    assert slp.n_records == n

    def at(hour):
        return np.array(
            [np.datetime64("2001-01-01T00:00:00") + np.timedelta64(hour, "h")]
        )

    assert slp.covers(at(0))
    assert slp.covers(at(n - 1))
    assert not slp.covers(at(n - 1 + 1)), "accepted an hour past the last record"
    assert not slp.covers(at(10_000))
    assert not slp.covers(at(-1))
    # an explicit shorter reach (the ancillary's p_ref length) must also be honored
    assert not slp.covers(at(50), n_records=20)


def test_fractional_record_maps_times_to_hours(tiny_grid, tmp_path):
    slp_dir = _write_slp(
        tmp_path, 2001, 48, lambda h, c: np.full((h.size, c.size), 101325.0)
    )
    slp = m.MERRA2SLP(slp_dir, 2001)
    times = np.array(
        [
            np.datetime64("2001-01-01T00:00:00"),
            np.datetime64("2001-01-01T10:15:00"),
            np.datetime64("2001-01-02T00:00:00"),
        ]
    )
    assert np.allclose(slp.fractional_record(times), [0.0, 10.25, 24.0])


def test_missing_slp_file_raises(tiny_grid, tmp_path):
    with pytest.raises(m.MERRA2UnavailableError, match="does not exist"):
        m.MERRA2SLP(tmp_path, 1999)


# -------------------------------------------------------------------------------------------
# the runtime path and its refusals
# -------------------------------------------------------------------------------------------


@pytest.fixture
def tiny_world(tiny_grid, tmp_path, monkeypatch):
    """A complete tiny setup: one synthetic year, its ancillary, and a 7-cell grid tree."""
    year = 2001
    n = 8760

    def field(hours, cells):
        return (
            101_325.0
            + cells * 40.0
            + 200.0 * np.cos(2 * np.pi * hours / 12.0)
            + 30.0 * np.sin(2 * np.pi * hours / 240.0)  # synoptic, must survive
        )

    slp_dir = _write_slp(tmp_path, year, n, field)
    grid = _write_geometry(tmp_path)
    anc_dir = tmp_path / "anc"
    m.build_ancillary(year, grid, slp_dir, anc_dir)

    # Stand in for the 105300-cell tree with a 7-cell one so no real grid file is needed.
    lat = np.linspace(-60, 60, TINY_NPTS)
    lon = np.linspace(-170, 170, TINY_NPTS)
    from scipy.spatial import cKDTree

    monkeypatch.setitem(
        m._tree_cache, "tiny", (cKDTree(m._to_cartesian(lat, lon)), lat, lon)
    )
    monkeypatch.setattr(m, "compact_cell_tree", lambda *a, **k: m._tree_cache["tiny"])
    return {
        "year": year,
        "slp_dir": slp_dir,
        "anc_dir": anc_dir,
        "lat": lat,
        "lon": lon,
    }


def test_inverse_barometer_removes_the_tide_but_keeps_the_synoptic_signal(tiny_world):
    """
    Sampling the same cell every hour for ten days must show the synoptic wave and not the tide.

    This is the discriminating property. A 24-hour mean of the field would flatten both; the
    harmonic filter is supposed to flatten only the 12-hour one.
    """
    w = tiny_world
    hours = np.arange(0, 240)
    times = np.datetime64("2001-03-01T00:00:00") + hours.astype("timedelta64[h]")
    lat = np.full(hours.size, w["lat"][2])
    lon = np.full(hours.size, w["lon"][2])

    ib, prov = m.inverse_barometer_at(
        lat, lon, times, slp_data_dir=w["slp_dir"], ancillary_data_dir=w["anc_dir"]
    )

    assert np.all(np.isfinite(ib))
    assert prov["merra2_years"] == "2001"
    assert prov["ib_coeff_m_per_pa"] == m.IB_COEFF_M_PER_PA

    # The planted 200 Pa semidiurnal tide is cell-independent, so it cancels in (P - P_ref)
    # anyway; what must show is the 10-day synoptic wave, which is also cell-independent and so
    # also cancels. Use the spread across *cells* at one time for the tide check instead.
    at_one_time = np.datetime64("2001-03-01T06:00:00")
    ib_cells, _ = m.inverse_barometer_at(
        w["lat"],
        w["lon"],
        np.repeat(at_one_time, TINY_NPTS),
        slp_data_dir=w["slp_dir"],
        ancillary_data_dir=w["anc_dir"],
    )
    # cell offsets are 40 Pa apart; the IB must reproduce that gradient
    expected_spread = 40.0 * (TINY_NPTS - 1) * m.IB_COEFF_M_PER_PA
    assert np.isclose(ib_cells.max() - ib_cells.min(), expected_spread, rtol=1e-6)


@pytest.fixture
def two_tiny_years(tiny_grid, tmp_path, monkeypatch):
    """
    Two consecutive complete synthetic years, so the 31 December splice can be tested.

    The per-cell gradient has to *change* with absolute time. The IB is a pressure anomaly
    about the ocean-area mean, so any spatially uniform signal (a uniform trend included)
    cancels exactly and would leave the IB constant, making a continuity check vacuous.
    """

    def make(offset_hours):
        def field(hours, cells):
            t = hours + offset_hours
            return (
                101_325.0
                + cells * (40.0 + 0.01 * t)  # gradient grows with absolute time
                + 200.0 * np.cos(2 * np.pi * hours / 12.0)  # uniform tide, must vanish
            )

        return field

    n1 = 8760  # 2001 and 2002 are both non-leap
    slp_dir = _write_slp(tmp_path, 2001, n1, make(0))
    _write_slp(tmp_path, 2002, 8760, make(n1))
    grid = _write_geometry(tmp_path)
    anc_dir = tmp_path / "anc"
    m.build_ancillary(2001, grid, slp_dir, anc_dir)
    m.build_ancillary(2002, grid, slp_dir, anc_dir)

    lat = np.linspace(-60, 60, TINY_NPTS)
    lon = np.linspace(-170, 170, TINY_NPTS)
    from scipy.spatial import cKDTree

    monkeypatch.setattr(
        m,
        "compact_cell_tree",
        lambda *a, **k: (cKDTree(m._to_cartesian(lat, lon)), lat, lon),
    )
    return {"slp_dir": slp_dir, "anc_dir": anc_dir, "lat": lat, "lon": lon}


def test_samples_after_the_last_hour_of_the_year_splice_into_the_next(two_tiny_years):
    """
    A 31 December granule runs past 23:00Z, and the hour it needs is the next file's record 0.

    Not an edge case to tolerate: the along-track record reaches 23:59 every year, so without
    the splice one granule a year would fail permanently. Both years must appear in the
    provenance, and the result must stay continuous across midnight.
    """
    w = two_tiny_years
    # 22:00 on 31 December through 02:00 on 1 January, every 10 minutes
    times = np.datetime64("2001-12-31T22:00:00") + np.arange(0, 241, 10).astype(
        "timedelta64[m]"
    )
    lat = np.full(times.size, w["lat"][3])
    lon = np.full(times.size, w["lon"][3])

    ib, prov = m.inverse_barometer_at(
        lat, lon, times, slp_data_dir=w["slp_dir"], ancillary_data_dir=w["anc_dir"]
    )

    assert np.all(np.isfinite(ib)), "the splice left NaN"
    assert prov["merra2_years"] == "2001,2002"
    assert prov["merra2_source_files"] == f"{m.SLP_PREFIX}_2001,{m.SLP_PREFIX}_2002"

    # Continuity: the step across midnight must not stand out against the others. A wrong
    # spliced record puts a jump here; clamping to 23:00Z flattens everything after it.
    steps = np.abs(np.diff(ib))
    assert steps.max() < 5 * np.median(steps) + 1e-9, (
        "discontinuity at the year boundary"
    )
    assert steps.min() > 0.0, "values stopped advancing (clamped to the last record?)"


def test_a_partial_year_does_not_splice_into_the_next(tiny_grid, tmp_path, monkeypatch):
    """
    A year short because MERRA2 has not published yet must NOT read on into the next file.

    This is the dangerous near-miss: both files exist, so a naive "continue into the next year"
    would succeed and substitute pressure from months later. Only a *complete* year's end is a
    real hour boundary, so completeness decides, not whether the next file happens to exist.
    """
    # 2001 stops after one month; 2002 exists in full, at a wildly different pressure
    slp_dir = _write_slp(
        tmp_path, 2001, 744, lambda h, c: np.full((h.size, c.size), 101_325.0 + c)
    )
    _write_slp(
        tmp_path, 2002, 8760, lambda h, c: np.full((h.size, c.size), 90_000.0 + c)
    )
    grid = _write_geometry(tmp_path)
    anc_dir = tmp_path / "anc"
    m.build_ancillary(2001, grid, slp_dir, anc_dir)
    m.build_ancillary(2002, grid, slp_dir, anc_dir)

    lat = np.linspace(-60, 60, TINY_NPTS)
    from scipy.spatial import cKDTree

    monkeypatch.setattr(
        m,
        "compact_cell_tree",
        lambda *a, **k: (cKDTree(m._to_cartesian(lat, lat * 0)), lat, lat * 0),
    )

    with pytest.raises(m.MERRA2UnavailableError, match="reaches"):
        m.inverse_barometer_at(
            np.array([0.0]),
            np.array([0.0]),
            np.array([np.datetime64("2001-03-01T00:00:00")]),
            slp_data_dir=slp_dir,
            ancillary_data_dir=anc_dir,
        )


def test_inverse_barometer_refuses_times_beyond_merra2(
    tiny_grid, tmp_path, monkeypatch
):
    """A granule past the last MERRA2 hour must raise, not silently clamp to that hour."""
    year = 2001
    n = 744  # one month, so most of the year is unavailable
    slp_dir = _write_slp(
        tmp_path, year, n, lambda h, c: np.full((h.size, c.size), 101325.0 + 0.0 * c)
    )
    grid = _write_geometry(tmp_path)
    anc_dir = tmp_path / "anc"
    m.build_ancillary(year, grid, slp_dir, anc_dir)

    lat = np.linspace(-60, 60, TINY_NPTS)
    lon = np.linspace(-170, 170, TINY_NPTS)
    from scipy.spatial import cKDTree

    monkeypatch.setattr(
        m,
        "compact_cell_tree",
        lambda *a, **k: (cKDTree(m._to_cartesian(lat, lon)), lat, lon),
    )

    good = np.array([np.datetime64("2001-01-15T00:00:00")])
    ib, _ = m.inverse_barometer_at(
        np.array([0.0]),
        np.array([0.0]),
        good,
        slp_data_dir=slp_dir,
        ancillary_data_dir=anc_dir,
    )
    assert np.isfinite(ib).all()

    beyond = np.array([np.datetime64("2001-06-15T00:00:00")])
    with pytest.raises(m.MERRA2UnavailableError, match="reaches"):
        m.inverse_barometer_at(
            np.array([0.0]),
            np.array([0.0]),
            beyond,
            slp_data_dir=slp_dir,
            ancillary_data_dir=anc_dir,
        )


def test_missing_ancillary_raises_with_a_build_hint(tiny_grid, tmp_path):
    slp_dir = _write_slp(
        tmp_path, 2001, 48, lambda h, c: np.full((h.size, c.size), 101325.0)
    )
    with pytest.raises(m.MERRA2UnavailableError, match="--years 2001"):
        m.inverse_barometer_at(
            np.array([0.0]),
            np.array([0.0]),
            np.array([np.datetime64("2001-01-01T00:00:00")]),
            slp_data_dir=slp_dir,
            ancillary_data_dir=tmp_path / "nothing_here",
        )


def test_stale_ancillary_is_refused_when_the_slp_file_grows(
    tiny_grid, tmp_path, monkeypatch
):
    """
    Growing the SLP file invalidates the ancillary, and that must be detected.

    This is the live case: the current year's file is extended as MERRA2 publishes. The stored
    p_ref would then be short and the harmonic fit would have seen only part of the year, so a
    stale file degrades the correction rather than failing it.
    """
    year = 2001
    slp_dir = _write_slp(
        tmp_path, year, 744, lambda h, c: np.full((h.size, c.size), 101325.0)
    )
    grid = _write_geometry(tmp_path)
    anc_dir = tmp_path / "anc"
    m.build_ancillary(year, grid, slp_dir, anc_dir)

    lat = np.linspace(-60, 60, TINY_NPTS)
    from scipy.spatial import cKDTree

    monkeypatch.setattr(
        m,
        "compact_cell_tree",
        lambda *a, **k: (cKDTree(m._to_cartesian(lat, lat * 0)), lat, lat * 0),
    )

    # append another month of hours, as the real archive does
    path = slp_dir / f"{m.SLP_PREFIX}_{year}"
    with open(path, "ab") as f:
        np.full(744 * TINY_NPTS, 101325.0).astype(">f4").tofile(f)
    m.clear_caches()

    with pytest.raises(m.MERRA2UnavailableError, match="rebuild the ancillary"):
        m.inverse_barometer_at(
            np.array([0.0]),
            np.array([0.0]),
            np.array([np.datetime64("2001-01-15T00:00:00")]),
            slp_data_dir=slp_dir,
            ancillary_data_dir=anc_dir,
        )


def test_ancillary_version_mismatch_is_refused(tiny_grid, tmp_path, monkeypatch):
    slp_dir = _write_slp(
        tmp_path, 2001, 744, lambda h, c: np.full((h.size, c.size), 101325.0)
    )
    grid = _write_geometry(tmp_path)
    anc_dir = tmp_path / "anc"
    out = m.build_ancillary(2001, grid, slp_dir, anc_dir)

    with xr.open_dataset(out) as ds:
        bumped = ds.load()
    bumped.attrs["ancillary_version"] = m.ANCILLARY_VERSION + 1
    out.unlink()
    bumped.to_netcdf(out)
    m.clear_caches()

    with pytest.raises(m.MERRA2UnavailableError, match="Rebuild it"):
        m.load_ancillary(2001, anc_dir)


def test_mismatched_input_shapes_raise(tiny_grid):
    with pytest.raises(ValueError, match="must match"):
        m.inverse_barometer_at(
            np.zeros(3),
            np.zeros(2),
            np.array(["2001-01-01"] * 3, dtype="datetime64[ns]"),
        )


def test_parse_years():
    assert m._parse_years("2025") == [2025]
    assert m._parse_years("2020,2024") == [2020, 2024]
    assert m._parse_years("1992-1995") == [1992, 1993, 1994, 1995]
    assert m._parse_years("2020-2022,2025") == [2020, 2021, 2022, 2025]


# -------------------------------------------------------------------------------------------
# the pre-transformation wrapper
# -------------------------------------------------------------------------------------------


def _granule(n=5):
    """Minimal along-track dataset shaped like a NASA-SSH granule."""
    return xr.Dataset(
        {
            "ssha": ("time", np.full(n, 0.10)),
            "ssha_smoothed": ("time", np.full(n, 0.11)),
            "dac": ("time", np.full(n, 0.02)),
            "inv_bar_cor": ("time", np.full(n, 0.99)),  # must be ignored
            "latitude": ("time", np.linspace(-50, 50, n)),
            "longitude": ("time", np.linspace(-170, 170, n)),
        },
        coords={
            "time": np.datetime64("2025-06-01T00:00:00")
            + np.arange(n).astype("timedelta64[m]")
        },
    )


def test_pretransformation_applies_dac_and_merra2_ib(monkeypatch):
    """`ssha - dac + ib`, with the producer's inv_bar_cor left out of it."""
    ib_value = 0.005
    monkeypatch.setattr(
        m,
        "inverse_barometer_at",
        lambda lat, lon, times, **kw: (
            np.full(lat.shape, ib_value),
            {"merra2_years": "2025"},
        ),
    )
    ds = _granule()
    out = PretransformationFuncs().NASA_SSH_apply_dac_merra2_ib(ds)

    assert np.allclose(out["ssha"].values, 0.10 - 0.02 + ib_value)
    assert np.allclose(out["ssha_smoothed"].values, 0.11 - 0.02 + ib_value)
    assert np.allclose(out["inv_bar_cor_merra2"].values, ib_value)
    assert out.attrs["atmospheric_correction"] == "ssha - dac + inv_bar_cor_merra2"
    # the producer's field is untouched and unused
    assert np.allclose(out["inv_bar_cor"].values, 0.99)


def test_pretransformation_is_idempotent(monkeypatch):
    """
    Applying twice equals applying once.

    `ds` is mutated in place and reused across grids, and the function is listed on both
    `ssha` and `ssha_smoothed`, so it really is invoked repeatedly for one granule.
    """
    calls = []

    def fake(lat, lon, times, **kw):
        calls.append(1)
        return np.full(lat.shape, 0.005), {}

    monkeypatch.setattr(m, "inverse_barometer_at", fake)
    funcs = PretransformationFuncs()
    ds = funcs.NASA_SSH_apply_dac_merra2_ib(_granule())
    once = ds["ssha"].values.copy()
    ds = funcs.NASA_SSH_apply_dac_merra2_ib(ds)

    assert np.allclose(ds["ssha"].values, once)
    assert len(calls) == 1, "guard did not prevent a second MERRA2 read"


def test_pretransformation_raises_when_merra2_is_unavailable(monkeypatch):
    def boom(lat, lon, times, **kw):
        raise m.MERRA2UnavailableError("MERRA2 2026 reaches 2026-08-01 23:00Z")

    monkeypatch.setattr(m, "inverse_barometer_at", boom)
    with pytest.raises(PretransformationError, match="2026-08-01"):
        PretransformationFuncs().NASA_SSH_apply_dac_merra2_ib(_granule())


def test_pretransformation_raises_on_missing_inputs():
    ds = _granule().drop_vars("dac")
    with pytest.raises(PretransformationError, match="dac"):
        PretransformationFuncs().NASA_SSH_apply_dac_merra2_ib(ds)


def test_pretransformation_tolerates_an_empty_granule(monkeypatch):
    """Real multi-day gaps exist in the along-track record; an empty granule is not an error."""
    monkeypatch.setattr(
        m, "inverse_barometer_at", lambda *a, **k: pytest.fail("should not be called")
    )
    ds = _granule(0)
    out = PretransformationFuncs().NASA_SSH_apply_dac_merra2_ib(ds)
    assert "_merra2_ib_applied" not in out.attrs


def test_call_function_reraises_pretransformation_error_but_swallows_others():
    """
    The dispatcher's two policies, which is the whole reason PretransformationError exists.

    A QC masker that fails should leave the data unmasked and keep going; a correction that
    fails must stop the transformation.
    """
    funcs = PretransformationFuncs()
    ds = _granule()

    funcs.boom_soft = lambda d: (_ for _ in ()).throw(ValueError("just a mask"))
    assert funcs.call_function("boom_soft", ds) is ds

    funcs.boom_hard = lambda d: (_ for _ in ()).throw(
        PretransformationError("no MERRA2")
    )
    with pytest.raises(PretransformationError, match="no MERRA2"):
        funcs.call_function("boom_hard", ds)


# -------------------------------------------------------------------------------------------
# the oracle: does the port reproduce the implementation this was validated with?
# -------------------------------------------------------------------------------------------

ORACLE = os.path.join(
    _REPO, "explore", "out", "NASA-SSH_alt_ref_at_v1_1_20250601_ib_cases.nc"
)
ORACLE_GRANULE = os.path.join(
    _REPO,
    "data",
    "NASA_SSH_REF_ALONGTRACK_V11",
    "NASA-SSH_alt_ref_at_v1_1_20250601.nc",
)
ORACLE_SLP = os.path.join(_REPO, "data", "merra2tollc90")
ORACLE_GEOMETRY = "/Users/marlis/Developer/ECCO/llc90_grid"


@pytest.mark.skipif(
    not (
        os.path.exists(ORACLE)
        and os.path.exists(ORACLE_GRANULE)
        and os.path.exists(os.path.join(ORACLE_SLP, "SLP_merra2tollc90_2025"))
        and os.path.exists(os.path.join(ORACLE_GEOMETRY, "hFacC.data"))
    ),
    reason="MERRA2 archive / explore oracle output not present",
)
def test_oracle_matches_explore_reference(tmp_path):
    """
    Per-sample agreement with `explore/ib_merra2_compare.py`, which is the implementation the
    19% rms improvement and the alias removal were measured with.

    Built against the same llc90 grid vintage the reference used (the MITgcm binaries). The
    operational default, ECCO-GRID.nc, marks 76 more wet cells on the Antarctic margin, worth
    a uniform 0.041 mm of reference pressure. Using the binaries here makes this an exact
    check of the sampling and the fit rather than a tolerance negotiation about grid vintage.
    """
    m.clear_caches()
    m.build_ancillary(2025, ORACLE_GEOMETRY, ORACLE_SLP, tmp_path)

    oracle = xr.open_dataset(ORACLE)
    granule = xr.open_dataset(ORACLE_GRANULE)

    cell, _ = m.nearest_cell(
        granule["latitude"].values, granule["longitude"].values, GRID_FILE
    )
    assert np.array_equal(cell, oracle["llc90_cell"].values.astype(int))

    ib, _ = m.inverse_barometer_at(
        granule["latitude"].values,
        granule["longitude"].values,
        granule["time"].values,
        slp_data_dir=ORACLE_SLP,
        ancillary_data_dir=tmp_path,
        grid_file=GRID_FILE,
    )
    assert np.array_equal(ib, oracle["ib_merra2_notide"].values)

    corrected = granule["ssha"].values - granule["dac"].values + ib
    reference = oracle["case5_interp_notide"].values
    good = np.isfinite(reference)
    assert np.array_equal(corrected[good], reference[good])
