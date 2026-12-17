"""
The native-grid inverse barometer and its fixed air-tide climatology, on a tiny synthetic store.
"""

from datetime import datetime

import numpy as np
import pytest

from merra2 import climatology, config
from utils.processing_utils import merra2_ib as m

AMP, PHASE, BASE = 130.0, 0.7, 101_325.0


def tide(hours):
    return AMP * np.cos(2 * np.pi * hours / 12.0 - PHASE)


def planted(hours, lat2, lon2):
    """A per-cell offset, an annual march, and a 12-hour tide: the model's column space."""
    om = 2 * np.pi / m.HOURS_PER_YEAR
    h = hours[:, None, None]
    return BASE + 3.0 * lat2 + 300.0 * np.cos(om * h) + tide(h) + 0 * lon2


@pytest.fixture
def fitted(tiny_store):
    for year in (2001, 2002):
        tiny_store["write_days"](datetime(year, 1, 1), 365, planted)
    climatology.build((2001, 2002), tiny_store["base"], workers=1)
    return tiny_store


def test_climatology_recovers_a_planted_tide(fitted):
    coef = climatology.load(fitted["base"])["tide_coef"]
    hours = np.arange(1000, 1100, dtype=float)
    rec = m.design(hours)[:, m.N_NON_TIDAL :] @ coef
    err = np.abs(rec - tide(hours)[:, None]).max()
    assert err < 0.05, f"tide reconstruction off by {err:.3e} Pa"


def test_climatology_records_its_fit_period(fitted):
    meta = climatology.read_meta(fitted["base"])
    assert (meta["fit_start_year"], meta["fit_end_year"]) == (2001, 2002)
    assert meta["climatology_version"] == climatology.VERSION


def test_climatology_refuses_an_incomplete_year(tiny_store):
    tiny_store["write_days"](datetime(2003, 1, 1), 40, planted)
    with pytest.raises(FileNotFoundError, match="complete years"):
        climatology.fit_year(2003, tiny_store["base"])


def test_filtered_field_keeps_the_annual_march_and_drops_the_tide(fitted):
    day = datetime(2002, 3, 10)
    field, p_ref, checksum = m.filtered_day(day, fitted["base"])
    hours = climatology.year_hours(day)
    om = 2 * np.pi / m.HOURS_PER_YEAR
    lat2 = np.repeat(fitted["lat"], config.NLON)
    expect = BASE + 3.0 * lat2[None, :] + 300.0 * np.cos(om * hours)[:, None]
    assert np.abs(field - expect).max() < 0.05
    assert checksum == "md5-20020310"


def test_reference_pressure_is_the_ocean_area_mean(fitted):
    fr = np.zeros((config.NLAT, config.NLON))
    fr[2:5, :] = 1.0  # ocean only between 30S and 30N
    fitted["write_const"](fr)
    m.clear_caches()
    _, p_ref, _ = m.filtered_day(datetime(2002, 3, 10), fitted["base"])
    w = np.cos(np.deg2rad(fitted["lat"][2:5]))
    lat_mean = (3.0 * fitted["lat"][2:5] * w).sum() / w.sum()
    hours = climatology.year_hours(datetime(2002, 3, 10))
    om = 2 * np.pi / m.HOURS_PER_YEAR
    assert np.allclose(p_ref, BASE + lat_mean + 300.0 * np.cos(om * hours), atol=0.05)


def test_ib_is_tide_free_and_matches_the_analytic_value(fitted):
    """Sampled every 10 minutes at one point across two days, including past 23:00Z."""
    t = np.datetime64("2002-03-10T00:00") + np.arange(0, 48 * 60, 10).astype(
        "timedelta64[m]"
    )
    t = t[t < np.datetime64("2002-03-11T23:59")]
    lat = np.full(t.shape, 15.0)  # halfway between grid rows 0 and 30
    lon = np.full(t.shape, 170.0)  # between 135 and the wrap to -180
    ib, prov = m.inverse_barometer_at(lat, lon, t, base=fitted["base"])
    # The planted field is linear in lat, constant in lon, so bilinear interpolation is exact
    # in space; the IB is the pressure departure from the all-ocean mean (FROCEAN = 1 here).
    w = np.cos(np.deg2rad(fitted["lat"]))
    lat_mean = (3.0 * fitted["lat"] * w).sum() / w.sum()
    expected = -m.IB_COEFF_M_PER_PA * (3.0 * 15.0 - lat_mean)
    assert np.abs(ib - expected).max() < 1e-5  # 0.01 mm
    assert prov["merra2_days"] == "20020310,20020311,20020312"


def test_samples_late_on_the_last_day_need_the_next_day(fitted):
    t = np.array([np.datetime64("2002-12-31T23:30")])
    with pytest.raises(m.MERRA2UnavailableError, match="2003-01-01"):
        m.inverse_barometer_at(np.array([0.0]), np.array([0.0]), t, base=fitted["base"])


def test_year_boundary_reads_the_next_year(fitted):
    fitted["write_day"](datetime(2003, 1, 1), planted)
    fitted["write_day"](datetime(2003, 1, 2), planted)
    t = np.datetime64("2002-12-31T22:00") + np.arange(0, 240, 10).astype(
        "timedelta64[m]"
    )
    ib, _ = m.inverse_barometer_at(
        np.zeros(t.shape), np.zeros(t.shape), t, base=fitted["base"]
    )
    assert np.isfinite(ib).all()
    # constant field in time apart from the annual march, which the IB removes via p_ref
    assert np.ptp(ib) < 1e-5


def test_missing_climatology_is_unavailable_not_a_crash(tiny_store):
    tiny_store["write_days"](datetime(2002, 3, 10), 2, planted)
    with pytest.raises(FileNotFoundError, match="build-climatology"):
        m.inverse_barometer_at(
            np.array([0.0]),
            np.array([0.0]),
            np.array([np.datetime64("2002-03-10T05:00")]),
            base=tiny_store["base"],
        )


def test_bilinear_wraps_in_longitude(tiny_store):
    f = np.zeros((1, config.NLAT, config.NLON))
    f[0, :, 0] = 10.0  # lon -180
    f[0, :, -1] = 20.0  # lon 135
    v = m._bilinear(f.reshape(1, -1), np.array([0.0, 0.0]), np.array([157.5, -202.5]))
    assert np.allclose(v, [15.0, 15.0])


def test_mismatched_input_shapes_raise(tiny_store):
    with pytest.raises(ValueError, match="must match"):
        m.inverse_barometer_at(np.zeros(3), np.zeros(2), np.zeros(3, "datetime64[ns]"))
