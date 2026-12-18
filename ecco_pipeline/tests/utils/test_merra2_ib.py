"""
The air-tide model (design matrix) and the NASA_SSH_apply_dac_merra2_ib pre-transformation.

The store-backed numerics are in tests/merra2/.
"""

import numpy as np
import pytest
import xarray as xr

from utils.processing_utils import merra2_ib as m
from utils.processing_utils.ds_functions import (
    PretransformationError,
    PretransformationFuncs,
)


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
            {"merra2_days": "20250601,20250602"},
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
