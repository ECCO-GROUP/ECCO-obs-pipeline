"""
An inverse barometer correction synthesised from hourly native-grid MERRA2 sea level pressure.

Why this exists instead of the producer's `inv_bar_cor`:

1. `inv_bar_cor` is not consistent across the reference-mission handover. It is inherited from
   each source mission's GDR (Jason-3 GDR_F, then Sentinel-6a G01), and the two partition the
   DAC into an IB plus a high-frequency remainder using reference pressures that differ by
   about 0.093 hPa. `mean(dac - inv_bar_cor)` steps by 0.93 mm at NASA-SSH cycle 1088
   (2022-03-28). `dac` itself is consistent across the handover.
2. The forthcoming high-latitude collections carry `dac` but no `inv_bar_cor`, so an IB has to
   be synthesised for them regardless.

The correction is `-(P - P_ref) / (rho g)` evaluated on a pressure field with the solar air
tide removed, interpolated bilinearly to each observation's position on the native 0.5 x 0.625
degree MERRA2 grid and linearly to its own timestamp. Removing the tide is what makes this
match the producer: the DAC is forced by ECMWF pressures with the air tides taken out (Carrere
et al., 2016), while raw MERRA2 contains them, and the reference orbit aliases the uncancelled
12-hour tide into a 7 mm, 59-day oscillation in GMSL.

Inputs, both maintained by the pipeline's `merra2` step (see `ecco_pipeline/merra2/`):

    daily SLP files        MERRA2_DIR/slp/<YYYY>/MERRA2_SLP_<YYYYMMDD>.nc, 24 hourly records
    air-tide climatology   one fixed file of per-cell tide coefficients (merra2/climatology.py)

P_ref is the ocean-area-weighted mean of the filtered field at each hour, computed here from
the hours the granule already loads, weighted by MERRA2's own FROCEAN times cos(latitude).
Decisions and validation: docs/adr/0003-merra2-inverse-barometer.md (the correction) and
docs/adr/0004-merra2-native-store.md (the store, the climatology, and the native grid).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

logger = logging.getLogger("pipeline")

# Inverse barometer: h = -(P - P_ref) / (rho g). rho=1025 kg/m^3 and g=9.80665 m/s^2 give
# 1/(rho g) = 9.948 mm/hPa, the standard altimetry IB coefficient. Recovered independently by
# regressing the producer's `inv_bar_cor` on MERRA2 pressure, which brackets -9.95 mm/hPa.
RHO_SEAWATER = 1025.0
GRAVITY = 9.80665
IB_COEFF_M_PER_PA = 1.0 / (RHO_SEAWATER * GRAVITY)

# Sn has period 24/n hours. S1 and S2 are what matter (ocean-area mean amplitudes 2.4 and
# 8.1 mm of IB response); S3 is small at 0.38 mm but costs nothing to carry, and leaving it in
# would be an avoidable residual.
HARMONICS = (1, 2, 3)

# Seasonal modulation of each harmonic's amplitude and phase: constant, annual, semiannual.
# The seasonal cycle is real (monthly S2 swings 7.29-8.94 mm about 8.10 mm) but a month-by-month
# fit would put twelve discontinuities a year into the correction, and a step in a sea level
# correction is worse than the tide it removes.
SEASONAL = (0, 1, 2)

HOURS_PER_YEAR = 365.2422 * 24.0

# Columns 0..4 of the design matrix are the mean and its annual/semiannual march. They are in
# the fit so the annual cycle of SLP cannot leak into the harmonics, and out of the
# reconstruction because only the oscillating part is the tide.
N_NON_TIDAL = 5


class MERRA2UnavailableError(Exception):
    """
    MERRA2 cannot supply a correct IB for the requested times.

    Raised rather than returning an approximation: a missing day or a missing climatology both
    have a silent wrong answer as the alternative, since clamping to the nearest available hour
    would evaluate an observation against pressure from another time. Granules past the store's
    coverage are held back by the transformation factory and never reach this; it is the
    safety net for a gap inside the record.
    """


# ---------------------------------------------------------------------------------------------
# the harmonic model
# ---------------------------------------------------------------------------------------------


def design(hours: np.ndarray) -> np.ndarray:
    """
    Design matrix for the solar air tide, shape (n, 35) as configured.

    Columns, in order:
        0           mean
        1..4        annual and semiannual march of the mean
        5..34       for each harmonic k, and each seasonal order m:
                    cos(w_k t) * {cos,sin}(m Omega t), sin(w_k t) * {cos,sin}(m Omega t)

    Expanding the seasonal modulation widens the matrix but keeps every column a function of
    time *only*, so all 105300 cells share one normal matrix and a year fits in one pass.
    """
    om = 2.0 * np.pi / HOURS_PER_YEAR
    cols = [np.ones_like(hours)]
    for m in (1, 2):
        cols.extend([np.cos(m * om * hours), np.sin(m * om * hours)])
    for k in HARMONICS:
        ck = np.cos(2.0 * np.pi * k * hours / 24.0)
        sk = np.sin(2.0 * np.pi * k * hours / 24.0)
        for m in SEASONAL:
            if m == 0:
                cols.extend([ck, sk])
            else:
                cm, sm = np.cos(m * om * hours), np.sin(m * om * hours)
                cols.extend([ck * cm, ck * sm, sk * cm, sk * sm])
    return np.column_stack(cols)


def n_design_columns() -> int:
    """Width of the design matrix, derived rather than hard-coded so the two cannot disagree."""
    return design(np.zeros(1)).shape[1]


def tide_pa(tide_coef: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """
    Solar air tide in Pa for hourly records [lo, hi), shaped (hi-lo, NPTS).

    ``tide_coef`` is the tidal block only, i.e. design columns ``N_NON_TIDAL:``, which is what
    the climatology file stores.
    """
    x = design(np.arange(lo, hi, dtype=np.float64))
    return x[:, N_NON_TIDAL:] @ tide_coef


# ---------------------------------------------------------------------------------------------
# the runtime correction
# ---------------------------------------------------------------------------------------------

_day_cache: dict = {}
_weights_cache: dict = {}
_DAY_CACHE_MAX = 8  # consecutive granules share days; a few days is enough per worker


def clear_caches() -> None:
    """Drop the per-worker caches. For tests that rewrite store files between cases."""
    from merra2 import climatology

    _day_cache.clear()
    _weights_cache.clear()
    climatology._cache.clear()


def ocean_weights(base: Path | None = None) -> np.ndarray:
    """
    Flattened (NLAT*NLON,) reference-pressure weights: FROCEAN x cos(latitude), normalised.

    Ocean-only, area-weighted. `int_ocean h dA = 0` holds only for the ocean-area mean, which is
    what ocean mass conservation requires; a land-inclusive mean differs by a globally uniform,
    time-varying offset of order 100 Pa that would move GMSL. MERRA2's own ocean fraction is used
    so the weights live on the same grid as the pressure, with no model-grid mask involved.
    """
    from merra2 import config

    p = config.const_path(base)
    key = str(p)
    if key not in _weights_cache:
        if not p.exists():
            raise MERRA2UnavailableError(f"MERRA2 FROCEAN constants missing at {p}")
        with xr.open_dataset(p) as ds:
            fr = ds["FROCEAN"].values.astype(np.float64)
            lat = ds["lat"].values.astype(np.float64)
        w = np.clip(fr, 0.0, 1.0) * np.cos(np.deg2rad(lat))[:, None]
        w = w.reshape(-1)
        _weights_cache[key] = w / w.sum()
    return _weights_cache[key]


def _load_day(day: datetime, base: Path | None) -> tuple[np.ndarray, str]:
    """(24, NLAT*NLON) float64 SLP in Pa for one day and its data checksum."""
    from merra2 import config

    p = config.slp_path(day, base)
    key = str(p)
    if key not in _day_cache:
        if not p.exists():
            raise MERRA2UnavailableError(
                f"MERRA2 SLP for {day:%Y-%m-%d} is not in the store ({p})"
            )
        with xr.open_dataset(p) as ds:
            slp = ds["SLP"].values.astype(np.float64)
            checksum = ds.attrs.get("slp_data_md5", "")
        if slp.shape != (config.HOURS_PER_DAY, config.NLAT, config.NLON):
            raise MERRA2UnavailableError(f"{p}: SLP shape {slp.shape}")
        if len(_day_cache) >= _DAY_CACHE_MAX:
            _day_cache.pop(next(iter(_day_cache)))
        _day_cache[key] = (slp.reshape(config.HOURS_PER_DAY, -1), checksum)
    return _day_cache[key]


def filtered_day(
    day: datetime, base: Path | None = None
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    One day of tide-removed pressure, its hourly ocean mean, and the day's data checksum.

    The tide is evaluated at each record's hour of *its own* calendar year, matching how the
    climatology was fitted, so the 31 December to 1 January step is the only place the hour index
    resets and it does so in both the fit and the evaluation.
    """
    from merra2 import climatology

    raw, checksum = _load_day(day, base)
    clim = climatology.load(base)
    x = design(climatology.year_hours(day))[:, N_NON_TIDAL:]
    field = raw - x @ clim["tide_coef"]
    p_ref = field @ ocean_weights(base)
    return field, p_ref, checksum


def inputs_for(day: datetime) -> list[datetime]:
    """The MERRA2 days a granule dated ``day`` reads: the day and the next one, for the hour
    after 23:00Z. A daily granule's samples never fall outside [day 00:00, day+1 00:00)."""
    return [day, day + timedelta(days=1)]


def _bilinear(field: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """
    Bilinear interpolation of (nt, NLAT*NLON) fields at points, returning (nt, npts).

    Longitude wraps (the grid starts at -180 and does not repeat 180); latitude runs pole to
    pole on cell centres including both poles, so clipping to the last interval is exact.
    """
    from merra2 import config

    nt = field.shape[0]
    f = field.reshape(nt, config.NLAT, config.NLON)
    y = (np.clip(lat, -90.0, 90.0) - config.LAT0) / config.DLAT
    x = (((lon - config.LON0) % 360.0) / config.DLON) % config.NLON
    i0 = np.clip(np.floor(y).astype(int), 0, config.NLAT - 2)
    wy = y - i0
    j0 = np.floor(x).astype(int) % config.NLON
    j1 = (j0 + 1) % config.NLON
    wx = x - np.floor(x)
    return (
        (1 - wy) * (1 - wx) * f[:, i0, j0]
        + (1 - wy) * wx * f[:, i0, j1]
        + wy * (1 - wx) * f[:, i0 + 1, j0]
        + wy * wx * f[:, i0 + 1, j1]
    )


def inverse_barometer_at(
    lat: np.ndarray,
    lon: np.ndarray,
    times: np.ndarray,
    base: str | Path | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Air-tide-free inverse barometer in metres at each (lat, lon, time), plus provenance.

    Reads every day the samples span plus the following day, so the record after 23:00Z is
    always available for the time interpolation. Raises ``MERRA2UnavailableError`` if any of
    those days, the climatology, or the ocean weights is missing.
    """
    from merra2 import climatology, config

    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    times = np.asarray(times, dtype="datetime64[ns]")
    if not (lat.shape == lon.shape == times.shape):
        raise ValueError(
            f"lat {lat.shape}, lon {lon.shape} and times {times.shape} must match"
        )
    base = Path(base) if base is not None else None

    ib = np.full(lat.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(lat) & np.isfinite(lon) & ~np.isnat(times)
    if not finite.any():
        return ib, {}

    t = times[finite]
    first = t.min().astype("datetime64[D]")
    last = t.max().astype("datetime64[D]") + np.timedelta64(1, "D")
    days = [
        datetime.utcfromtimestamp(d.astype("datetime64[s]").astype(int))
        for d in np.arange(first, last + np.timedelta64(1, "D"), np.timedelta64(1, "D"))
    ]
    fields, prefs, checksums = [], [], []
    for d in days:
        f, pr, c = filtered_day(d, base)
        fields.append(f)
        prefs.append(pr)
        checksums.append(c)

    hours = (t - first.astype("datetime64[ns]")) / np.timedelta64(1, "h")
    n_block = len(days) * config.HOURS_PER_DAY
    i0 = np.clip(np.floor(hours).astype(int), 0, n_block - 2)
    w = hours - i0
    la, lo = lat[finite], lon[finite]

    # Sample per hour pair rather than materialising the whole block at every point.
    p = np.empty(t.shape)
    pref_all = np.concatenate(prefs)
    for h in np.unique(i0):
        sel = i0 == h
        a, b = divmod(h, config.HOURS_PER_DAY), divmod(h + 1, config.HOURS_PER_DAY)
        pair = np.stack([fields[a[0]][a[1]], fields[b[0]][b[1]]])
        v = _bilinear(pair, la[sel], lo[sel])
        p[sel] = (1 - w[sel]) * v[0] + w[sel] * v[1]
    p_ref = (1 - w) * pref_all[i0] + w * pref_all[i0 + 1]
    ib[finite] = -IB_COEFF_M_PER_PA * (p - p_ref)

    clim = climatology.load(base)["attrs"]
    return ib, {
        "merra2_collection": f"{config.SLP_SHORT_NAME} v{config.SLP_VERSION}",
        "merra2_doi": config.SLP_DOI,
        "merra2_days": ",".join(f"{d:%Y%m%d}" for d in days),
        "merra2_slp_md5": ",".join(checksums),
        "merra2_air_tide_climatology": (
            f"v{clim['climatology_version']} fit {clim['fit_start_year']}-"
            f"{clim['fit_end_year']}, created {clim['created']}"
        ),
        "ib_coeff_m_per_pa": IB_COEFF_M_PER_PA,
        "air_tide_removed": "S1,S2,S3 with annual and semiannual modulation (fixed climatology)",
        "ib_reference_pressure": "FROCEAN x cos(lat) weighted mean of the filtered field",
        "ib_spatial_interpolation": "bilinear on the native MERRA2 grid",
    }
