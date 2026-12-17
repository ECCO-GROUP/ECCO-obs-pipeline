"""
The fixed solar air-tide climatology on the native MERRA2 grid.

The model is merra2_ib.design(): S1/S2/S3, each with annual and semiannual modulation of its
amplitude and phase, fitted per cell. It is fitted once per calendar year and the per-year
tidal coefficients averaged. The model is linear in its coefficients, so the mean of
coefficients is the mean tide. Averaging per-year fits, rather than one fit over all hours,
keeps each year's normal equations in its own local hour index exactly as the runtime
evaluates them.

Fixed rather than refitted on every MERRA2 update, so an extension of the record never changes
the IB of hours already processed. Refit deliberately (``python -m merra2 build-climatology``)
and bump the dataset's t_version. ``fingerprint_id`` is folded into each dependent
transformation's fingerprint, so a refit invalidates them even without the bump.

Validated against the llc90 per-year fits it replaces: 1.1-1.6 mm rms per cell and under 0.1
mm in the ocean mean, against a 7 mm rms air tide.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

from merra2 import config

logger = logging.getLogger("pipeline")

VERSION = 1
FILENAME = f"merra2_air_tide_climatology_v{VERSION}.nc"
DEFAULT_FIT_YEARS = (1992, 2025)  # complete years only
REFIT_FRACTION = 0.05  # share of fit-period days reissued before a refit is suggested

_cache: dict = {}


def path(base: Path | None = None) -> Path:
    base = Path(base) if base is not None else config.merra2_dir()
    return base / FILENAME


def year_hours(day: datetime) -> np.ndarray:
    """Hour index within the calendar year for each of the day's 24 records."""
    h0 = (day - datetime(day.year, 1, 1)).days * config.HOURS_PER_DAY
    return np.arange(h0, h0 + config.HOURS_PER_DAY, dtype=np.float64)


def fit_year(year: int, base: Path | None = None) -> np.ndarray:
    """Tidal coefficients (n_tidal, NLAT*NLON) for one complete year of the store."""
    from utils.processing_utils import merra2_ib as m

    ncell = config.NLAT * config.NLON
    ncol = m.n_design_columns()
    xtx = np.zeros((ncol, ncol))
    xty = np.zeros((ncol, ncell))
    day = datetime(year, 1, 1)
    while day.year == year:
        p = config.slp_path(day, base)
        if not p.exists():
            raise FileNotFoundError(
                f"{p} missing; the climatology needs complete years"
            )
        with xr.open_dataset(p) as ds:
            slp = (
                ds["SLP"].values.reshape(config.HOURS_PER_DAY, ncell).astype(np.float64)
            )
        x = m.design(year_hours(day))
        xtx += x.T @ x
        xty += x.T @ slp
        day += timedelta(days=1)
    return np.linalg.solve(xtx, xty)[m.N_NON_TIDAL :]


def build(
    fit_years=DEFAULT_FIT_YEARS, base: Path | None = None, workers: int = 4
) -> Path:
    from concurrent.futures import ProcessPoolExecutor

    from utils.processing_utils import merra2_ib as m

    years = list(range(fit_years[0], fit_years[1] + 1))
    total = None
    if workers > 1:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(fit_year, years, [base] * len(years))
    else:
        pool, results = None, map(fit_year, years, [base] * len(years))
    try:
        for year, coef in zip(years, results):
            total = coef if total is None else total + coef
            logger.info(f"air-tide fit {year} done")
    finally:
        if pool is not None:
            pool.shutdown()
    coef = (total / len(years)).astype(np.float32)

    created = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    with xr.open_dataset(config.slp_path(datetime(years[0], 1, 1), base)) as ds:
        lat, lon = ds["lat"].values, ds["lon"].values
    out_ds = xr.Dataset(
        {
            "tide_coef": (
                ("coef", "lat", "lon"),
                coef.reshape(-1, config.NLAT, config.NLON),
                {
                    "units": "Pa",
                    "long_name": "solar air tide coefficients, tidal design columns only",
                    "comment": "columns N_NON_TIDAL: of merra2_ib.design(hour of year)",
                },
            )
        },
        coords={"lat": lat, "lon": lon},
        attrs={
            "climatology_version": VERSION,
            "fit_start_year": years[0],
            "fit_end_year": years[-1],
            "created": created,
            "harmonics": ",".join(map(str, m.HARMONICS)),
            "seasonal_orders": ",".join(map(str, m.SEASONAL)),
            "hours_per_year": m.HOURS_PER_YEAR,
            "n_design_columns": m.n_design_columns(),
            "source_collection": f"{config.SLP_SHORT_NAME} v{config.SLP_VERSION}",
            "source_doi": config.SLP_DOI,
            "method": "mean of per-calendar-year least-squares fits",
        },
    )
    out = path(base)
    tmp = out.with_suffix(".part")
    out_ds.to_netcdf(tmp)
    tmp.replace(out)
    _cache.clear()
    logger.info(f"wrote {out}")
    return out


def load(base: Path | None = None) -> dict:
    """The climatology, cached per worker. Raises FileNotFoundError if not built."""
    p = path(base)
    key = str(p)
    if key not in _cache:
        if not p.exists():
            raise FileNotFoundError(
                f"no air-tide climatology at {p}; build it with `python -m merra2 build-climatology`"
            )
        with xr.open_dataset(p) as ds:
            coef = ds["tide_coef"].values.astype(np.float64)
            attrs = dict(ds.attrs)
        _cache[key] = {
            "tide_coef": coef.reshape(coef.shape[0], -1),
            "attrs": attrs,
            "id": fingerprint_id(attrs),
        }
    return _cache[key]


def fingerprint_id(attrs: dict) -> str:
    raw = f"v{attrs['climatology_version']}:{attrs['fit_start_year']}-{attrs['fit_end_year']}:{attrs['created']}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def read_meta(base: Path | None = None) -> dict | None:
    p = path(base)
    if not p.exists():
        return None
    with xr.open_dataset(p) as ds:
        return dict(ds.attrs)
