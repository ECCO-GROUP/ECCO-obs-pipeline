"""
A tiny synthetic MERRA2 store: the real grid's geometry rule (lat from -90 by DLAT, lon from
-180 by DLON, wrapping) on 7 x 8 cells, so whole years can be written and fitted in seconds.
"""

from datetime import datetime, timedelta

import numpy as np
import pytest
import xarray as xr

from merra2 import climatology, config
from utils.processing_utils import merra2_ib as m

TINY_NLAT, TINY_NLON = 7, 8  # lat -90..90 by 30, lon -180..135 by 45


@pytest.fixture
def tiny_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "NLAT", TINY_NLAT)
    monkeypatch.setattr(config, "NLON", TINY_NLON)
    monkeypatch.setattr(config, "DLAT", 180.0 / (TINY_NLAT - 1))
    monkeypatch.setattr(config, "DLON", 360.0 / TINY_NLON)
    m.clear_caches()
    lat = config.LAT0 + config.DLAT * np.arange(TINY_NLAT)
    lon = config.LON0 + config.DLON * np.arange(TINY_NLON)

    def write_const(frocean=None):
        fr = np.ones((TINY_NLAT, TINY_NLON)) if frocean is None else frocean
        p = config.const_path(tmp_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {"FROCEAN": (("lat", "lon"), fr)}, coords={"lat": lat, "lon": lon}
        ).to_netcdf(p)

    def write_day(day: datetime, builder):
        """builder(hour_of_year (24,), lat2d, lon2d) -> (24, NLAT, NLON) Pa"""
        lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
        slp = builder(climatology.year_hours(day), lat2, lon2).astype(np.float32)
        p = config.slp_path(day, tmp_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        times = np.datetime64(day) + np.arange(24).astype("timedelta64[h]")
        xr.Dataset(
            {"SLP": (("time", "lat", "lon"), slp)},
            coords={"time": times, "lat": lat, "lon": lon},
            attrs={"slp_data_md5": f"md5-{day:%Y%m%d}"},
        ).to_netcdf(p)
        m._day_cache.clear()

    def write_days(start: datetime, n: int, builder):
        for k in range(n):
            write_day(start + timedelta(days=k), builder)

    write_const()
    return {
        "base": tmp_path,
        "lat": lat,
        "lon": lon,
        "write_day": write_day,
        "write_days": write_days,
        "write_const": write_const,
    }
