"""CMR discovery, day validation, and store coverage, with the network mocked."""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import xarray as xr

from merra2 import config, fetch, store


def test_contiguous_end_stops_at_the_first_gap():
    days = {datetime(2020, 1, d) for d in (1, 2, 3, 5, 6)}
    assert store.contiguous_end(days, datetime(2020, 1, 1)) == datetime(2020, 1, 3, 23)
    assert store.contiguous_end(days, datetime(2019, 12, 31)) is None


def test_discover_reads_the_stream_from_the_granule_name():
    g1, g2 = MagicMock(), MagicMock()
    g1.url = "https://data.gesdisc.earthdata.nasa.gov/data/MERRA2/M2I1NXASM.5.12.4/2021/09/MERRA2_401.inst1_2d_asm_Nx.20210901.nc4"
    g2.url = "https://data.gesdisc.earthdata.nasa.gov/data/MERRA2/M2I1NXASM.5.12.4/1992/01/MERRA2_200.inst1_2d_asm_Nx.19920101.nc4"
    g1.mod_time = g2.mod_time = datetime(2021, 12, 17)
    with patch("harvesters.enumeration.cmr_enumerator.CMRQuery") as q:
        q.return_value.query.return_value = [g1, g2]
        found = fetch.discover(datetime(1992, 1, 1), datetime(2021, 12, 31))
    assert found[datetime(2021, 9, 1)].stream == "401"
    assert found[datetime(1992, 1, 1)].stream == "200"


def test_opendap_url_requests_only_slp():
    url = fetch.opendap_url(
        config.SLP_CONCEPT_ID,
        config.SLP_SHORT_NAME,
        "MERRA2_400.inst1_2d_asm_Nx.20261201.nc4",
        ("SLP", "time", "lat", "lon"),
    )
    assert url.endswith(".nc4.dap.nc4?dap4.ce=/SLP;/time;/lat;/lon")
    assert "M2I1NXASM.5.12.4%3AMERRA2_400" in url


def _remote(day=datetime(2024, 3, 15), name="MERRA2_400.inst1_2d_asm_Nx.20240315.nc4"):
    return fetch.RemoteDay(day, name, f"https://x/{name}", datetime(2024, 4, 10))


def _fake_download(slp, times=None, lat0=-90.0):
    def dl(session, url, dst):
        t = (
            times
            if times is not None
            else np.datetime64("2024-03-15")
            + np.arange(slp.shape[0]).astype("timedelta64[h]")
        )
        xr.Dataset(
            {"SLP": (("time", "lat", "lon"), slp)},
            coords={
                "time": t,
                "lat": lat0 + 0.5 * np.arange(361),
                "lon": -180 + 0.625 * np.arange(576),
            },
        ).to_netcdf(dst)

    return dl


def test_fetch_day_writes_the_store_file_and_its_doc(tmp_path):
    slp = np.full((24, 361, 576), 101_000.0, np.float32)
    with patch.object(fetch, "_download", _fake_download(slp)):
        doc = fetch.fetch_day(_remote(), tmp_path, session=object())
    p = Path(doc["file_path_s"])
    assert p == config.slp_path(datetime(2024, 3, 15), tmp_path) and p.exists()
    with xr.open_dataset(p) as ds:
        assert ds.attrs["source_stream"] == "400"
        assert ds.attrs["slp_data_md5"] == doc["checksum_s"]
    assert doc["checksum_s"] == fetch.data_checksum(slp)
    assert not list(p.parent.glob("*.part"))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"slp": np.full((23, 361, 576), 101_000.0, np.float32)}, "shape"),
        ({"slp": np.full((24, 361, 576), 50_000.0, np.float32)}, "out of range"),
        (
            {
                "slp": np.full((24, 361, 576), 101_000.0, np.float32),
                "times": np.datetime64("2024-03-15T00:30")
                + np.arange(24).astype("timedelta64[h]"),
            },
            "00..23Z",
        ),
        (
            {"slp": np.full((24, 361, 576), 101_000.0, np.float32), "lat0": -89.75},
            "origin",
        ),
    ],
)
def test_fetch_day_rejects_bad_data_and_leaves_no_file(tmp_path, kwargs, match):
    with patch.object(fetch, "_download", _fake_download(**kwargs)):
        with pytest.raises(ValueError, match=match):
            fetch.fetch_day(_remote(), tmp_path, session=object())
    assert not config.slp_path(datetime(2024, 3, 15), tmp_path).exists()


def test_needs_fetch_on_reissue_or_newer_cmr_record(tmp_path):
    p = tmp_path / "f.nc"
    p.write_text("x")
    have = {
        "file_path_s": str(p),
        "source_granule_s": "MERRA2_400.inst1_2d_asm_Nx.20240315.nc4",
        "cmr_updated_dt": "2024-04-10T00:00:00Z",
    }
    assert not fetch.needs_fetch(_remote(), have, tmp_path)
    assert fetch.needs_fetch(
        _remote(name="MERRA2_401.inst1_2d_asm_Nx.20240315.nc4"), have, tmp_path
    )
    newer = _remote()
    newer.cmr_updated = datetime(2024, 5, 1)
    assert fetch.needs_fetch(newer, have, tmp_path)
    assert fetch.needs_fetch(_remote(), None, tmp_path)


def _write_from_worker(tmp_path, initializer=None):
    from concurrent.futures import ThreadPoolExecutor

    def write():
        xr.Dataset({"a": ("x", np.zeros(3))}).to_netcdf(
            tmp_path / "day.nc.part", engine="netcdf4"
        )

    with ThreadPoolExecutor(1, initializer=initializer) as pool:
        pool.submit(write).result()


def test_worker_threads_do_not_print_hdf5_diagnostics(tmp_path, capfd):
    import ctypes

    import netCDF4  # noqa: F401

    try:
        ctypes.CDLL(None).H5Eset_auto2
    except AttributeError:
        pytest.skip("HDF5 loaded privately; the quieting is a documented no-op here")
    (tmp_path / "noisy").mkdir()
    _write_from_worker(tmp_path / "noisy")
    if "HDF5-DIAG" not in capfd.readouterr().err:
        pytest.skip("this HDF5 build does not print the probe trace")
    (tmp_path / "quiet").mkdir()
    _write_from_worker(tmp_path / "quiet", initializer=fetch._quiet_hdf5_errors)
    assert "HDF5-DIAG" not in capfd.readouterr().err
    assert (tmp_path / "quiet" / "day.nc.part").exists()
