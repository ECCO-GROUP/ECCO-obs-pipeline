"""
Discover MERRA2 SLP days in CMR and keep the native-grid store current.

Each day is fetched as an OPeNDAP subset holding only ``SLP`` (about 8 MB instead of the 207 MB
full M2I1NXASM file), checked, and rewritten as ``MERRA2_SLP_<YYYYMMDD>.nc`` with its
provenance. The stream number (200/300/400 by era, or 401 for a month GMAO reprocessed) is
read from the granule name CMR returns, since it cannot be derived from the date.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import numpy as np
import xarray as xr

from merra2 import config, store
from utils.pipeline_utils import solr_utils

logger = logging.getLogger("pipeline")

OPENDAP_ROOT = "https://opendap.earthdata.nasa.gov/collections"
DEFAULT_WORKERS = (
    4  # GES DISC throttles aggressive clients; override with MERRA2_WORKERS
)
SOLR_BATCH = 200

# HDF5 (under netCDF4/xarray) is not thread-safe. Downloads run in parallel threads; every
# netCDF open and write goes through this lock.
_NC_LOCK = threading.Lock()


def _quiet_hdf5_errors() -> None:
    """
    Turn off HDF5's automatic error printing in the calling thread.

    netCDF-C turns it off only in the thread that loads the library, so every file created
    from a worker thread prints a 25-line HDF5-DIAG trace for the "does this file exist yet"
    probe that precedes the create. The write succeeds; a 2500-day sync buries its real
    errors under 60,000 such lines. Errors still reach Python as exceptions through
    netCDF-C's return codes; only the stderr print goes. A no-op where the symbol is not
    reachable, which costs the noise, nothing else.
    """
    import ctypes

    import netCDF4  # noqa: F401  # loads the HDF5 that netCDF-C uses, so the symbol resolves

    try:
        set_auto = ctypes.CDLL(None).H5Eset_auto2
    except (OSError, AttributeError):
        return
    set_auto.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    set_auto(0, None, None)  # H5E_DEFAULT, no handler


@dataclass
class RemoteDay:
    day: datetime
    granule_name: str  # e.g. MERRA2_400.inst1_2d_asm_Nx.20261201.nc4
    url: str  # direct data URL, recorded for provenance
    cmr_updated: datetime

    @property
    def stream(self) -> str:
        return self.granule_name.split(".", 1)[0].split("_", 1)[1]


def opendap_url(concept_id: str, short_name: str, granule_name: str, variables) -> str:
    granule_ur = quote(f"{short_name}.{config.SLP_VERSION}:{granule_name}", safe="")
    ce = ";".join(f"/{v}" for v in variables)
    return f"{OPENDAP_ROOT}/{concept_id}/granules/{granule_ur}.dap.nc4?dap4.ce={ce}"


class _QueryWindow:
    """The attributes CMRQuery reads from a harvester, without a dataset config."""

    def __init__(self, start: datetime, end: datetime):
        self.cmr_concept_id = config.SLP_CONCEPT_ID
        self.start = start
        self.end = end
        self.provider = config.PROVIDER


def discover(start: datetime, end: datetime) -> dict[datetime, RemoteDay]:
    """Every M2I1NXASM day CMR lists in [start, end], keyed by day."""
    from harvesters.enumeration.cmr_enumerator import CMRQuery

    found = {}
    for g in CMRQuery(_QueryWindow(start, end)).query():
        name = g.url.rsplit("/", 1)[-1]
        day = datetime.strptime(name.rsplit(".", 2)[-2], "%Y%m%d")
        if start <= day <= end:
            found[day] = RemoteDay(day, name, g.url, g.mod_time)
    return found


def data_checksum(slp: np.ndarray) -> str:
    """md5 of the pressure values themselves, not the file: a re-download of identical data
    must not look like a reissue, and file bytes carry server-side history timestamps."""
    return hashlib.md5(np.ascontiguousarray(slp, dtype="<f4").tobytes()).hexdigest()


def _session():
    import requests

    s = requests.Session()  # .netrc supplies Earthdata credentials (trust_env)
    return s


def _download(session, url: str, dst: Path) -> None:
    with session.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    if dst.stat().st_size == 0:
        raise IOError(f"empty response for {url}")


def fetch_day(remote: RemoteDay, base: Path, session=None) -> dict:
    """Fetch one day, validate it, write it to the store, and return its Solr doc."""
    session = session or _session()
    out = config.slp_path(remote.day, base)
    out.parent.mkdir(parents=True, exist_ok=True)
    url = opendap_url(
        config.SLP_CONCEPT_ID,
        config.SLP_SHORT_NAME,
        remote.granule_name,
        ("SLP", "time", "lat", "lon"),
    )
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".part", delete=False) as t:
        tmp = Path(t.name)
    try:
        _download(session, url, tmp)
        with _NC_LOCK:
            with xr.open_dataset(tmp, engine="netcdf4") as ds:
                ds = ds.load()
        slp = ds["SLP"].values.astype(np.float32)
        expect = (config.HOURS_PER_DAY, config.NLAT, config.NLON)
        if slp.shape != expect:
            raise ValueError(f"SLP shape {slp.shape}, expected {expect}")
        hours = (ds["time"].values - np.datetime64(remote.day)) / np.timedelta64(1, "h")
        if not np.array_equal(hours, np.arange(config.HOURS_PER_DAY)):
            raise ValueError(f"times are not 00..23Z on {remote.day:%Y-%m-%d}: {hours}")
        if not (np.isfinite(slp).all() and 80_000 < slp.min() and slp.max() < 110_000):
            raise ValueError(f"SLP out of range: {np.nanmin(slp)}..{np.nanmax(slp)} Pa")
        lat0, lon0 = float(ds["lat"].values[0]), float(ds["lon"].values[0])
        if (lat0, lon0) != (config.LAT0, config.LON0):
            raise ValueError(
                f"grid origin {(lat0, lon0)}, expected {(config.LAT0, config.LON0)}"
            )

        checksum = data_checksum(slp)
        attrs = {
            "source_collection": f"{config.SLP_SHORT_NAME} v{config.SLP_VERSION}",
            "source_doi": config.SLP_DOI,
            "source_granule": remote.granule_name,
            "source_stream": remote.stream,
            "source_url": remote.url,
            "cmr_updated": remote.cmr_updated.strftime(store.SOLR_DT),
            "slp_data_md5": checksum,
            "citation": config.CITATION,
        }
        out_ds = xr.Dataset(
            {
                "SLP": (
                    ("time", "lat", "lon"),
                    slp,
                    {"units": "Pa", "long_name": "sea level pressure"},
                )
            },
            coords={
                "time": ds["time"].values,
                "lat": ds["lat"].values,
                "lon": ds["lon"].values,
            },
            attrs=attrs,
        )
        enc = {"SLP": {"zlib": True, "complevel": 4, "chunksizes": (1,) + expect[1:]}}
        final_tmp = tmp.with_suffix(".nc.part")
        try:
            with _NC_LOCK:
                out_ds.to_netcdf(final_tmp, encoding=enc, engine="netcdf4")
            os.replace(final_tmp, out)
        finally:
            final_tmp.unlink(missing_ok=True)
    finally:
        tmp.unlink(missing_ok=True)

    now = datetime.utcnow().strftime(store.SOLR_DT)
    return {
        "id": store.day_id(remote.day),
        "type_s": store.DAY_TYPE,
        "dataset_s": store.DATASET,
        "date_dt": remote.day.strftime(store.SOLR_DT),
        "success_b": True,
        "file_path_s": str(out),
        "checksum_s": checksum,
        "source_granule_s": remote.granule_name,
        "source_stream_s": remote.stream,
        "cmr_updated_dt": remote.cmr_updated.strftime(store.SOLR_DT),
        "last_attempt_dt": now,
        "download_time_dt": now,
        "error_message_s": "",
    }


def fetch_const(base: Path, session=None) -> Path:
    """FROCEAN, the ocean fraction that weights the reference pressure. Fetched once."""
    out = config.const_path(base)
    if out.exists():
        return out
    session = session or _session()
    out.parent.mkdir(parents=True, exist_ok=True)
    url = opendap_url(
        config.CONST_CONCEPT_ID,
        config.CONST_SHORT_NAME,
        "MERRA2_101.const_2d_asm_Nx.00000000.nc4",
        ("FROCEAN", "lat", "lon"),
    )
    tmp = out.with_suffix(".part")
    _download(session, url, tmp)
    with xr.open_dataset(tmp) as ds:
        fr = ds["FROCEAN"].load().squeeze(drop=True)
    xr.Dataset(
        {"FROCEAN": fr},
        attrs={
            "source_collection": config.CONST_SHORT_NAME,
            "source_doi": config.CONST_DOI,
        },
    ).to_netcdf(out)
    tmp.unlink(missing_ok=True)
    return out


def needs_fetch(remote: RemoteDay, have: dict | None, base: Path) -> bool:
    if have is None:
        return True
    if not Path(have.get("file_path_s", "")).exists():
        return True
    if have.get("source_granule_s") != remote.granule_name:
        return True  # stream changed, i.e. GMAO reissued the day
    return store._parse_dt(have["cmr_updated_dt"]) < remote.cmr_updated


def sync(
    start: datetime | None = None,
    end: datetime | None = None,
    workers: int | None = None,
) -> str:
    """
    Bring the store up to date with CMR for [start, end] and refresh the status doc.

    A day whose data checksum changes on re-fetch is a reissue; its doc gets ``replaced_dt``,
    which is what invalidates the dependent transformations and what the climatology-drift
    warning counts.
    """
    base = config.merra2_dir()
    start = start or config.store_start()
    end = end or datetime.utcnow()
    workers = workers or int(os.environ.get("MERRA2_WORKERS", DEFAULT_WORKERS))

    fetch_const(base)
    have = store.load_day_docs()
    remote = discover(start, end)
    todo = [r for d, r in sorted(remote.items()) if needs_fetch(r, have.get(d), base)]
    logger.info(
        f"MERRA2: {len(remote)} days in CMR, {len(have)} in store, {len(todo)} to fetch"
    )

    docs, failed, reissued = [], 0, 0

    def flush(force=False):
        if docs and (force or len(docs) >= SOLR_BATCH):
            solr_utils.solr_update(list(docs), commit=False)
            docs.clear()

    with ThreadPoolExecutor(
        max_workers=workers, initializer=_quiet_hdf5_errors
    ) as pool:
        futures = {pool.submit(fetch_day, r, base): r for r in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            r = futures[fut]
            old = have.get(r.day)
            try:
                doc = fut.result()
                if (
                    old
                    and old.get("checksum_s")
                    and old["checksum_s"] != doc["checksum_s"]
                ):
                    doc["replaced_dt"] = doc["download_time_dt"]
                    reissued += 1
                    logger.warning(
                        f"MERRA2 {r.day:%Y-%m-%d} reissued as {r.granule_name}"
                    )
                have[r.day] = doc
            except Exception as e:
                failed += 1
                logger.error(f"MERRA2 {r.day:%Y-%m-%d} failed: {e}")
                doc = {
                    "id": store.day_id(r.day),
                    "type_s": store.DAY_TYPE,
                    "dataset_s": store.DATASET,
                    "date_dt": r.day.strftime(store.SOLR_DT),
                    "last_attempt_dt": datetime.utcnow().strftime(store.SOLR_DT),
                    "error_message_s": str(e)[:1000],
                }
                if old is None:
                    doc["success_b"] = False
                else:
                    # A failed refresh keeps the day it already has; the store stays usable.
                    doc = {
                        "id": doc["id"],
                        "last_attempt_dt": {"set": doc["last_attempt_dt"]},
                        "error_message_s": {"set": doc["error_message_s"]},
                    }
            docs.append(doc)
            flush()
            if i % 250 == 0:
                logger.info(f"MERRA2: {i}/{len(todo)} days processed")
    flush(force=True)
    solr_utils.commit_solr()

    status = store.write_status(store.load_day_docs())
    end_s = status.get("coverage_end_dt", "none")
    msg = (
        f"MERRA2 coverage ends {end_s}: fetched {len(todo) - failed}, failed {failed}, "
        f"reissued {reissued}"
    )
    drift = climatology_drift_warning()
    if drift:
        msg += f". {drift}"
    return msg


def climatology_drift_warning() -> str:
    """A note once enough of the climatology's fit period has been reissued to refit it."""
    from merra2 import climatology

    meta = climatology.read_meta()
    if meta is None:
        return "Air-tide climatology not built yet"
    fit_start = datetime(meta["fit_start_year"], 1, 1)
    fit_end = datetime(meta["fit_end_year"], 12, 31)
    n = solr_utils.solr_count(
        [
            f"type_s:{store.DAY_TYPE}",
            f"replaced_dt:[{meta['created']} TO *]",
            f"date_dt:[{fit_start.strftime(store.SOLR_DT)} TO {fit_end.strftime(store.SOLR_DT)}]",
        ]
    )
    total = (fit_end - fit_start).days + 1
    if n and n / total >= climatology.REFIT_FRACTION:
        msg = (
            f"{n} of {total} days in the air-tide climatology's fit period have been reissued "
            f"since it was built; consider refitting (python -m merra2 build-climatology) "
            f"and bumping t_version"
        )
        logger.warning(msg)
        return msg
    return ""


def _days(start: datetime, end: datetime):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)
