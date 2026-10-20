"""
An inverse barometer correction synthesised from hourly MERRA2 sea-level pressure on llc90.

Why this exists instead of the producer's `inv_bar_cor`:

1. `inv_bar_cor` is not consistent across the reference-mission handover. It is inherited from
   each source mission's GDR (Jason-3 GDR_F, then Sentinel-6a G01), and the two partition the
   DAC into an IB plus a high-frequency remainder using reference pressures that differ by
   about 0.093 hPa. Measured on the producer's own two fields with no MERRA2 involved,
   `mean(dac - inv_bar_cor)` steps from -0.460 +- 0.067 mm to +0.466 +- 0.048 mm at NASA-SSH
   cycle 1088 (2022-03-28). `dac` itself is consistent across the handover.
2. The forthcoming high-latitude collections carry `dac` but no `inv_bar_cor`, so an IB has to
   be synthesised for them regardless.

The correction is `-(P - P_ref) / (rho g)` evaluated on a pressure field that has had the solar
air tide removed, sampled at each observation's own nearest llc90 cell and timestamp. Removing
the tide is what makes this match the producer: the DAC is forced by ECMWF pressures with the
air tides deliberately taken out (Carrere et al., 2016), while raw MERRA2 contains them, and
the reference orbit aliases the uncancelled 12-hour tide into a 7 mm, 59-day oscillation in
GMSL. Measurements, alternatives considered, and the validation against `inv_bar_cor` are in
`explore/MERRA2_IB_AIR_TIDE.md` and `docs/adr/0003-merra2-inverse-barometer.md`.

Ported from the validated exploratory implementation: `explore/merra2_llc90.py` (compact
reader, ocean-area mean), `explore/air_tide_filter.py` (the harmonic model), and `sample_slp`
in `explore/ib_merra2_compare.py` (the sampling).

Two-part structure, because one part cannot run per granule:

    build_ancillary()      offline, once per year. Fits the air-tide model (one pass over a
                           3.7 GB annual file) and reduces the ocean-area-weighted reference
                           pressure to one scalar per hour. ~25 MB per year of output.
    inverse_barometer_at() per granule. Reads only the ~26 hourly records bracketing the
                           granule, evaluates the stored tide, and samples.

Precomputing the reference pressure is exact rather than an approximation: the ocean-area mean
and linear interpolation in time are both linear, so interpolating the stored hourly means
equals taking the mean of the time-interpolated field. It also keeps the cell areas and the wet
mask, which are not in `grids/ECCO_llc90.nc`, out of the runtime path entirely.

Building the ancillary files:

    python ecco_pipeline/utils/processing_utils/merra2_ib.py --years 1992-2026 \\
        --grid-geometry /path/to/ECCO-GRID.nc
"""

from __future__ import annotations

import calendar
import datetime as dt
import logging
import os
from multiprocessing import current_process
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

logger = logging.getLogger(str(current_process().pid))

LLC = 90
NPTS = 13 * LLC * LLC  # 105300 compact points per record
DTYPE = ">f4"  # big-endian float32, MITgcm convention
RECORD_BYTES = NPTS * 4

EARTH_RADIUS_M = 6371000.0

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

# Bump when a change here alters the numbers a stored ancillary file encodes. Written into
# every ancillary file and checked on load, so a stale file is refused rather than used.
ANCILLARY_VERSION = 1

ANCILLARY_PREFIX = "merra2_ib_ancillary"
SLP_PREFIX = "SLP_merra2tollc90"


class MERRA2UnavailableError(Exception):
    """
    MERRA2 cannot supply a correct IB for the requested times.

    Raised rather than returning an approximation: the three triggers (the annual file does not
    reach the observation, the ancillary for that year is missing, the ancillary is stale) all
    have a silent wrong answer as the alternative, since clipping the record window to what
    exists would evaluate a late observation against the file's last available hour.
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
    the ancillary file stores.
    """
    x = design(np.arange(lo, hi, dtype=np.float64))
    return x[:, N_NON_TIDAL:] @ tide_coef


# ---------------------------------------------------------------------------------------------
# the annual hourly SLP files
# ---------------------------------------------------------------------------------------------


class MERRA2SLP:
    """
    Hourly MERRA2 SLP on llc90 for one calendar year, in MITgcm compact layout.

    File layout, verified against the on-disk sizes, which divide exactly:
        - 13*90*90 = 105300 points per record, ``>f4``, 421200 bytes
        - one record per hour of the year: 8784 for leap years, else 8760
        - values are sea level pressure in Pa (~94.6-104.7 kPa)

    ``hour_offset`` is the UTC time of record 0 expressed in hours after
    ``YYYY-01-01T00:00:00Z``. The nominal value of 0 was confirmed empirically against the
    along-track ``inv_bar_cor``, so it is a default rather than an assumption.
    """

    def __init__(self, data_dir: str | Path, year: int, hour_offset: float = 0.0):
        self.path = Path(data_dir) / f"{SLP_PREFIX}_{year}"
        self.year = year
        self.hour_offset = float(hour_offset)
        if not self.path.exists():
            raise MERRA2UnavailableError(f"{self.path} does not exist")
        self.size_bytes = self.path.stat().st_size
        self.n_records = self.size_bytes // RECORD_BYTES
        expected = 24 * (366 if calendar.isleap(year) else 365)
        if self.size_bytes % RECORD_BYTES:
            raise ValueError(
                f"{self.path}: size is not a whole number of llc90 records"
            )
        if self.n_records > expected:
            raise ValueError(
                f"{self.path}: {self.n_records} records, more than the {expected} hourly "
                f"records {year} can hold - wrong year, or not an hourly SLP file"
            )
        # A *short* file is the normal state of the current year, so it is allowed. Callers must
        # check `covers()`: `records()` would otherwise be asked for a window past the end.
        self.partial = self.n_records < expected
        self._epoch = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc)

    def records(self, start: int, stop: int) -> np.ndarray:
        """SLP in Pa for records [start, stop), as (stop-start, NPTS) float64."""
        if start < 0 or stop > self.n_records or stop <= start:
            raise IndexError(f"records {start}..{stop} outside 0..{self.n_records}")
        n = stop - start
        arr = np.fromfile(
            self.path, dtype=DTYPE, count=n * NPTS, offset=start * RECORD_BYTES
        )
        return arr.reshape(n, NPTS).astype(np.float64)

    def fractional_record(self, times: np.ndarray) -> np.ndarray:
        """
        Map datetime64 UTC times to fractional record position.

        An integer result means the time lands exactly on a record; 10.25 means a quarter of
        the way from record 10 to record 11.
        """
        t = np.asarray(times, dtype="datetime64[ns]")
        epoch = np.datetime64(self._epoch.replace(tzinfo=None), "ns")
        hours = (t - epoch) / np.timedelta64(1, "h")
        return hours - self.hour_offset

    def record_time(self, index: int) -> dt.datetime:
        return self._epoch + dt.timedelta(hours=index + self.hour_offset)

    @property
    def last_time(self) -> dt.datetime:
        """UTC time of the last record present in the file."""
        return self.record_time(self.n_records - 1)

    def covers(self, times: np.ndarray, n_records: int | None = None) -> bool:
        """
        True if every time falls inside the records available.

        The upper bound is the last record rather than past it, because interpolation needs the
        record *after* the observation as well. ``n_records`` overrides the file's own count,
        which is how the caller enforces the ancillary's shorter reach on a partial year.
        """
        limit = self.n_records if n_records is None else min(self.n_records, n_records)
        if limit < 2:
            return False
        frac = self.fractional_record(times)
        return bool(np.nanmin(frac) >= 0.0 and np.nanmax(frac) <= limit - 1)


# ---------------------------------------------------------------------------------------------
# paths and per-worker caches
# ---------------------------------------------------------------------------------------------

# Module-level, so each forked transformation worker gets its own copy with no cross-process
# sharing to synchronise. Same pattern as `_grid_ds_cache` in transformations/grid_transformation.py.
_tree_cache: dict = {}
_slp_cache: dict = {}
_ancillary_cache: dict = {}


def _tiles_to_compact(field: np.ndarray) -> np.ndarray:
    """
    Reorder a (13, 90, 90) tile-order field into flat MITgcm compact order.

    Imported inside the call, like `_setting` below, so this module can also be executed
    directly as the ancillary builder before `ecco_pipeline/` is on `sys.path`.
    """
    from utils.processing_utils.llc_array_conversion import llc_tiles_to_compact

    return np.asarray(llc_tiles_to_compact(field, less_output=True)).ravel()


def _setting(name: str, default: str) -> Path:
    """
    Read a path from conf.global_settings, falling back to a default.

    Imported inside the call rather than at module load so that a `global_settings.py` written
    before these settings existed does not break the import of every pipeline module, and so
    tests can monkeypatch the attribute.
    """
    from conf import global_settings

    return Path(getattr(global_settings, name, default))


def slp_dir() -> Path:
    return _setting("MERRA2_SLP_DIR", "data/merra2tollc90")


def ancillary_dir() -> Path:
    return _setting("MERRA2_IB_ANCILLARY_DIR", str(slp_dir() / "ib_ancillary"))


def ancillary_path(year: int, out_dir: str | Path | None = None) -> Path:
    base = Path(out_dir) if out_dir is not None else ancillary_dir()
    return base / f"{ANCILLARY_PREFIX}_{year}.nc"


def compact_cell_tree(grid_file: str | Path = "grids/ECCO_llc90.nc") -> tuple:
    """
    KD-tree over llc90 cell centres in MITgcm compact order, plus that order's lat/lon.

    The repo's ``grids/ECCO_llc90.nc`` holds XC/YC as (13, 90, 90) tiles, and raveling that is
    **not** compact order: it is the same 105300 points permuted, so a tree built from it would
    silently sample pressure up to a hemisphere away from the observation. ``llc_tiles_to_compact``
    is the existing conversion and reproduces the MITgcm ``XC.data`` ordering exactly.

    Matching on the unit sphere rather than in the lon/lat plane means the dateline and the
    poles need no special casing. Cached per worker: one build serves every granule.
    """
    key = str(grid_file)
    cached = _tree_cache.get(key)
    if cached is None:
        with xr.open_dataset(grid_file) as grid:
            lon = _tiles_to_compact(grid["XC"].values.astype(np.float64))
            lat = _tiles_to_compact(grid["YC"].values.astype(np.float64))
        if lon.size != NPTS:
            raise ValueError(f"{grid_file}: {lon.size} cells, expected {NPTS}")
        cached = (cKDTree(_to_cartesian(lat, lon)), lat, lon)
        _tree_cache[key] = cached
    return cached


def _to_cartesian(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """(lat, lon) in degrees -> unit-sphere xyz, shape (n, 3). Accepts lon in 0..360 or -180..180."""
    la = np.deg2rad(np.asarray(lat, dtype=np.float64))
    lo = np.deg2rad(np.asarray(lon, dtype=np.float64))
    return np.column_stack(
        [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    )


def nearest_cell(lat: np.ndarray, lon: np.ndarray, grid_file=None) -> tuple:
    """
    Nearest compact llc90 cell for each (lat, lon), and the great-circle distance in metres.

    Deliberately uncapped by distance, matching the implementation this was validated with:
    MERRA2 SLP is valid over land with no gaps, so a coastal observation whose nearest llc90
    cell happens to be dry still gets a usable pressure. The distance is returned for
    diagnostics, not used to reject.
    """
    tree = compact_cell_tree(grid_file) if grid_file else compact_cell_tree()
    chord, idx = tree[0].query(_to_cartesian(lat, lon), k=1)
    arc = 2.0 * np.arcsin(np.clip(chord / 2.0, -1.0, 1.0))
    return idx, arc * EARTH_RADIUS_M


def load_slp(year: int, data_dir: str | Path | None = None) -> MERRA2SLP:
    """Open a year's SLP file once per worker and reuse the handle thereafter."""
    base = Path(data_dir) if data_dir is not None else slp_dir()
    key = (str(base), year)
    slp = _slp_cache.get(key)
    if slp is None:
        slp = MERRA2SLP(base, year)
        _slp_cache[key] = slp
    return slp


def load_ancillary(year: int, out_dir: str | Path | None = None) -> dict:
    """
    Load a year's air-tide coefficients and hourly reference pressure, cached per worker.

    Refuses a stale file. ``p_ref`` has one entry per hour that existed when the fit ran, so if
    the SLP file has since grown the stored reference pressure is short *and* the harmonic fit
    saw only part of the year. Comparing the recorded source size against the file on disk
    catches both; the alternative is a correction that quietly degrades as the year fills in.
    """
    path = ancillary_path(year, out_dir)
    key = str(path)
    anc = _ancillary_cache.get(key)
    if anc is not None:
        return anc

    if not path.exists():
        raise MERRA2UnavailableError(
            f"no MERRA2 IB ancillary for {year} at {path}. Build it with "
            f"`python ecco_pipeline/utils/processing_utils/merra2_ib.py --years {year}`"
        )
    with xr.open_dataset(path) as ds:
        version = int(ds.attrs.get("ancillary_version", -1))
        if version != ANCILLARY_VERSION:
            raise MERRA2UnavailableError(
                f"{path} is ancillary version {version}, this code expects "
                f"{ANCILLARY_VERSION}. Rebuild it."
            )
        anc = {
            "tide_coef": ds["tide_coef"].values.astype(np.float64),
            "p_ref": ds["p_ref"].values.astype(np.float64),
            "hour_offset": float(ds.attrs["hour_offset"]),
            "source_size_bytes": int(ds.attrs["source_size_bytes"]),
            "source_file": str(ds.attrs["source_file"]),
            "path": str(path),
        }

    n_tidal = n_design_columns() - N_NON_TIDAL
    if anc["tide_coef"].shape != (n_tidal, NPTS):
        raise MERRA2UnavailableError(
            f"{path}: tide_coef is {anc['tide_coef'].shape}, expected {(n_tidal, NPTS)}"
        )
    _ancillary_cache[key] = anc
    return anc


def clear_caches() -> None:
    """Drop the per-worker caches. For tests that rebuild ancillary files between cases."""
    _tree_cache.clear()
    _slp_cache.clear()
    _ancillary_cache.clear()


# ---------------------------------------------------------------------------------------------
# the runtime correction
# ---------------------------------------------------------------------------------------------


def inverse_barometer_at(
    lat: np.ndarray,
    lon: np.ndarray,
    times: np.ndarray,
    slp_data_dir: str | Path | None = None,
    ancillary_data_dir: str | Path | None = None,
    grid_file: str | Path | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Air-tide-free inverse barometer in metres at each (lat, lon, time), plus provenance.

    Each observation is assigned to its nearest llc90 cell and interpolated linearly in time
    between the bracketing hourly records, matching the per-sample sampling the comparison
    against `inv_bar_cor` was built on.

    Samples are grouped by calendar year and each group sampled against its own annual file,
    with the record *after* the last hour of a year taken from the next year's file. That
    wrap-around is not an edge case to tolerate but the normal state of every 31 December
    granule: the along-track record runs to 23:59, interpolation needs the record on both
    sides, and the hour after 23:00Z on 31 December lives in the next file. Taking the year
    from the first timestamp instead would fail one granule a year, permanently.

    Raises ``MERRA2UnavailableError`` if any year's file or ancillary cannot cover its samples.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    times = np.asarray(times, dtype="datetime64[ns]")
    if not (lat.shape == lon.shape == times.shape):
        raise ValueError(
            f"lat {lat.shape}, lon {lon.shape} and times {times.shape} must match"
        )

    ib = np.full(lat.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(lat) & np.isfinite(lon) & ~np.isnat(times)
    if not finite.any():
        return ib, {"merra2_years": "", "merra2_source_files": ""}

    years = times.astype("datetime64[Y]").astype(int) + 1970
    used: set[int] = set()
    for year in sorted({int(y) for y in years[finite]}):
        sel = finite & (years == year)
        ib[sel], spanned = _ib_one_year(
            int(year),
            lat[sel],
            lon[sel],
            times[sel],
            slp_data_dir,
            ancillary_data_dir,
            grid_file,
        )
        used.update(spanned)

    files = ",".join(f"{SLP_PREFIX}_{y}" for y in sorted(used))
    return ib, {
        # Both years when the granule crosses 31 December, so the attrs name every file the
        # values actually came from rather than only the one the timestamps nominally fall in.
        "merra2_years": ",".join(str(y) for y in sorted(used)),
        "merra2_source_files": files,
        "ib_coeff_m_per_pa": IB_COEFF_M_PER_PA,
        "air_tide_removed": "S1,S2,S3 with annual and semiannual modulation",
    }


def _load_year(year: int, slp_data_dir, ancillary_data_dir) -> tuple:
    """
    A year's SLP handle and ancillary, with the staleness checks that make the pair trustworthy.

    Both refusals exist because the alternative is a correction that quietly degrades: a grown
    SLP file means the stored `p_ref` is short *and* the harmonic fit saw only part of the year,
    and a mismatched `hour_offset` means the tide is evaluated at the wrong phase.
    """
    anc = load_ancillary(year, ancillary_data_dir)
    slp = load_slp(year, slp_data_dir)

    if slp.size_bytes != anc["source_size_bytes"]:
        raise MERRA2UnavailableError(
            f"{slp.path} is {slp.size_bytes} bytes but the {year} ancillary was built from "
            f"{anc['source_size_bytes']} bytes. The SLP file changed; rebuild the ancillary."
        )
    if slp.hour_offset != anc["hour_offset"]:
        raise MERRA2UnavailableError(
            f"hour_offset {slp.hour_offset} does not match the {year} ancillary's "
            f"{anc['hour_offset']}"
        )
    # The ancillary's p_ref is one entry per hour the fit saw, so it, not the file, sets the
    # reach. They are equal unless the file grew, which the size check already rejects.
    return slp, anc, min(slp.n_records, anc["p_ref"].size)


def _ib_one_year(
    year: int,
    lat: np.ndarray,
    lon: np.ndarray,
    times: np.ndarray,
    slp_data_dir,
    ancillary_data_dir,
    grid_file,
) -> tuple[np.ndarray, set[int]]:
    """
    Inverse barometer in metres for samples whose timestamps fall in ``year``, and the set of
    years whose files were read.

    Reads the hourly window bracketing the samples, extending into the next year's file when
    the last sample falls after that year's final record. Every 31 December granule needs that:
    the along-track record runs past 23:00Z and linear interpolation needs the hour on both
    sides of each sample.
    """
    slp, anc, reach = _load_year(year, slp_data_dir, ancillary_data_dir)

    frac = slp.fractional_record(times)
    if np.nanmin(frac) < 0.0:
        raise MERRA2UnavailableError(
            f"MERRA2 {year} starts {slp.record_time(0):%Y-%m-%d %H:00}Z but the granule needs "
            f"{np.nanmin(times)}"
        )

    lo = int(np.floor(np.nanmin(frac)))
    hi = int(np.ceil(np.nanmax(frac))) + 1
    if lo >= reach:
        raise MERRA2UnavailableError(
            f"MERRA2 {year} reaches {slp.record_time(reach - 1):%Y-%m-%d %H:00}Z but the "
            f"granule needs {np.nanmax(times)}"
        )

    # Subtract the tide from the *field*, before any sampling. Taking it off the per-sample IB
    # instead would leave the reference pressure carrying a tide the local pressure no longer
    # has, i.e. a spurious globally uniform oscillation.
    in_year = min(hi, reach)
    field = slp.records(lo, in_year) - tide_pa(anc["tide_coef"], lo, in_year)
    p_ref_block = anc["p_ref"][lo:in_year]

    years_used = {year}
    if hi > reach:
        # Samples run past this year's last available record. Two very different reasons:
        #
        #   the file is complete       the samples are after 23:00Z on 31 December, and the
        #                              hour they need is record 0 of the next year's file.
        #                              Normal, and every 31 December granule hits it.
        #   the file is short          MERRA2 has not published that far yet. The next year's
        #                              record 0 is then NOT the next hour, so splicing it
        #                              would silently substitute pressure from months later.
        #
        # Only the first is recoverable, so the completeness of *this* file decides, not
        # whether the next one happens to exist.
        if slp.partial or reach < slp.n_records:
            raise MERRA2UnavailableError(
                f"MERRA2 {year} reaches {slp.record_time(reach - 1):%Y-%m-%d %H:00}Z but the "
                f"granule needs {np.nanmax(times)}"
            )
        n_next = hi - reach
        nxt, nxt_anc, nxt_reach = _load_year(year + 1, slp_data_dir, ancillary_data_dir)
        if nxt_reach < n_next:
            raise MERRA2UnavailableError(
                f"the granule crosses into {year + 1}, which reaches "
                f"{nxt.record_time(nxt_reach - 1):%Y-%m-%d %H:00}Z but the granule needs "
                f"{np.nanmax(times)}"
            )
        # The next year's own tide model and reference pressure apply on its side of the
        # boundary: the two years are fitted independently, and this is the only way to
        # interpolate across the boundary at all.
        field = np.concatenate(
            [field, nxt.records(0, n_next) - tide_pa(nxt_anc["tide_coef"], 0, n_next)]
        )
        p_ref_block = np.concatenate([p_ref_block, nxt_anc["p_ref"][:n_next]])
        years_used.add(year + 1)

    cell, _ = nearest_cell(lat, lon, grid_file)
    n_block = field.shape[0]
    # The clip is a no-op given the checks above, which is the point: every sample's bracketing
    # pair is inside the block, so nothing is evaluated against a clamped edge record.
    rel = np.clip(frac - lo, 0.0, n_block - 1.0)
    i0 = np.floor(rel).astype(int)
    i1 = np.minimum(i0 + 1, n_block - 1)
    w = rel - i0

    p = (1.0 - w) * field[i0, cell] + w * field[i1, cell]
    p_ref = (1.0 - w) * p_ref_block[i0] + w * p_ref_block[i1]
    return -IB_COEFF_M_PER_PA * (p - p_ref), years_used


# ---------------------------------------------------------------------------------------------
# the offline builder
# ---------------------------------------------------------------------------------------------


def ocean_area_weights(grid_geometry: str | Path) -> np.ndarray:
    """
    Ocean-area weights per compact llc90 cell, for the reference-pressure average.

    ``grid_geometry`` is either an ECCO grid NetCDF holding ``rA`` and ``hFacC`` (e.g.
    ECCO-GRID.nc) or a directory of MITgcm binaries holding ``RAC.data`` and ``hFacC.data``.
    Both are supported because the two disagree: on llc90 the NetCDF marks 60,646 wet cells
    and the binaries 60,570, differing on 252 cells all on the Antarctic margin between 80S
    and 62S. That is two grid vintages, not a thresholding artifact (hFacC is a clean 0 or 1
    on every disagreeing cell in both files).

    The consequence is bounded and structureless: it shifts the reference pressure by 0.38 Pa,
    a globally uniform 0.041 mm of IB. That is 4% of the 0.93 mm `inv_bar_cor` step this
    correction exists to remove, and because the reference pressure is one scalar per hour it
    cannot introduce any spatial pattern. The builder records which file it used, the wet-cell
    count and the total ocean area, so a vintage change is visible rather than silent.

    Area weighting is not optional: llc90's tropical refinement means an unweighted cell mean
    badly over-represents small cells (residual std against `inv_bar_cor` 12.50 mm unweighted
    against 9.13 mm weighted).

    Ocean-only, not land-inclusive. `int_ocean h dA = 0` holds only for the ocean-area mean,
    which is what ocean mass conservation requires, and it is also the lower-residual choice.
    The two differ by a globally uniform, time-varying offset that over one year swings from
    +68 Pa in January to -131 Pa in July, so the choice cannot affect any spatial pattern but
    it moves the global mean by more than the differences this correction is resolving.

    Neither area nor mask is in `grids/ECCO_llc90.nc`, which is why the reference pressure is
    precomputed here rather than computed at transformation time.
    """
    path = Path(grid_geometry)
    if path.is_dir():
        area = _read_compact_binary(path / "RAC.data")
        wet = _read_compact_binary(path / "hFacC.data") > 0.0
    else:
        with xr.open_dataset(path) as ds:
            for name in ("rA", "hFacC"):
                if name not in ds:
                    raise ValueError(f"{path} has no {name}; need rA and hFacC")
            area = _tiles_to_compact(ds["rA"].values.astype(np.float64))
            # the surface level of hFacC is the wet mask
            surface = ds["hFacC"].isel({ds["hFacC"].dims[0]: 0})
            wet = _tiles_to_compact(surface.values.astype(np.float64)) > 0.0
    if area.size != NPTS:
        raise ValueError(f"{path}: {area.size} cells, expected {NPTS}")
    return area * wet


def _read_compact_binary(path: Path) -> np.ndarray:
    """First record of an MITgcm compact llc90 binary as (NPTS,) float64."""
    arr = np.fromfile(path, dtype=DTYPE, count=NPTS)
    if arr.size != NPTS:
        raise ValueError(f"{path}: expected {NPTS} values, got {arr.size}")
    return arr.astype(np.float64)


def build_ancillary(
    year: int,
    grid_geometry: str | Path,
    slp_data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    block_hours: int = 744,
) -> Path:
    """
    Fit the air tide for one year and write the ancillary file the runtime path reads.

    Two passes over the annual SLP file in month-sized blocks, a few hundred MB resident:
    accumulate the normal equations, then subtract the fit and reduce the filtered field to its
    hourly ocean-area mean. Fitting per year rather than once for the whole archive costs
    nothing and sidesteps the faint 1995-2000 / 2001-2007 step that looks like a MERRA-2
    observing-system change; tropical S2 is stationary to 1.8% across 1992-2025, so a single
    climatology would also have worked.

    Lunar M2 is deliberately left in. The DAC removes only solar air tides, so matching the
    producer means leaving it, and it is not a function of local solar time so this model could
    not represent it anyway.
    """
    base = Path(slp_data_dir) if slp_data_dir is not None else slp_dir()
    slp = MERRA2SLP(base, year)
    weights = ocean_area_weights(grid_geometry)
    weight_sum = weights.sum()

    n = slp.n_records
    hours = np.arange(n, dtype=np.float64)
    x = design(hours)
    ncol = x.shape[1]
    edges = list(range(0, n, block_hours)) + [n]
    blocks = [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:]) if hi > lo]

    logger.info(
        "fitting air tide for %s: %d records, %d coefficients, %d blocks",
        year,
        n,
        ncol,
        len(blocks),
    )

    xtx = np.zeros((ncol, ncol))
    xty = np.zeros((ncol, NPTS))
    for lo, hi in blocks:
        block = slp.records(lo, hi)
        xb = x[lo:hi]
        xtx += xb.T @ xb
        xty += xb.T @ block
    coef = np.linalg.solve(xtx, xty)
    tide_coef = coef[N_NON_TIDAL:]

    # Second pass: the reference pressure is the ocean-area mean of the *filtered* field, so it
    # cannot be derived from the raw-field mean plus a correction without re-reading.
    p_ref = np.empty(n, dtype=np.float64)
    for lo, hi in blocks:
        filtered = slp.records(lo, hi) - tide_pa(tide_coef, lo, hi)
        p_ref[lo:hi] = (filtered @ weights) / weight_sum

    amp_s1 = np.hypot(tide_coef[0], tide_coef[1])
    amp_s2 = np.hypot(tide_coef[10], tide_coef[11])
    logger.info(
        "%s: mean |S1| %.1f Pa, mean |S2| %.1f Pa, p_ref %.1f..%.1f Pa",
        year,
        np.abs(amp_s1).mean(),
        np.abs(amp_s2).mean(),
        p_ref.min(),
        p_ref.max(),
    )

    ds = xr.Dataset(
        {
            "tide_coef": (("coef", "cell"), tide_coef),
            "p_ref": (("record",), p_ref),
        },
        attrs={
            "ancillary_version": ANCILLARY_VERSION,
            "year": year,
            "n_records": n,
            "hour_offset": slp.hour_offset,
            "source_file": slp.path.name,
            "source_size_bytes": slp.size_bytes,
            "source_is_partial_year": int(slp.partial),
            "grid_geometry": str(grid_geometry),
            # The two llc90 grid vintages disagree on 252 Antarctic-margin cells, worth 0.38 Pa
            # of reference pressure. Recorded so a vintage change shows up in the output.
            "ocean_cells": int((weights > 0).sum()),
            "ocean_area_m2": float(weight_sum),
            "harmonics": ",".join(str(k) for k in HARMONICS),
            "seasonal_orders": ",".join(str(m) for m in SEASONAL),
            "hours_per_year": HOURS_PER_YEAR,
            "n_design_columns": ncol,
            "n_non_tidal_columns": N_NON_TIDAL,
            "ib_coeff_m_per_pa": IB_COEFF_M_PER_PA,
            "rho_seawater": RHO_SEAWATER,
            "gravity": GRAVITY,
            "reference_pressure": "ocean-area-weighted mean of the air-tide-filtered field",
        },
    )
    ds["tide_coef"].attrs = {
        "long_name": "solar air tide regression coefficients, tidal columns only",
        "units": "Pa",
        "comment": "design columns N_NON_TIDAL: of merra2_ib.design(); cells in MITgcm compact order",
    }
    ds["p_ref"].attrs = {
        "long_name": "ocean-area-weighted mean sea level pressure of the filtered field",
        "units": "Pa",
    }

    out = ancillary_path(year, out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    logger.info("wrote %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return out


def _parse_years(spec: str) -> list[int]:
    """Parse a year spec: '1992-2026', '2020,2024', or '2025' -> a sorted list of years."""
    years: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            years.update(range(int(a), int(b) + 1))
        else:
            years.add(int(part))
    return sorted(years)


def _is_current(out: Path, year: int, slp_data_dir) -> bool:
    """True if an existing ancillary file matches this code version and the SLP file on disk."""
    base = Path(slp_data_dir) if slp_data_dir else slp_dir()
    size = (base / f"{SLP_PREFIX}_{year}").stat().st_size
    with xr.open_dataset(out) as ds:
        return (
            int(ds.attrs.get("ancillary_version", -1)) == ANCILLARY_VERSION
            and int(ds.attrs.get("source_size_bytes", -1)) == size
        )


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Build the MERRA2 inverse-barometer ancillary files."
    )
    ap.add_argument("--years", required=True, help='e.g. "1992-2026" or "2020,2025"')
    ap.add_argument(
        "--grid-geometry",
        required=True,
        help="ECCO llc90 grid file holding rA and hFacC (e.g. ECCO-GRID.nc)",
    )
    ap.add_argument("--slp-dir", default=None, help="defaults to MERRA2_SLP_DIR")
    ap.add_argument(
        "--out-dir", default=None, help="defaults to MERRA2_IB_ANCILLARY_DIR"
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="rebuild years whose ancillary is already current",
    )
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    years = _parse_years(a.years)
    built, skipped, failed = [], [], []
    for year in years:
        out = ancillary_path(year, a.out_dir)
        try:
            if out.exists() and not a.force and _is_current(out, year, a.slp_dir):
                logger.info("%s is current, skipping (use --force to rebuild)", out)
                skipped.append(year)
                continue
            build_ancillary(year, a.grid_geometry, a.slp_dir, a.out_dir)
            built.append(year)
        except Exception as e:
            logger.error("%s failed: %s", year, e)
            failed.append(year)

    logger.info(
        "built %d, skipped %d, failed %d%s",
        len(built),
        len(skipped),
        len(failed),
        f" ({failed})" if failed else "",
    )
    return 1 if failed else 0


if __name__ == "__main__":
    import sys

    # Run directly (`python ecco_pipeline/utils/processing_utils/merra2_ib.py`), matching how
    # run_pipeline.py is invoked: top-level modules resolve from the ecco_pipeline/ directory.
    _PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _PKG not in sys.path:
        sys.path.insert(0, _PKG)
    os.chdir(_PKG)
    raise SystemExit(main(sys.argv[1:]))
