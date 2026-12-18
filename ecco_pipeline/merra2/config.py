"""Fixed facts about the MERRA2 products the store uses, and the settings that locate it."""

from datetime import datetime
from pathlib import Path

# M2I1NXASM: hourly *instantaneous* single-level diagnostics, on the hour (00:00..23:00Z).
# SLP is the field. Instantaneous, not the time-averaged tavg1 collections centred on :30,
# because the IB is evaluated at each observation's own time.
SLP_SHORT_NAME = "M2I1NXASM"
SLP_VERSION = "5.12.4"
SLP_CONCEPT_ID = "C1276812820-GES_DISC"
SLP_DOI = "10.5067/3Z173KIE2TPD"

# M2C0NXASM: time-invariant constants. FROCEAN (ocean fraction per cell) weights the
# reference pressure.
CONST_SHORT_NAME = "M2C0NXASM"
CONST_CONCEPT_ID = "C1276812819-GES_DISC"
CONST_DOI = "10.5067/ME5QX6Q5IGGU"

PROVIDER = (
    "gesdisc"  # substring of the data URL host, as CMRGranule.extract_url expects
)

CITATION = (
    "Gelaro, R., et al. (2017). The Modern-Era Retrospective Analysis for Research and "
    "Applications, Version 2 (MERRA-2). J. Climate, 30, 5419-5454, "
    "doi:10.1175/JCLI-D-16-0758.1"
)

# Native grid: 361 latitudes from -90 by 0.5, 576 longitudes from -180 by 0.625.
NLAT, NLON = 361, 576
LAT0, DLAT = -90.0, 0.5
LON0, DLON = -180.0, 0.625
HOURS_PER_DAY = 24

# MERRA2 starts 1980; the store only needs to cover the altimetry record.
DEFAULT_START = datetime(1992, 1, 1)

SLP_PREFIX = "MERRA2_SLP"


def _setting(name: str, default):
    # Imported inside the call so an older global_settings.py without these names still
    # imports, and so tests can monkeypatch the attribute.
    from conf import global_settings

    return getattr(global_settings, name, default)


def merra2_dir() -> Path:
    return Path(_setting("MERRA2_DIR", "data/merra2"))


def store_start() -> datetime:
    return _setting("MERRA2_START", DEFAULT_START)


def slp_path(day: datetime, base: Path | None = None) -> Path:
    base = Path(base) if base is not None else merra2_dir()
    return base / "slp" / f"{day:%Y}" / f"{SLP_PREFIX}_{day:%Y%m%d}.nc"


def const_path(base: Path | None = None) -> Path:
    base = Path(base) if base is not None else merra2_dir()
    return base / "MERRA2_const_FROCEAN.nc"
