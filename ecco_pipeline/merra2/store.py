"""
What the MERRA2 store holds, as recorded in Solr, and what that means for dependents.

One ``type_s:merra2_day`` doc per day of native SLP on disk, plus one
``type_s:merra2_status`` doc. The day docs are the source of truth for coverage and for the
fingerprint a dependent transformation records, so a day reissued upstream (a new checksum)
invalidates exactly the granules that read it.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta

from merra2 import config
from utils.pipeline_utils import solr_utils

logger = logging.getLogger("pipeline")

DATASET = (
    "MERRA2_SLP"  # dataset_s on the store's docs, so the run summary can count them
)
DAY_TYPE = "merra2_day"
STATUS_TYPE = "merra2_status"
STATUS_ID = "merra2_status"
SOLR_DT = "%Y-%m-%dT%H:%M:%SZ"


def day_id(day: datetime) -> str:
    return f"merra2_slp_{day:%Y%m%d}"


def _parse_dt(value: str) -> datetime:
    return datetime.strptime(value[:19], "%Y-%m-%dT%H:%M:%S")


def load_day_docs() -> dict[datetime, dict]:
    """{day: doc} for every successful day in the store."""
    docs = solr_utils.solr_query(
        [f"type_s:{DAY_TYPE}", "success_b:true"],
        fl="id,date_dt,checksum_s,file_path_s,cmr_updated_dt,source_granule_s",
    )
    return {_parse_dt(d["date_dt"]): d for d in docs}


def contiguous_end(days: set[datetime], start: datetime) -> datetime | None:
    """
    Last hour covered without a gap from ``start``, or None if ``start`` itself is missing.

    Coverage stops at the first missing day even if later days exist. A gap in the middle of
    the record must hold everything after it, or a granule two days past the gap would be
    processed while the gap itself waits, and the record would fill in out of order.
    """
    day = datetime(start.year, start.month, start.day)
    if day not in days:
        return None
    while day + timedelta(days=1) in days:
        day += timedelta(days=1)
    return day + timedelta(hours=config.HOURS_PER_DAY - 1)


def fingerprint(checksums: list[str], climatology_id: str) -> str:
    """Stable id for the MERRA2 inputs one granule's IB was computed from."""
    h = hashlib.md5()
    for c in checksums:
        h.update(c.encode())
        h.update(b"|")
    h.update(climatology_id.encode())
    return h.hexdigest()


def write_status(docs: dict[datetime, dict], extra: dict | None = None) -> dict:
    start = config.store_start()
    end = contiguous_end(set(docs), start)
    status = {
        "id": STATUS_ID,
        "type_s": STATUS_TYPE,
        "dataset_s": DATASET,
        "coverage_start_dt": start.strftime(SOLR_DT),
        "n_days_i": len(docs),
        "last_checked_dt": datetime.utcnow().strftime(SOLR_DT),
    }
    if end is not None:
        status["coverage_end_dt"] = end.strftime(SOLR_DT)
    if extra:
        status.update(extra)
    solr_utils.solr_update([status], commit=True)
    return status


def read_status() -> dict | None:
    docs = solr_utils.solr_query([f"type_s:{STATUS_TYPE}"], rows=1)
    return docs[0] if docs else None
