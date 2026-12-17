"""
Upstream inputs a dataset's transformation needs besides its own granules.

Declared per dataset with ``requires: [merra2_slp]``. A dependency answers two questions for
the transformation factory:

    covers(date)        can a granule on this date be transformed yet? Past the input's
                        coverage the granule is *held*: no doc, no placeholder, picked up by
                        the first run after the input extends.
    fingerprint(date)   an id for exactly the input data a granule on this date reads. It is
                        stored on the transformation doc, and a mismatch on a later run means
                        the input was reissued upstream, so the granule is re-transformed.

Only MERRA2 SLP exists today. Its state is read once per factory from the Solr docs the
``merra2`` step writes.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

logger = logging.getLogger("pipeline")

KNOWN = ("merra2_slp",)


class MERRA2SLPDependency:
    name = "MERRA2 SLP"

    def __init__(
        self,
        day_checksums: dict[datetime, str],
        coverage_end: datetime | None,
        climatology_id: str,
    ):
        self.day_checksums = day_checksums
        self._end = coverage_end
        self.climatology_id = climatology_id
        self._fp_cache: dict[str, str] = {}

    @classmethod
    def from_solr(cls) -> "MERRA2SLPDependency":
        from merra2 import climatology, store

        docs = store.load_day_docs()
        status = store.read_status()
        end = None
        if status and status.get("coverage_end_dt"):
            end = store._parse_dt(status["coverage_end_dt"])
        meta = climatology.read_meta()
        clim_id = climatology.fingerprint_id(meta) if meta else ""
        if not clim_id:
            # Without a climatology nothing can be transformed; hold everything rather than
            # dispatch granules that would all fail.
            end = None
        return cls(
            {d: doc.get("checksum_s", "") for d, doc in docs.items()}, end, clim_id
        )

    @property
    def coverage_end(self) -> str:
        return self._end.strftime("%Y-%m-%dT%H:%M:%SZ") if self._end else "nothing"

    @staticmethod
    def _day(date_dt: str) -> datetime:
        return datetime.strptime(date_dt[:10], "%Y-%m-%d")

    def covers(self, date_dt: str) -> bool:
        """A daily granule needs every hour of its day and 00:00Z of the next."""
        if self._end is None:
            return False
        return self._day(date_dt) + timedelta(days=1) <= self._end

    def fingerprint(self, date_dt: str | None) -> str:
        from merra2 import store
        from utils.processing_utils import merra2_ib

        if not date_dt:
            return ""
        if date_dt not in self._fp_cache:
            days = merra2_ib.inputs_for(self._day(date_dt))
            checksums = [self.day_checksums.get(d, "") for d in days]
            self._fp_cache[date_dt] = store.fingerprint(checksums, self.climatology_id)
        return self._fp_cache[date_dt]


def for_config(config: dict):
    """The dataset's dependency, or None. Unknown names fail loudly at factory start."""
    requires = config.get("requires") or []
    unknown = [r for r in requires if r not in KNOWN]
    if unknown:
        raise ValueError(
            f"{config.get('ds_name')}: unknown requires {unknown}; known {KNOWN}"
        )
    if "merra2_slp" in requires:
        return MERRA2SLPDependency.from_solr()
    return None
