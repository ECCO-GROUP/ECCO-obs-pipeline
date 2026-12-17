"""
python -m merra2 sync [--start YYYY-MM-DD] [--end YYYY-MM-DD]
python -m merra2 build-climatology [--years 1992-2025] [--workers N]
python -m merra2 status

Run from ecco_pipeline/, like run_pipeline.py. ``sync`` is what the pipeline's merra2 step runs;
calling it directly is for the initial backfill, which is long (about 12,800 days from 1992).
"""

import argparse
import logging
import sys
from datetime import datetime


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m merra2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync", help="fetch new or reissued MERRA2 SLP days")
    s.add_argument("--start", type=lambda v: datetime.strptime(v, "%Y-%m-%d"))
    s.add_argument("--end", type=lambda v: datetime.strptime(v, "%Y-%m-%d"))
    s.add_argument("--workers", type=int)
    c = sub.add_parser("build-climatology", help="fit the fixed air-tide climatology")
    c.add_argument("--years", default="1992-2025")
    c.add_argument("--workers", type=int, default=4)
    sub.add_parser("status", help="print store coverage")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.cmd == "sync":
        from merra2 import fetch

        print(fetch.sync(a.start, a.end, a.workers))
    elif a.cmd == "build-climatology":
        from merra2 import climatology

        y0, y1 = (int(v) for v in a.years.split("-"))
        print(climatology.build((y0, y1), workers=a.workers))
    else:
        from merra2 import climatology, store

        print(store.read_status())
        print(climatology.read_meta())
    return 0


if __name__ == "__main__":
    sys.exit(main())
