import ctypes
import hashlib
import re
from datetime import datetime


def md5(fname: str) -> str:
    """
    Creates md5 checksum from file
    """
    hash_md5 = hashlib.md5()

    # 1 MB reads keep the post-download checksum off the critical path for large
    # granules (vs. many tiny 4 KB reads).
    with open(fname, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def get_date(regex: str, fname: str) -> str:
    """
    Extracts date from file name using regex
    """
    ex = re.compile(regex)
    match = re.search(ex, fname)
    date = match.group()
    return date


def get_hemi(fname: str) -> str:
    """
    Extracts hemisphere from file name
    """
    if "_nh_" in fname:
        return "nh"
    if "_sh_" in fname:
        return "sh"
    return ""


def valid_date(filename: str, config: dict) -> bool:
    """
    Determines if date in filename falls within start/end time bounds
    """
    file_date = get_date(config["filename_date_regex"], filename)
    file_date_dt = datetime.strptime(file_date, config["filename_date_fmt"])
    start_dt = datetime.strptime(config["start"], "%Y%m%dT%H:%M:%SZ")
    end_dt = (
        datetime.now()
        if config["end"] == "NOW"
        else datetime.strptime(config["end"], "%Y%m%dT%H:%M:%SZ")
    )

    if file_date_dt >= start_dt and file_date_dt <= end_dt:
        return True
    return False


def quiet_hdf5_errors() -> None:
    """
    Turn off HDF5's automatic error printing in the calling thread.

    netCDF-C turns it off only in the thread that loads the library, so every file created
    from a worker thread prints a 25-line HDF5-DIAG trace for the "does this file exist yet"
    probe that precedes the create. The write succeeds; a 2500-day MERRA2 sync buries
    its real errors under 60,000 such lines. Errors still reach Python as exceptions through
    netCDF-C's return codes; only the stderr print goes. A no-op where the symbol is not
    reachable, which costs the noise, nothing else.
    """
    import netCDF4  # noqa: F401  # loads the HDF5 that netCDF-C uses, so the symbol resolves

    try:
        set_auto = ctypes.CDLL(None).H5Eset_auto2
    except (OSError, AttributeError):
        return
    set_auto.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    set_auto(0, None, None)  # H5E_DEFAULT, no handler
