"""Holding granules past MERRA2 coverage, and fingerprint invalidation, in the factory."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from transformations import dependencies
from transformations.dependencies import MERRA2SLPDependency


def dep(end="2026-08-01T23:00:00", checksums=None, clim="c1"):
    days = checksums or {datetime(2026, 7, d): f"k{d}" for d in range(1, 32)}
    days.setdefault(datetime(2026, 8, 1), "k32")
    return MERRA2SLPDependency(days, datetime.fromisoformat(end) if end else None, clim)


def test_covers_needs_the_whole_day_and_the_next_midnight():
    d = dep()
    assert d.covers("2026-07-31T00:00:00Z")  # needs 08-01 00Z, which exists
    assert not d.covers("2026-08-01T00:00:00Z")  # needs 08-02 00Z
    assert not dep(end=None).covers("2020-01-01T00:00:00Z")


def test_fingerprint_changes_when_either_input_day_is_reissued():
    a = dep().fingerprint("2026-07-10T00:00:00Z")
    reissued = {datetime(2026, 7, d): f"k{d}" for d in range(1, 32)}
    reissued[datetime(2026, 7, 11)] = "NEW"
    assert dep(checksums=reissued).fingerprint("2026-07-10T00:00:00Z") != a
    assert dep(checksums=reissued).fingerprint(
        "2026-07-12T00:00:00Z"
    ) == dep().fingerprint("2026-07-12T00:00:00Z")


def test_fingerprint_changes_with_the_climatology():
    assert dep(clim="c1").fingerprint("2026-07-10") != dep(clim="c2").fingerprint(
        "2026-07-10"
    )


def test_unknown_requirement_is_rejected():
    with pytest.raises(ValueError, match="unknown requires"):
        dependencies.for_config({"ds_name": "x", "requires": ["era5"]})


def test_no_requirement_means_no_dependency():
    assert dependencies.for_config({"ds_name": "x"}) is None


# --- factory behaviour -------------------------------------------------------------------


def _factory(dependency, granules, txs=()):
    from transformations.transformation_factory import TxJobFactory

    f = TxJobFactory.__new__(TxJobFactory)
    f.ds_name = "DS"
    f.t_version = 3.0
    f.grids = ["ECCO_llc90"]
    field = MagicMock()
    field.name = "ssha"
    f.fields = [field]
    f.harvested_granules = granules
    f.dependency = dependency
    f.waiting_count = 0
    f.run_id = "run"
    f._txs = list(txs)
    return f


def _granule(day):
    return {
        "filename_s": f"g_{day}.nc",
        "date_dt": f"{day}T00:00:00Z",
        "checksum_s": "src",
        "pre_transformation_file_path_s": f"/x/g_{day}.nc",
        "file_size_l": 1000,
    }


def _run_get_tx_jobs(f):
    with (
        patch(
            "transformations.transformation_factory.solr_utils.solr_query",
            return_value=f._txs,
        ),
        patch("transformations.transformation_factory.solr_utils.commit_solr"),
        patch.object(f, "need_to_transform", return_value=True),
        patch.object(f, "record_recovered"),
    ):
        return f.get_tx_jobs()


def test_granules_past_coverage_are_held_not_dispatched():
    f = _factory(
        dep(), [_granule("2026-07-30"), _granule("2026-08-01"), _granule("2026-08-05")]
    )
    jobs = _run_get_tx_jobs(f)
    assert [g["filename_s"] for g, _ in jobs] == ["g_2026-07-30.nc"]
    assert f.waiting_count == 2


def _tx(day, fingerprint, version=3.0, path=None, doc_id="t1", success=True):
    return {
        "id": doc_id,
        "pre_transformation_file_path_s": f"/x/g_{day}.nc",
        "field_s": "ssha",
        "grid_name_s": "ECCO_llc90",
        "success_b": success,
        "transformation_version_f": version,
        "origin_checksum_s": "src",
        "input_fingerprint_s": fingerprint,
        "transformation_file_path_s": path or f"/out/{doc_id}.nc",
    }


def test_held_granule_outputs_from_an_older_version_are_retired(tmp_path):
    """
    After a t_version bump the covered days re-transform and the held ones cannot, so
    keeping the held days' old outputs would aggregate one year from two methods.
    """
    old_out = tmp_path / "old.nc"
    old_out.write_text("x")
    current_out = tmp_path / "current.nc"
    current_out.write_text("x")
    txs = [
        _tx("2026-08-05", None, version=2.0, path=str(old_out), doc_id="old"),
        _tx("2026-08-06", None, version=1.0, doc_id="placeholder", success=False),
        _tx("2026-08-07", "fp", version=3.0, path=str(current_out), doc_id="current"),
    ]
    granules = [_granule("2026-08-05"), _granule("2026-08-06"), _granule("2026-08-07")]
    f = _factory(dep(), granules, txs)
    with patch("transformations.transformation_factory.solr_utils.solr_update") as upd:
        assert _run_get_tx_jobs(f) == []
    assert f.waiting_count == 3
    assert upd.call_args.args[0] == {"delete": ["old", "placeholder"]}
    assert not old_out.exists()
    assert current_out.exists()


def test_held_granules_retire_nothing_at_the_current_version_or_on_other_grids():
    other_grid = _tx("2026-08-05", None, version=2.0, doc_id="llc270")
    other_grid["grid_name_s"] = "ECCO_llc270"
    f = _factory(
        dep(),
        [_granule("2026-08-05")],
        [_tx("2026-08-05", "fp", version=3.0), other_grid],
    )
    with patch("transformations.transformation_factory.solr_utils.solr_update") as upd:
        _run_get_tx_jobs(f)
    upd.assert_not_called()


def test_current_fingerprint_is_not_retransformed():
    d = dep()
    day = "2026-07-10"
    f = _factory(d, [_granule(day)], [_tx(day, d.fingerprint(f"{day}T00:00:00Z"))])
    assert _run_get_tx_jobs(f) == []


def test_reissued_merra2_day_retransforms_the_granule():
    day = "2026-07-10"
    old = dep().fingerprint(f"{day}T00:00:00Z")
    reissued = {datetime(2026, 7, dd): f"k{dd}" for dd in range(1, 32)}
    reissued[datetime(2026, 7, 10)] = "NEW"
    f = _factory(dep(checksums=reissued), [_granule(day)], [_tx(day, old)])
    with patch.object(f, "recoverable_from_disk", return_value=None):
        jobs = _run_get_tx_jobs(f)
    assert len(jobs) == 1


def test_doc_without_a_fingerprint_is_accepted():
    """Docs from before fingerprints existed are not rerun by adopting them."""
    day = "2026-07-10"
    f = _factory(dep(), [_granule(day)], [_tx(day, None)])
    assert _run_get_tx_jobs(f) == []


def _start(f, waiting):
    def run():
        f.waiting_count = waiting
        return "All transformations successful"

    with (
        patch.object(f, "_run", side_effect=run),
        patch(
            "transformations.transformation_factory.solr_utils.solr_query",
            return_value=[{"id": "ds1"}],
        ),
        patch("transformations.transformation_factory.solr_utils.solr_update") as upd,
    ):
        status = f.start_factory()
    return status, upd


def test_waiting_granules_are_reported_and_recorded():
    f = _factory(dep(), [_granule("2026-08-05")])
    status, upd = _start(f, 3)
    assert "3 granule(s) waiting on MERRA2 SLP" in status
    assert upd.call_args.args[0][0]["waiting_granules_i"] == {"set": 3}


def test_cleared_backlog_resets_the_waiting_count():
    """Without the zero write the dataset doc would report the old backlog forever."""
    f = _factory(dep(), [_granule("2026-07-10")])
    status, upd = _start(f, 0)
    assert "waiting" not in status
    assert upd.call_args.args[0][0]["waiting_granules_i"] == {"set": 0}


def test_dataset_without_a_dependency_writes_no_waiting_fields():
    f = _factory(None, [_granule("2026-07-10")])
    _, upd = _start(f, 0)
    upd.assert_not_called()
