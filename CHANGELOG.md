# Changelog

All notable changes to ECCO-obs-pipeline are documented here.

Each major release is named after a marine animal, in the spirit of the ocean data this pipeline serves.
Version numbers follow [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`):

- **MAJOR** — breaking changes (incompatible config or schema changes)
- **MINOR** — new features, backwards-compatible
- **PATCH** — bug fixes and small improvements

---

## [Unreleased]

## [v2.5.0] — 2026-12-18

### Features

- **Per-grid dataset coverage**: `conf/grid_coverage.yaml` sets which datasets go to which grids,
  narrowing what `GRIDS` and `--grids_to_use` enable. Invalid coverage aborts the run at startup.
- **Grid registry**: a grid file missing its `name` or `type`, or reusing another file's `name`,
  now aborts the run instead of the grid silently going missing.
- The run summary records which datasets each grid covered (`grid_coverage`).
- **NASA_SSH_REF_ALONGTRACK_V11 inverse barometer from MERRA2** (`t_version` 3.0): `ssha` now uses
  an IB from MERRA2 SLP instead of the producer's `inv_bar_cor`, kept current by a new `merra2`
  stage ([ADR 0003](docs/adr/0003-merra2-inverse-barometer.md), [ADR 0004](docs/adr/0004-merra2-native-store.md)).
  **Set `MERRA2_DIR` in `global_settings.py`, authorize GES DISC for the Earthdata login, run
  `python -m merra2 sync` and `python -m merra2 build-climatology`, then reprocess
  NASA_SSH_REF_ALONGTRACK_V11 on all grids.**

### Bug Fixes

- **Grids whose `name` differs from their filename** (e.g. `polar_stereo_n_25km_demo`) failed to
  transform. They now load.
- **A moved or renamed grid file** left Solr pointing at the old path, which broke aggregation.
- **A newly enabled grid was transformed but never aggregated.** Enabling a grid now takes only a
  `GRIDS` edit.
- **TELLUS GRACE-FO counted every month as harvested on every run.**
- **ATL21_V004_daily outputs were monthly means dated as single days** (`t_version` 1.2); it is now
  harvested and transformed as one Granule per day.
  **Clear ATL21_V004_daily from Solr and its output directory, then reharvest and reprocess on all grids.**
- **Harvesting printed an HDF5-DIAG trace for every file it wrote**, such as each ATL daily slice.

### Behavior Changes

- **RDEFT4 is no longer transformed to TPOSE.** Existing RDEFT4/TPOSE output and Solr documents
  are left in place; **remove them manually if wanted.**
- A bare `--grids_to_use` now falls back to `GRIDS` instead of every grid in Solr.

---

## [v2.4.0] — 2026-11-03

### Bug Fixes

- **A crashed transformation run redid all its work** on the next run, even when every output on
  disk was valid. Valid outputs are now adopted instead of rebuilt.
- **Failed transformations could be recorded as successes** from their placeholder output files.
- **Transformation status was written to Solr only at the end of a run**, so a late crash lost
  the status of all completed work. It is now flushed in batches.
- **Every pipeline run exited 0**, even when every dataset failed or a precondition (Solr,
  `.netrc`, `OUTPUT_DIR`, grids) was missing. Exit codes are now `0` clean, `1` dataset or stage
  failures, `2` precondition abort, `3` unexpected error.
- **A misspelled `--dataset` wrote no run summary**, so the email digest reported the previous
  run's success. It now records a precondition abort.
- **Aggregation worker failures were discarded** and now reach Solr.
- **`run_pipeline` could not be imported** as a module.

### Removed

- **`solr_utils.clean_solr`**, which ran on every harvest and would have deleted all docs outside
  a dataset's config date range. A date-format bug meant it never deleted anything, so removing it
  changes no behavior.

### Improvements

- **Run records**: every run writes `logs/<run_id>/run_summary.json` and a `type_s:pipeline_run`
  Solr doc, including runs that abort. See `ecco_pipeline/monitoring/README.md`.
- The run summary counts only what that run touched, and tracks consecutive failures per dataset
  and stage.
- Granule, transformation and aggregation docs carry the `run_id_s` of the run that wrote them.
- **Email digest**: `monitoring/notify.py` sends a run digest, run by the new
  `scripts/run_pipeline_cron.sh`. **Set the optional `SMTP_*` / `NOTIFY_*` settings in
  `global_settings.py` to enable it.**
- **Dashboard**: shows the last run's outcome and warns when no run has been recorded in 10 days.

---

## [v2.3.0] — 2026-09-24

### Bug Fixes

- **Empty along-track granules crashed the transformation.**

### Improvements

- **Dataset schema**: `ds_schema.json` moved to draft-07 and gained the along-track and mapping
  options; `data_res` is required only for gridded sources.
- **Harvest throughput**: downloads reuse connections and concurrency is set by
  `HARVEST_MAX_WORKERS` (default 8), roughly 10x faster on a test collection.
- **Harvested granules are written to Solr in batches during the harvest**, so a large harvest is
  visible mid-run and survives an interruption.

### New Features

- **Along-track sources**: `source_type: along_track` with `lat_var` / `lon_var` bins 1-D satellite
  tracks into target cells ([ADR 0002](docs/adr/0002-alongtrack-nearest-cell-binning.md)).
  Adds `scipy`.
- **NASA_SSH_REF_ALONGTRACK_V11**: added, with `nasa_flag` masking and the DAC/IB correction.

---

## [v2.2.2] — 2026-07-08

### Bug Fixes

- **Full-archive reprocessing made Solr unresponsive** with a commit on every write. Writes are now
  batched and the Solr client retries with backoff.
- **Solr queries silently truncated at 300,000 results**, causing wrong job decisions on large
  datasets.
- **A transformation worker crash left no trace** and is now logged per granule; one bad granule
  no longer aborts the batch.
- **Rebuilding Solr docs for existing outputs** (e.g. after a Solr wipe) hung for minutes and then
  reported no work done.
- **`--multiprocesses` was capped at a quarter of the cores** for transformation; the requested
  value is now honored.

### Improvements

- **Transformation workers no longer talk to Solr**: the parent process does all Solr I/O in
  batches, so Solr load no longer grows with `--multiprocesses`
  ([ADR 0001](docs/adr/0001-transformation-parent-owns-solr-io.md)).
- Smaller Solr queries and per-worker caching of grids and mapping factors.

---

## [v2.2.1] — 2026-07-06

### Bug Fixes

- **Dependencies**: pinned `netcdf4>=1.6.4` to stop HDF5 `_Quantize` diagnostics flooding the logs.

---

## [v2.2.0] — 2026-07-06

### Bug Fixes

- **Transformation used nearest-neighbor resampling instead of radius bin averaging** for every
  dataset. Regridded outputs change; see Dataset Updates.

### Improvements

- **Dependency management**: moved from Conda to `uv` + `pyproject.toml`. **Install with `uv sync`;
  run with `uv run ...`.**
- **Dependencies**: updated `numpy`, `xarray`, `pyresample`, `pyproj` and `netcdf4` within the
  numpy 1.x line; Python stays 3.10.
- **CI**: pull requests to `main` run `ruff` and `pytest`.

### Dataset Updates

- **All non-deprecated datasets**: bumped `t_version` for the radius bin-averaging fix, so the next
  run re-transforms everything.
- **AMSR-2_OSI-408**: removed the `confidence_level` field, which the product no longer includes.

### New Features

- **NASA_SSH_REF_SIMPLE_GRID_V11**: added processing support with a quicklook validation notebook.

---

## [v2.1.1] — 2026-05-22

### Bug Fixes

- **Dashboard**: All-time totals now exclude deprecated datasets.

### Improvements

- **Dashboard**: deprecated datasets excluded from counts, Solr outage banner, data-freshness caption, Recent Activity → Dataset Inspector cross-link, Compact view for the inspector, hidden Streamlit Deploy button, ECCO favicon added.

---

## [v2.1.0] — 2026-05-22

### Bug Fixes

- **RDEFT4**: updated CMR concept ID to `C3205181648-NSIDC_CPRD` and provider host to `data.nsidc.earthdatacloud.nasa.gov`; the previous `NSIDC_ECS` collection no longer returns granules.

- **ATL20_V004**: bug fix in validation notebooks for improper opening of sample granules

### Dataset Updates

- **ATL21_V004_daily/monthly**: updated CMR concept ID to `C3826284331-NSIDC_CPRD` and provider host to `data.nsidc.earthdatacloud.nasa.gov`; the previous `NSIDC_ECS` collection no longer returns granules. Also created validation notebooks.

- **ATL21_V003**: deprecated in favor of `ATL21_V004`

---

## [v2.0.0] — 2026-05-21 — _Architeuthis dux_

### Breaking Changes

- **Solr schema migration required**: `date_dt` field migration, removal of `descendants` fields, and addition of observability fields. Existing Solr cores must be updated before running — see Migration Notes below. ([#106](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/106))
- **Globally shared runtime config**: pipeline configuration is now managed via a shared runtime config object rather than passed through individual function calls. Any code or scripts that directly call internal pipeline functions will need to be updated. ([#69](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/69))

### New Features

- **Pipeline Status Dashboard**: new dashboard for monitoring pipeline run status ([#109](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/109))
- **Parallelized harvesting**: enumeration and downloads are now parallelized across all web-scraped harvesters, significantly reducing harvest time ([#103](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/103))
- **Unit test suites**: full test coverage added for the harvester, transformation, utility, and aggregation modules ([#94](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/94), [#95](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/95), [#96](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/96))
- **ATL21 support**: added harvesting and processing support for the ATL21 dataset
- **AVHRR ice removal**: added support for AVHRR-based sea ice removal during transformation
- **Dataset config templates**: added reusable templates to simplify adding new dataset configurations
- **Improved CLI**: better argument parsing configuration to allow bypassing the interactive menu more reliably ([#68](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/68))

### Dataset Updates

- **G10016**: updated to v3 ([#86](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/86))
- **G02202**: updated to v5 ([#80](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/80))
- **LOCEAN**: deprecated v8, implemented support for v10 ([#85](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/85))
- **Sea ice dataset**: updated to v6.3, deprecated v6.2 ([#77](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/77))
- **MASCON**: deprecated in favor of updated version ([#74](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/74))

### Improvements

- Improved handling of loss of Solr data to reduce re-processing on recovery ([#101](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/101))
- Sea ice processing updates ([#99](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/99))
- Full logging overhaul for cleaner, more consistent output ([#58](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/58))
- Reduced redundant work in ATL daily and GRACE mascon harvesters
- Pinned versions for compute-related packages for reproducibility
- Applied `ruff` code formatting across the codebase ([#75](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/75))
- Tweaked default pipeline run order when not using the interactive menu
- Added `CITATION.cff` for academic citation support ([#76](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/76))

### Bug Fixes

- Fixed stale `grid_file_path` variable in `grids_to_solr` ([#102](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/102))
- Fixed incorrect date window logic ([#97](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/97))
- Fixed incorrect netCDF path being written to Solr aggregation docs
- Fixed incorrect start and end dates in dataset records
- Fixed ATL daily harvesting bug
- Fixed projection error in grid handling ([#73](https://github.com/ECCO-GROUP/ECCO-obs-pipeline/pull/73))
- Fixed missing endianness in binary output
- Fixed extraction of daily files from monthly granules
- Fixed hemispherical descendants handling
- Fixed units bug for GRACE datasets (incorrect conversion to cm)
- Fixed single-processor aggregation crash
- Fixed issue where a large number of log files would slow down git commands
- Added filter to skip `icdrft` files during harvesting

### Migration Notes

Upgrading from v1.0.0 requires a **Solr schema change**. The easiest path forward is:

- Wipe Solr
- Rerun pipeline - the pipeline will pick up the local files and repopulate Solr

---

## [v1.0.0] — 2024-03-26 — _Aurelia aurita_

First official release of the ECCO obs pipeline.

Named after the moon jellyfish (_Aurelia aurita_) — like the pipeline, it gracefully glides through the ocean.

### Features

- Framework for harvesting and transforming datasets used as ECCO model inputs
- Data sources: PO.DAAC, NSIDC, OSISAF, iFremer
- Output formats: binary and netCDF, daily and monthly average
- Solr database integration for maintaining dataset state between pipeline runs
- CLI with `--dataset`, `--step`, `--grids_to_use`, `--log_level`, and `--menu` flags

---

[Unreleased]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.5.0...HEAD
[v2.5.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.4.0...v2.5.0
[v2.4.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.3.0...v2.4.0
[v2.3.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.2.2...v2.3.0
[v2.2.2]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.2.1...v2.2.2
[v2.2.1]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.2.0...v2.2.1
[v2.2.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.1.1...v2.2.0
[v2.1.1]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.1.0...v2.1.1
[v2.1.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.0.0...v2.1.0
[v2.0.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v1.0.0...v2.0.0
[v1.0.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/releases/tag/v1.0.0
