# Changelog

All notable changes to ECCO-obs-pipeline are documented here.

Each major release is named after a marine animal, in the spirit of the ocean data this pipeline serves.
Version numbers follow [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`):

- **MAJOR** — breaking changes (incompatible config or schema changes)
- **MINOR** — new features, backwards-compatible
- **PATCH** — bug fixes and small improvements

---

## [Unreleased]

### Features

- **Per-grid dataset coverage**: a new `conf/grid_coverage.yaml` declares which datasets are
  transformed to which target grids, so a narrow grid can take a handful of datasets instead of
  all of them. Keyed by grid, because grids are the axis that changes: adding one is a single new
  block rather than an edit to every dataset config that should not receive it. `GRIDS` and
  `--grids_to_use` keep their meanings and compose with it, narrowing in that order; coverage can
  never widen the set past what they enabled. Invalid coverage aborts the run before any stage:
  an enabled grid with no block, a block naming a grid with no file in `grids/` or a dataset with
  no config in `conf/ds_configs/`, or an `exclude_ecco_variables` value no config uses. That
  dataset check is what keeps version bumps honest, since moving the old config to
  `deprecated/` dangles its coverage entry in the same commit that adds the replacement.
- **Grid registry**: `utils/pipeline_utils/grid_registry.py` now owns grid identity (name, path,
  type) and is the single place `grids/*.nc` is scanned. It rejects a grid file missing its `name`
  or `type` attribute, declaring an unrecognized `type`, or claiming a `name` another file already
  uses, instead of letting the pipeline proceed with the grid silently absent.
- The run summary records a `grid_coverage` map of which datasets each grid covered. The existing
  `grids` field is only the CLI filter, which no longer describes what a run did.
- **NASA_SSH_REF_ALONGTRACK_V11 inverse barometer from MERRA2** (`t_version` 3.0): `ssha` is now
  `ssha - dac + ib` with the IB computed from native-grid MERRA2 hourly SLP, not the producer's
  `inv_bar_cor`, which steps by 0.9 mm at the Jason-3/Sentinel-6a handover. A new `merra2` stage,
  run first by `--step all`, keeps a local SLP store current; granules past its coverage wait
  instead of failing (their older-version outputs are deleted), and reissued MERRA2 days
  re-transform the granules that read them. Outputs record the MERRA2 days and checksums used
  ([ADR 0003](docs/adr/0003-merra2-inverse-barometer.md), [ADR 0004](docs/adr/0004-merra2-native-store.md)).
  **Set `MERRA2_DIR` in `global_settings.py`, authorize GES DISC for the Earthdata login, run
  `python -m merra2 sync` and `python -m merra2 build-climatology`, then reprocess
  NASA_SSH_REF_ALONGTRACK_V11 on all grids.**

### Bug Fixes

- **Transformation could not load a grid whose `name` differed from its filename**: both
  `grid_transformation.load_grid` and `TxJobFactory.pregenerate_factors` rebuilt the path as
  `grids/{grid_name}.nc`, raising `FileNotFoundError` inside a worker for any such grid, while the
  aggregation path resolved it correctly from Solr's `grid_path_s`. `grids/polar_stereo_n_25km.nc`
  is named `polar_stereo_n_25km_demo` and already hit this. Both now resolve through the registry.
- **A moved grid file left Solr pointing at a path that no longer existed**: `update_solr_grid`
  returned early whenever the checksum matched, so `grid_path_s` was never refreshed for a
  content-identical rename or move, and aggregation opens the grid through that field. It now
  updates the stored path and type without deleting the grid's transformations and aggregations,
  which only a genuine content change warrants.
- **Duplicate grid names went undetected**: Solr grid docs are keyed by `name` and a checksum
  change deletes all of that grid's transformations and aggregations, so two files claiming one
  name would have made alternating runs wipe each other's work.
- **A newly enabled grid was transformed but never aggregated**: Startup now registers any enabled 
  grid Solr lacks, so enabling a grid takes only a `GRIDS` edit in `global_settings`.
- **TELLUS GRACE-FO reported every month as harvested on every run**: with its multi-year file
  unchanged, `fetch_tellus_grac_grfo` still rewrote all ~250 monthly granule docs, so the run
  digest counted them as this run's activity. It now writes only slices missing or failed in Solr.

### Behavior Changes

- **RDEFT4 is no longer transformed to TPOSE.** The sea ice / TPOSE exclusion was a hardcoded
  `if "hemi_pattern" in config` check duplicated in the transformation and aggregation factories.
  It now lives in `grid_coverage.yaml` as `exclude_ecco_variables: [sea_ice]`, which keys off
  `ecco_variable` rather than using `hemi_pattern` as a proxy. RDEFT4 is sea ice but has no
  hemispheric split, so the old check let it through to a tropical Pacific grid. Existing
  RDEFT4/TPOSE output and Solr documents are left in place, not deleted; remove them manually if
  wanted.
- A bare `--grids_to_use` with no names now falls back to `GRIDS` rather than meaning "every grid
  in Solr", so it cannot fan a narrow grid across every dataset.

## [v2.4.0] — 2026-11-03

### Bug Fixes

- **A crashed transformation run redid all its work**: `prepopulate_jobs` writes a
  `success_b=false` doc for every dispatched (grid, field) with `commitWithin`, so a late
  crash left committed docs behind. The next run found them, routed to `need_to_update`,
  and re-transformed everything — the filesystem fallback in `need_to_transform` is only
  reachable when *no* doc exists, so it never fired. A 25k-job run dying at the end redid
  all 25k despite every output netCDF being valid on disk. Unsuccessful docs whose output
  is trustworthy are now adopted via one bulk atomic update (`recoverable_from_disk` /
  `record_recovered`), guarded on `origin_checksum_s` so a re-harvested granule still
  rebuilds. ADR 0001, which claimed this case was already handled, is amended.
- **Failed transformations could be laundered into permanent successes**: a failed
  mapping still writes an output netCDF — an all-fill-value `make_empty_record` — stamped
  with the current `transformation_version` and a fresh mtime, so "exists + newer than
  source + current version" passes for a file representing a genuine failure. Any
  filesystem-trust path would have recorded `success_b=true` for it. `usable_output_exists`
  now rejects outputs carrying a failure `empty_record_note`, while still accepting the
  deliberate *field missing from source data* empty record. Placeholders written for a failed
  pre-transformation (such as a missing MERRA2 day) are rejected the same way.
- **Transformation status was all-or-nothing**: `execute_jobs` used `pool.starmap`, which
  returns only once every job has finished, so nothing was written to Solr until the end
  and a late crash discarded the status of all completed work. It now consumes
  `imap_unordered` through `drain_results`, flushing every `SOLR_FLUSH_INTERVAL` results.
  The `--multiprocesses 1` path goes through the same drain. The parent remains the sole
  Solr writer and flush cadence is keyed to result count, not worker count, so Solr load
  stays decoupled from `--multiprocesses` (ADR 0001).
- **Every pipeline run exited 0**: `run_pipeline.py` caught each per-dataset exception and
  only logged it, so cron saw success even when every dataset failed. `init_pipeline`'s
  bare `exit()` calls (Solr down, missing `.netrc`, missing `OUTPUT_DIR`, grids absent from
  Solr) were also exit code 0 and left no trace anywhere. Those now raise
  `PipelinePreconditionError` and the process exits with a meaningful code: `0` clean,
  `1` dataset/stage failures, `2` precondition abort, `3` unexpected fatal error.
- **A bad `--dataset` reported the previous run as successful**: `create_parser()` ran
  outside `main()`'s try block, so a misspelled dataset escaped as an uncaught
  `ValueError` and the run wrote no summary at all. `notify.py --run-id latest` then
  resolved to the *previous* run and mailed a digest reporting its success, so a typo in
  a cron entry was indistinguishable from a clean run. Argument parsing is now inside the
  try and records a precondition abort (exit `2`); `--help` still exits `0` without
  manufacturing a run.
- **Aggregation worker failures were discarded**: `execute_jobs` called
  `pool.starmap_async` without ever retrieving the result, so a failing job's return value
  and any escaped exception were thrown away — leaving only a `JOB FAILED` log line, with
  nothing in Solr when the worker died before its write. `multiprocess_aggregate` now
  returns a status marker and the pool uses synchronous `starmap`, matching the pattern
  the transformation factory already uses.
- **`run_pipeline` could not be imported**: its `logger` was assigned inside the
  `__main__` block, so `run_harvester`/`run_transformation`/`run_aggregation` referenced an
  undefined global outside script execution. Now a module-level logger, as elsewhere.

### Removed

- **`solr_utils.clean_solr`**, and its call from `Harvester.__init__`. It deleted every
  granule, transformation and aggregation doc for a dataset outside its config date range —
  a destructive blast radius for something that ran unconditionally on every harvest, with
  no `type_s` filter and no confirmation.

  It had also never actually worked. It converted config dates with
  `f"{s[:4]}-{s[4:6]}-{s[6:]}"`, which assumes a bare `yyyymmdd`, but every config carries
  `yyyymmddThh:mm:ssZ` (and `end: "NOW"` is stamped the same way). That produced
  `2026-09-01T00:00:00ZT00:00:00Z`, Solr rejected it with a 400, and the unchecked
  `requests.post` swallowed the error — so both delete-by-query calls were silent no-ops
  for all 26 datasets. Removal is therefore behaviour-preserving, and it retires a landmine
  that would have started deleting for real the moment someone fixed the date handling.

  Nothing replaces it. If pruning out-of-range state is ever wanted, it should be an opt-in
  flag alongside `--wipe_transformations`, not an unconditional side effect of harvesting.

### Improvements

- **Run records**: every run writes `logs/<run_id>/run_summary.json` — per-dataset,
  per-stage counts, durations, captured tracebacks, error samples, and log ERROR counts —
  mirrored to a new `type_s:pipeline_run` Solr doc. Written even when a run aborts, so
  "Solr was unreachable" leaves evidence instead of silence. See
  `ecco_pipeline/monitoring/README.md`.
- **Per-run counts instead of cumulative ones**: the existing stage status strings count
  every doc ever written for a dataset (`get_agg_status` says so in its docstring), so one
  historical failure makes them read "N failed" forever. The summary counts only what the
  run itself touched, bounding Solr queries on each stage's existing activity timestamp.
  The cumulative string is retained as `status_text`, labelled as such.
- **`run_id_s` on Solr docs**: granule, transformation and aggregation docs are stamped
  with the run that wrote them, and dataset docs carry `last_run_id_s`. Purely additive —
  pre-existing docs simply lack it. Counted alongside the timestamp window as a
  cross-check, since a missed stamp site would under-report failures while an overlapping
  run over-reports; mismatches are surfaced in `totals.count_divergence`.
- **Consecutive-failure tracking**: the summary carries `consecutive_failures` and
  `first_failed_run_id` per (dataset, stage), so a one-off flake reads differently from
  four weeks of breakage. Streaks for datasets a partial run didn't touch are carried
  forward rather than reset.
- **Email digest**: `ecco_pipeline/monitoring/notify.py` renders and sends a run digest
  (`--dry-run` to preview), configured via new optional `SMTP_*` / `NOTIFY_*` settings in
  `global_settings.py`. Invoked by the new `scripts/run_pipeline_cron.sh` after the
  pipeline so the run's exit code survives, and so a hung relay can't affect a run.
- **Dashboard**: the sidebar shows the last recorded run's outcome and start time, and
  warns when no run has been recorded for over 10 days.

---

## [v2.3.0] — 2026-09-24

### Bug Fixes

- **Empty along-track granules crashed the transformation**: along-track `time` is a per-sample coordinate, so a zero-length granule gave a size-0 array and `ds["time"].values.ravel()[0]` raised `IndexError`. The `time` / `Time` lookups are now size-guarded and fall back to the granule's nominal date.

### Improvements

- **Tests**: added coverage for along-track binning, the factors cache bypass, the NASA-SSH QC masking and DAC/IBC pre-transformations, and zero-length granules.
- **Dataset schema**: `ds_schema.json` moved to draft-07, added `source_type`, `lat_var`, `lon_var`, `allow_nearest_neighbor`, and `mapping_operation` as optional properties, and made `data_res` conditionally required — it only builds the grid path's synthetic source grid, which `along_track` doesn't use.
- **Docs**: documented the two `source_type` paths in `transformations/README.md`, plus a new `utils/processing_utils/README.md` for the pre/post-transformation registries.
- **Harvest throughput**: download workers now reuse a per-thread keep-alive session (skipping the per-file TCP/TLS + Earthdata Login redirect overhead), download concurrency is configurable via `HARVEST_MAX_WORKERS` (default 8), and `md5()` reads in larger chunks. A test collection went from ~70 to ~660 granules/min.
- **Durable harvest Solr writes**: granule docs are now flushed to Solr in batches during the harvest (with a single hard commit at the run boundary) instead of one write after the whole collection finishes, so large harvests are visible mid-run and survive an interruption. The shared drain loop lives in `Harvester.drain_futures`.

### New Features

- **Along-track `source_type`**: the transformation stage now handles 1-D along-track (satellite ground track) sources alongside gridded ones. Setting `source_type: along_track` with `lat_var` / `lon_var` routes to `along_track_factors`, which bins each valid observation into its nearest target cell via a spherical (ECEF) kd-tree, drops observations beyond that cell's own radius, and averages the rest. It returns the grid path's factor shape, so downstream averaging is reused and the grid path is unchanged. Track geometry differs per granule, so these factors are not cacheable — `make_factors` bypasses the in-memory and on-disk caches for `along_track` and `pregenerate_factors` is a no-op. See `docs/adr/0002-alongtrack-nearest-cell-binning.md`. Adds `scipy`.
- **NASA_SSH_REF_ALONGTRACK_V11**: added processing support with a quicklook validation notebook, plus two pre-transformation functions: `NASA_SSH_mask_nasa_flag` applies the source `nasa_flag` mask to `ssha` only (`ssha_smoothed` already ships masked), and `NASA_SSH_apply_dac_ibc` subtracts the dynamic atmospheric correction and adds the inverse barometric correction, guarded by a dataset attribute so the non-idempotent correction runs exactly once per dataset object. `skipna_in_mean` is `True` — coverage is sparse enough that a non-skipping mean yields all-NaN monthly aggregates.

---

## [v2.2.2] — 2026-07-08

### Bug Fixes

- **Solr resilience under reprocessing**: the transformation stage no longer forces a hard commit (`?commit=true`) on every write. The per-field transformation-status update now uses `commitWithin`, so Solr batches commits instead of opening a new searcher per write. During a full-archive reprocess (as the v2.2.0 `t_version` bumps trigger) the per-write commits saturated Solr's request-thread pool and left it unresponsive. Writes that are read back within the same run (e.g. `prepopulate_solr` → `solr_query`) still commit immediately, so state tracking is unchanged. To avoid a race where the end-of-run status count reads deferred writes before they commit (and reports just-completed granules as failed), `execute_jobs` issues a single hard commit (`commit_solr`) after the batch and before `pipeline_cleanup`. Also hardened the Solr client with exponential-backoff retries (was a single retry) and per-process keep-alive connection reuse.
- **Solr query truncation**: `solr_query` previously fetched a fixed `rows=300000` in one request with no check against `numFound`, so any result set larger than that was silently truncated — causing incorrect job decisions on very large datasets. It now uses `cursorMark` deep paging to return the complete result set in bounded batches, and raises a clear error on a non-OK Solr response instead of an opaque `JSONDecodeError`.
- **Swallowed transformation worker failures**: the transformation `Pool` called `starmap_async` but never retrieved the result, so an unhandled exception in a worker (e.g. `load_file` or factor-load failing outside `transform`'s per-grid try/except) was captured and silently dropped — a granule that hard-crashed a worker left no trace. The worker entrypoint (`multiprocess_transformation`) is now exception-safe and returns a per-granule status marker, and `execute_jobs` uses synchronous `starmap`, collects the markers, and logs an `N of M granules failed` summary. One bad granule no longer aborts the rest of the batch, and the single-CPU path is hardened for free.
- **Job generation hung silently on existing outputs**: when transformed outputs already exist but their Solr docs are missing (e.g. after a Solr wipe), `get_tx_jobs` rebuilds each doc via `reconstruct_tx_solr_doc`. Each rebuild did a per-doc hard commit, so a backlog of thousands turned "Generating jobs..." into a multi-minute silent hang (a commit/searcher-warming storm), and `start_factory` then early-returned before `pipeline_cleanup` — reporting `0 harvested granules with remaining transformations` / `No transformations performed` despite having reconstructed ~1000 docs. Reconstruction now writes with `commitWithin` + a single flush, logs progress and a final count, and a reconstruction-only run runs `pipeline_cleanup` so the reported status and dashboard reflect the actual state.
- **`--multiprocesses` ignored above a quarter of the cores**: transformation clamped the process count to `int(cpu_count() / 4)`, silently overriding the user's `--multiprocesses` value and contradicting the flag's own help text (which advertises a system max of `cpu_count()`). On a 64-core machine, `--multiprocesses 32` used only 16. The transformation cap is now just the number of jobs available; the requested value is honored (already bounded to `[1, cpu_count()]` by the argparse `choices`). Aggregation's separate, intentionally stricter I/O cap is unchanged.

### Improvements

- **Transformation Solr I/O moved to the parent (workers are pure compute)**: the transformation stage previously made each worker process its own Solr client — pre-populating status (write + hard commit), reading the doc back for its id, and writing per-field status/failure — so Solr write and commit load scaled with `--multiprocesses` and could not be batched (this is what took Solr down during a full-archive reprocess). Workers are now pure compute: a worker regrids a granule, writes the output netCDF, computes its checksum, and returns `TxResult` records — it makes **zero** Solr calls. The parent (`TxJobFactory`) owns all Solr I/O and does it batched: one bulk pre-populate write assigning every doc a client-generated `uuid` up front (removing the per-field read-back), one bulk write recording results, and a single hard commit. The harvest-quality (unprocessable-granule) check also moved to the parent's job planning, so workers only ever receive processable granules. Solr now sees exactly one writer regardless of worker count, making the commit/searcher-warming storm impossible by construction rather than merely tuned down — this supersedes the per-write `commitWithin` change above as the primary mechanism for the transform path (that change remains as defense-in-depth). Recorded in `docs/adr/0001-transformation-parent-owns-solr-io.md`; recovery is unchanged (the existing filesystem fallback in `need_to_transform` reconciles any batch left uncommitted by a hard kill).
- **Solr query efficiency**: reduced memory/heap pressure from large queries — status checks that only need a count now use `solr_count` instead of fetching every doc (`pipeline_cleanup`, aggregation status, `check_grids`), single-doc lookups fetch `rows=1`, and the two largest queries (harvested granules, transformation docs) request only the fields they consume via `fl`.
- **Transformation I/O caching**: added per-worker (per-process) caches for opened grid datasets and unpickled mapping factors. Previously every granule re-opened `grids/{grid}.nc` and re-unpickled the precomputed factors file, repeating the same disk reads and unpickling thousands of times per worker. Each worker now loads a given grid and factors set once and reuses them; the factors cache is keyed by the factors filename (which encodes grid + hemisphere + `t_version`), so a version bump still forces a fresh load.

---

## [v2.2.1] — 2026-07-06

### Bug Fixes

- **Dependencies**: pinned `netcdf4>=1.6.4` (was `>=1.6`), which the lock had resolved to 1.6.3. That wheel bundles libnetcdf 4.9.0, which noisily probes every variable for quantization attributes and makes HDF5 dump `can't locate attribute: '_Quantize…'` diagnostics on files not written with quantization. netcdf4 ≥ 1.6.4 ships libnetcdf ≥ 4.9.2 (and HDF5 1.14), silencing the diagnostics. The messages were harmless stderr noise — no output was affected — but cluttered pipeline logs.

---

## [v2.2.0] — 2026-07-06

### Bug Fixes

- **Transformation (radius bin averaging)**: fixed a bug in `find_mappings_from_source_to_target` where the within-radius mask was compared with `is True` against a NumPy array, which always evaluated `False`. As a result no source points were ever recorded as falling within a target cell's radius, and every transformation silently fell back to single nearest-neighbor resampling instead of averaging all source points within the cell radius. Regridded outputs will now differ (true radius bin averaging), so all non-deprecated dataset `t_version`s were bumped to force re-transformation (see Dataset Updates).

### Improvements

- **Tests**: added a golden-output characterization test for the transformation step (`test_golden_transformation.py`) that runs the real (un-mocked) NASA-SSH → ECCO_llc90 regrid and compares against a committed baseline. Guards against numerical drift when bumping numpy/xarray/pyresample/pyproj/netcdf4.
- **Tests**: regenerated the `golden_transformation` fixtures (both the input granule and the golden baseline) from the same post-fix pipeline run so they reflect the corrected radius bin-averaging output (see Bug Fixes). The input and golden must come from the same run to stay consistent.
- **Dependency management**: migrated from Conda (`environment.yml`) to `uv` + `pyproject.toml`. Runtime dependency pins are unchanged; `pytest` and `jupyter` moved to a `dev` dependency group. Install with `uv sync`; run with `uv run ...`.
- **Dependencies (Stage A)**: modernized the core scientific pins to their latest within the numpy 1.x era — `numpy` `>=1.26,<2`, `xarray` `>=2024.6`, `pyresample` `>=1.28,<2`, `pyproj` `>=3.6,<4`, `netcdf4` `>=1.6,<2`. Hard `==` pins are now abstract ranges in `pyproject.toml`, with exact versions recorded in `uv.lock`. Python stays 3.10; the numpy 2.x / Python 3.12 jump is deferred to Stage B.
- **CI**: added a `Tests` GitHub Actions workflow that runs `ruff` and `pytest` on pull requests to `main` (Python 3.10, via `uv`). Added `ruff` and `pre-commit` to the `dev` group and scoped `ruff` to Python sources (notebooks excluded, matching the pre-commit hook). The test suite now bootstraps a `conf/global_settings.py` from the committed template when absent, so tests run on a fresh checkout without manual setup.

### Dataset Updates

- **All non-deprecated datasets**: bumped `t_version` (one step per config) to force re-transformation following the radius bin-averaging bug fix (see Bug Fixes). This also invalidates the versioned factors cache so mappings are regenerated rather than reloaded from stale pickles.
- **AMSR-2_OSI-408**: Removed the `confidence_level` field, which is no longer included in the product.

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

Upgrading from v1.0.0 requires a **Solr schema change**. The easiest path forwrad is:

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

[Unreleased]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.4.0...HEAD
[v2.4.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.3.0...v2.4.0
[v2.3.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.2.2...v2.3.0
[v2.2.2]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.2.1...v2.2.2
[v2.2.1]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.2.0...v2.2.1
[v2.2.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.1.1...v2.2.0
[v2.1.1]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.1.0...v2.1.1
[v2.1.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v2.0.0...v2.1.0
[v2.0.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/compare/v1.0.0...v2.0.0
[v1.0.0]: https://github.com/ECCO-GROUP/ECCO-obs-pipeline/releases/tag/v1.0.0
