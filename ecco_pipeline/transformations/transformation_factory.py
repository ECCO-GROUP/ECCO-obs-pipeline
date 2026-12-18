import logging
import os
import uuid
from collections import defaultdict
from datetime import datetime
from multiprocessing import Pool, current_process
from typing import Iterable

import xarray as xr
import baseclasses
from conf.global_settings import OUTPUT_DIR
from transformations.grid_transformation import Transformation, TxResult, transform
from transformations import dependencies
from utils.pipeline_utils import file_utils, grid_registry, log_config, solr_utils

logger = logging.getLogger("pipeline")

# Worker results are flushed to Solr every SOLR_FLUSH_INTERVAL results rather than
# once at the end, so a run that dies late keeps the status it already earned.
SOLR_FLUSH_INTERVAL = 500

# Values of the ``empty_record_note`` variable attribute that mark a (grid, field)
# whose output netCDF is an all-fill-value placeholder written by a *failed*
# transformation (grid_transformation.Transformation.transform).
#
# "<field> missing from source data" is deliberately absent: that path sets
# mapping_success=True on purpose, because an empty record is the accepted output for
# a field the source simply does not carry. Only genuine failures belong here — a
# file carrying one of these must never be accepted as a recovered transformation,
# or a real failure would be laundered into a permanent success.
FAILURE_RECORD_NOTES = frozenset(
    {"Transformation failed", "Post transformation(s) failed"}
)

# Failure notes that carry a variable reason after a fixed prefix, matched by prefix.
# grid_transformation writes "Pre-transformation failed: <reason>" when a
# pre-transformation raises PretransformationError (e.g. MERRA2 does not yet reach the
# granule).
FAILURE_RECORD_NOTE_PREFIXES = ("Pre-transformation failed:",)


def is_failure_note(note) -> bool:
    """True if an ``empty_record_note`` marks a placeholder from a failed transformation."""
    if not isinstance(note, str):
        return False
    return note in FAILURE_RECORD_NOTES or note.startswith(FAILURE_RECORD_NOTE_PREFIXES)


def _star_transformation(job_param: tuple) -> tuple:
    """
    Single-argument adapter so job params can go through Pool.imap_unordered, which
    (unlike starmap) does not unpack tuples. Module-level so it stays picklable.
    """
    return multiprocess_transformation(*job_param)


def multiprocess_transformation(
    config: dict,
    granule: dict,
    tx_jobs: dict,
    doc_id_map: dict,
    log_level: str,
    log_dir: str,
) -> tuple:
    """
    Callable function that performs the actual transformation on a granule.

    Pure-compute wrapper (ADR 0001): makes no Solr calls. It runs ``transform`` and
    returns ``(granule_name, status, detail, results)`` where ``results`` is the list
    of ``TxResult`` records the parent records in batch. ``status`` is one of:
      - "ok":    transformation ran (per-field success is carried on each TxResult).
      - "error": an unhandled exception escaped the transform path.

    Harvest-quality (unprocessable) granules are filtered out by the parent before
    dispatch, so this only ever receives processable granules.

    The body is exception-safe: a granule that hard-crashes returns an "error" marker
    with a failure ``TxResult`` per (grid, field) rather than propagating, so one bad
    granule cannot abort the rest of the batch (and the single-CPU loop stays robust
    for free).
    """
    try:
        logger = log_config.mp_logging(str(current_process().pid), log_level, log_dir)
    except Exception as e:
        print(e)

    granule_filepath = granule.get("pre_transformation_file_path_s")
    granule_name = granule.get("filename_s") or granule_filepath or "<unknown granule>"
    granule_date = granule.get("date_dt")

    try:
        # Perform remaining transformations
        logger.info(
            f"{sum([len(v) for v in tx_jobs.values()])} remaining transformations for {granule_filepath.split('/')[-1]}"
        )
        results = transform(granule_filepath, tx_jobs, config, granule_date, doc_id_map)
        return (granule_name, "ok", "", results)
    except Exception as e:
        # Outer safety net: catches cases transform() does not already handle per-grid
        # (Transformation construction, load_file, unexpected errors). Emit a failure
        # result for every (grid, field) so the parent marks them failed instead of
        # leaving them stuck in-progress.
        logger.exception(f"Error transforming {granule_name}: {e}")
        error_str = str(e) or repr(e)
        results = [
            TxResult(
                doc_id=doc_id_map.get((grid_name, field.name)),
                grid=grid_name,
                field=field.name,
                success=False,
                error_message=error_str,
            )
            for grid_name, fields in tx_jobs.items()
            for field in fields
        ]
        return (granule_name, "error", error_str, results)


def stamp_run_id(docs: Iterable[dict], run_id: str) -> list:
    """
    Add run_id_s to each transformation doc on its way to Solr.

    Applied at the four write boundaries rather than at each doc-construction site, so
    a write path added later is stamped automatically. That matters because a missed
    stamp site would silently under-count the run's activity.

    A doc carrying "type_s" is a complete new doc and takes a plain value; one without
    it is an atomic update keyed by id and needs the {"set": ...} form.
    """
    for doc in docs:
        doc["run_id_s"] = run_id if "type_s" in doc else {"set": run_id}
    return list(docs)


class TxJobFactory(baseclasses.Dataset):
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.config = config
        self.user_cpus = baseclasses.Config.user_cpus
        self.run_id = log_config.run_id()
        # Count of transformation docs rebuilt from existing outputs during job
        # generation (get_tx_jobs); surfaced so a reconstruction-only run reports
        # its status instead of "No transformations performed".
        self.reconstructed_count = 0
        # Count of transformation docs left unsuccessful by an interrupted run that were
        # adopted from outputs already on disk (record_recovered). Surfaced for the same
        # reason as reconstructed_count: a recovery-only run still needs cleanup to run,
        # otherwise it reports "No transformations performed" and leaves the dataset
        # status stale.
        self.recovered_count = 0
        # Count of harvest-quality failures recorded by the parent during job
        # generation (granules with no source path or a too-small file). Surfaced
        # for the same reason as reconstructed_count: a run that only recorded
        # unprocessable granules still needs cleanup to run.
        self.unprocessable_count = 0
        # {(granule_filename, grid_name, field_name): doc_id} for transformation docs
        # that already exist in Solr, built in get_tx_jobs. Lets prepopulate_jobs and
        # record_unprocessable reuse an existing doc's id (atomic update) instead of
        # reading it back, and mint a uuid only for genuinely new docs.
        self.existing_tx_ids: dict = {}
        # fl scoped to the granule fields consumed downstream (get_tx_jobs,
        # need_to_update/need_to_transform, find_data_for_factors,
        # reconstruct_tx_solr_doc, and the file_size_l harvest-quality check in
        # multiprocess_transformation). Keep in sync if new granule fields are read.
        self.harvested_granules = solr_utils.solr_query(
            [f"dataset_s:{self.ds_name}", "type_s:granule", "harvest_success_b:true"],
            fl="filename_s,date_dt,pre_transformation_file_path_s,checksum_s,file_size_l",
        )

        # Which grids this dataset goes to: the run's enabled grids intersected with
        # the dataset's coverage in conf/grid_coverage.yaml. That file also carries the
        # sea-ice/TPOSE rule that used to be hardcoded here and in AgJobFactory.
        self.grids = baseclasses.Config.grids_for(self.config)
        logger.debug(f"{self.ds_name} grids: {', '.join(self.grids) or 'none'}")

        # Granules held back because an upstream input (MERRA2) does not reach them yet.
        # Not failures: no doc and no placeholder is written, and they are picked up by the
        # first run after the input extends.
        self.waiting_count = 0
        self.dependency = dependencies.for_config(self.config)

    def start_factory(self) -> str:
        if not self.harvested_granules:
            logger.info(f"No harvested granules found in solr for {self.ds_name}")
            return "No transformations performed"
        status = self._run()
        if self.waiting_count:
            status += (
                f"; {self.waiting_count} granule(s) waiting on {self.dependency.name} "
                f"(reaches {self.dependency.coverage_end})"
            )
        if self.dependency is not None:
            # Written at zero too, or the dashboard keeps showing a backlog that has cleared.
            self._record_waiting()
        return status

    def _record_waiting(self) -> None:
        dataset_docs = solr_utils.solr_query(
            [f"dataset_s:{self.ds_name}", "type_s:dataset"], rows=1
        )
        if not dataset_docs:
            return
        solr_utils.solr_update(
            [
                {
                    "id": dataset_docs[0]["id"],
                    "waiting_on_s": {"set": self.dependency.name},
                    "waiting_granules_i": {"set": self.waiting_count},
                    "dependency_coverage_end_dt": {"set": self.dependency.coverage_end},
                }
            ],
            commit=False,
        )

    def _run(self) -> str:
        self.initialize_jobs()
        if self.job_params:
            self.execute_jobs()
        elif (
            not self.reconstructed_count
            and not self.unprocessable_count
            and not self.recovered_count
        ):
            # No new transformations, nothing reconstructed or recovered, and no
            # harvest-quality failures — genuinely nothing changed, so skip the
            # cleanup queries.
            return "No transformations performed"
        else:
            # Nothing was dispatched, but job generation reconstructed/recovered docs
            # and/or recorded harvest-quality failures with commitWithin. Flush them so
            # the cleanup counts below see committed state (execute_jobs would otherwise
            # have owned this commit).
            solr_utils.commit_solr()

        # Either new transformations ran, docs were reconstructed or recovered, or
        # unprocessable granules were recorded during job generation; run cleanup so the
        # dataset status and counts reflect the actual Solr state (and refresh the dashboard).
        pipeline_status = self.pipeline_cleanup()
        return pipeline_status

    def initialize_jobs(self):
        self.pregenerate_factors()
        self.job_params = self.generate_jobs()
        logger.info(
            f"{len(self.job_params)} harvested granules with remaining transformations."
        )

    def execute_jobs(self):
        if not self.job_params:
            return

        if self.user_cpus == 1:
            logger.info("Not using multiprocessing to do transformation")
            # A generator, not a list: it keeps the single-CPU path lazy so it flows
            # through the same incremental-flush drain as the pooled path. Building a
            # list here would restore all-or-nothing behavior for --multiprocesses 1.
            result_iter = (
                multiprocess_transformation(*job_param) for job_param in self.job_params
            )
            results = self.drain_results(result_iter)
        else:
            # Honor the user's requested process count (already bounded to
            # [1, cpu_count()] by the --multiprocesses argparse choices), capped
            # only by the number of jobs actually available to run.
            user_cpus = min(self.user_cpus, len(self.job_params))
            logger.info(
                f"Using {user_cpus} CPUs to do {len(self.job_params)} multiprocess transformation jobs"
            )

            # imap_unordered rather than starmap: starmap only returns once every job
            # has finished, so there is nothing to flush incrementally and a run that
            # dies late loses the status of all its completed work. Results are
            # consumed as they complete instead.
            #
            # multiprocess_transformation is exception-safe and returns a marker rather
            # than propagating, so one bad granule does not abort the remaining jobs.
            with Pool(processes=user_cpus) as pool:
                results = self.drain_results(
                    pool.imap_unordered(_star_transformation, self.job_params)
                )

        self.summarize_results(results)

        # prepopulate_jobs and the batched record_results writes use commitWithin, so
        # the in-progress/success updates may not be committed yet. Flush them before
        # pipeline_cleanup counts success_b:false, otherwise just-finished
        # transformations transiently read as failed.
        solr_utils.commit_solr()

    def drain_results(self, result_iter: Iterable[tuple]) -> list:
        """
        Consume worker results as they complete, recording them to Solr every
        SOLR_FLUSH_INTERVAL TxResults instead of once at the end. Returns the full list
        of per-granule status markers for summarize_results.

        Workers still make no Solr calls (ADR 0001) — the parent remains the sole
        writer, so Solr load stays decoupled from worker count. The flush cadence is
        keyed to result count, not worker count, which is what preserves that property:
        this is N batched writes, not one write per worker.

        Why incremental: a late crash in a 25k-job run previously discarded the status
        of every completed job, because nothing was written until every job had
        finished. Flushing as we go bounds that loss to the current partial batch.
        """
        results = []
        pending = []
        total = len(self.job_params)
        for result in result_iter:
            results.append(result)
            if result and result[3]:
                pending.extend(result[3])
            if len(results) % SOLR_FLUSH_INTERVAL == 0:
                logger.info(
                    f"{self.ds_name}: processed {len(results)}/{total} granules"
                )
            if len(pending) >= SOLR_FLUSH_INTERVAL:
                self.record_results(pending)
                pending = []

        if pending:
            self.record_results(pending)
        return results

    def summarize_results(self, results: Iterable[tuple]):
        """
        Log a summary of the per-granule status markers returned by
        multiprocess_transformation so worker-level failures are visible.
        """
        results = [r for r in results if r]
        total = len(results)
        errors = [r for r in results if r[1] == "error"]

        if errors:
            logger.error(
                f"{len(errors)} of {total} granules failed with an unhandled worker error:"
            )
            for granule_name, _, detail, _ in errors:
                logger.error(f"  {granule_name}: {detail}")
        logger.info(
            f"Transformation batch complete: {total - len(errors)} of "
            f"{total} granules processed without a worker-level error."
        )

    def pipeline_cleanup(self) -> str:
        # Query Solr for dataset metadata
        fq = [f"dataset_s:{self.ds_name}", "type_s:dataset"]
        dataset_metadata = solr_utils.solr_query(fq, rows=1)[0]

        # Only counts are used below, so count instead of fetching every doc.
        fq = [f"dataset_s:{self.ds_name}", "type_s:transformation", "success_b:true"]
        successful_count = solr_utils.solr_count(fq)

        fq = [f"dataset_s:{self.ds_name}", "type_s:transformation", "success_b:false"]
        failed_count = solr_utils.solr_count(fq)

        transformation_status = "All transformations successful"

        if not successful_count and not failed_count:
            transformation_status = "No transformations performed"
        elif not successful_count:
            transformation_status = "No successful transformations"
        elif failed_count:
            transformation_status = f"{failed_count} transformations failed"

        # Update Solr dataset entry status to transformed
        update_body = [
            {
                "id": dataset_metadata["id"],
                "transformation_status_s": {"set": transformation_status},
                "last_transformation_dt": {
                    "set": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
                },
                "last_run_id_s": {"set": self.run_id},
            }
        ]

        r = solr_utils.solr_update(update_body, r=True)

        if r.status_code == 200:
            logger.debug(
                f"Successfully updated Solr with transformation information for {self.ds_name}"
            )
        else:
            logger.exception(
                f"Failed to update Solr with transformation information for {self.ds_name}"
            )

        return transformation_status

    def pregenerate_factors(self):
        """
        Generates mapping factors for all grids used for the given transformation version. Loads them into
        Factors object which is used to reduce I/O.
        """
        # Along-track factors are per-granule (source coords differ every granule) and
        # not cacheable, so there is nothing to warm — and make_factors now requires the
        # granule ds, which this warm-up path does not load. Skip it entirely (ADR 0002).
        if self.config.get("source_type", "grid") == "along_track":
            return
        for grid in self.grids:
            for granule in self.find_data_for_factors():
                # Path from the registry, not f"grids/{grid}.nc": a grid's name is its
                # ``name`` global attribute and may differ from its filename.
                grid_ds = xr.open_dataset(grid_registry.grid_path(grid))
                T = Transformation(
                    self.config, granule["pre_transformation_file_path_s"], "1972-01-01"
                )
                T.make_factors(grid_ds)

    def find_data_for_factors(self) -> Iterable[dict]:
        """
        Returns Solr granule entry (two in the case of hemispherical data) to be used
        to generate factors
        """
        data_for_factors = []
        nh_added = False
        sh_added = False
        hemi_pattern = self.config.get("hemi_pattern", "")
        # Find appropriate granule(s) to use for factor calculation
        for granule in self.harvested_granules:
            file_path = granule.get("pre_transformation_file_path_s")
            if file_path and hemi_pattern:
                # Get one of each
                if self.hemi_pattern["north"] in file_path and not nh_added:
                    data_for_factors.append(granule)
                    nh_added = True
                elif self.hemi_pattern["south"] in file_path and not sh_added:
                    data_for_factors.append(granule)
                    sh_added = True
                if nh_added and sh_added:
                    return data_for_factors
            elif file_path:
                data_for_factors.append(granule)
                return data_for_factors
        raise RuntimeError(
            "Unable to find sufficient data in order to pregenerate mapping factors."
        )

    def generate_jobs(self):
        logger.info("Generating jobs...")
        log_level = logging.getLevelName(logging.getLogger("pipeline").level)
        log_dir = os.path.dirname(
            logging.getLogger("pipeline").handlers[0].baseFilename
        )
        log_dir = os.path.join(log_dir[log_dir.find("logs/") :], f"tx_{self.ds_name}")

        all_jobs = self.get_tx_jobs()

        # Split off harvest-quality failures (no source path or a too-small file)
        # before dispatch so workers only ever receive processable granules
        # (ADR 0001 / Decision 1). The parent records these failures itself.
        processable = []
        unprocessable = []
        for granule, grid_fields in all_jobs:
            file_size = granule.get("file_size_l") or 0
            if not granule.get("pre_transformation_file_path_s") or file_size < 100:
                unprocessable.append((granule, grid_fields))
            else:
                processable.append((granule, grid_fields))

        self.record_unprocessable(unprocessable)

        # Pre-populate an in-progress transformation doc for every (grid, field) we
        # are about to dispatch, assigning each a doc id up front so workers never
        # read Solr back. Returns {granule_filename: {(grid, field_name): doc_id}}.
        doc_id_maps = self.prepopulate_jobs(processable)

        new_jobs = []
        for granule, grid_fields in processable:
            doc_id_map = doc_id_maps[granule["filename_s"]]
            job_params = (
                self.config,
                granule,
                grid_fields,
                doc_id_map,
                log_level,
                log_dir,
            )
            new_jobs.append(job_params)
        return new_jobs

    def prepopulate_jobs(self, processable: Iterable[tuple]) -> dict:
        """
        Batch-write in-progress transformation docs for every (grid, field) about to
        be dispatched, assigning each its doc id up front so workers never read Solr
        back (ADR 0001). An existing doc is reset via atomic update (id reused); a
        missing one is created with a client-generated uuid. One bulk write with
        commitWithin — atomic result updates later resolve against the tlog, so no
        hard commit is needed between this write and record_results.

        Returns {granule_filename: {(grid_name, field_name): doc_id}}.
        """
        in_progress_msg = (
            "Transformation in progress (or interrupted before completion)"
        )
        started_dt = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

        updates = []
        doc_id_maps = {}
        for granule, grid_fields in processable:
            filename = granule["filename_s"]
            source_path = granule.get("pre_transformation_file_path_s")
            checksum = granule.get("checksum_s")
            hemi = self._granule_hemi(filename)
            field_map = {}
            for grid_name, fields in grid_fields.items():
                for field in fields:
                    existing_id = self.existing_tx_ids.get(
                        (filename, grid_name, field.name)
                    )
                    if existing_id:
                        # Reset status + refresh checksum in case the granule was
                        # re-harvested. Atomic update keyed by the existing id.
                        doc_id = existing_id
                        updates.append(
                            {
                                "id": doc_id,
                                "transformation_in_progress_b": {"set": True},
                                "success_b": {"set": False},
                                "transformation_started_dt": {"set": started_dt},
                                "error_message_s": {"set": in_progress_msg},
                                "origin_checksum_s": {"set": checksum},
                                **self._fingerprint_update(granule, atomic=True),
                            }
                        )
                    else:
                        doc_id = str(uuid.uuid4())
                        updates.append(
                            {
                                "id": doc_id,
                                "type_s": "transformation",
                                "date_dt": granule.get("date_dt"),
                                "dataset_s": self.ds_name,
                                "transformation_started_dt": started_dt,
                                "pre_transformation_file_path_s": source_path,
                                "hemisphere_s": hemi,
                                "origin_checksum_s": checksum,
                                "grid_name_s": grid_name,
                                "field_s": field.name,
                                "transformation_in_progress_b": True,
                                "success_b": False,
                                "error_message_s": in_progress_msg,
                                **self._fingerprint_update(granule, atomic=False),
                            }
                        )
                    field_map[(grid_name, field.name)] = doc_id
            doc_id_maps[filename] = field_map

        if updates:
            solr_utils.solr_update(stamp_run_id(updates, self.run_id), commit=False)
        return doc_id_maps

    def _fingerprint_update(self, granule: dict, atomic: bool) -> dict:
        if not self.dependency:
            return {}
        fp = self.dependency.fingerprint(granule.get("date_dt"))
        return {"input_fingerprint_s": {"set": fp} if atomic else fp}

    def record_results(self, results: Iterable[TxResult]) -> None:
        """
        Batch-write worker TxResults back to their preassigned transformation docs.
        One bulk atomic update with commitWithin; the parent is the sole Solr writer
        for transformation status, so load is independent of --multiprocesses.
        """
        completed_dt = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        updates = []
        for res in results:
            if not res.doc_id:
                # Should not happen — every dispatched (grid, field) got an id in
                # prepopulate_jobs — but guard so a missing id can't corrupt the batch.
                logger.warning(
                    f"No doc id for transformation result {res.grid}/{res.field}; "
                    f"skipping status write."
                )
                continue
            update = {
                "id": res.doc_id,
                "transformation_in_progress_b": {"set": False},
                "success_b": {"set": res.success},
                "transformation_completed_dt": {"set": completed_dt},
                "error_message_s": {"set": res.error_message},
            }
            if res.success:
                update["filename_s"] = {"set": res.output_filename}
                update["transformation_file_path_s"] = {"set": res.output_path}
                update["transformation_checksum_s"] = {"set": res.checksum}
                update["transformation_version_f"] = {"set": self.t_version}
            updates.append(update)

        if updates:
            solr_utils.solr_update(stamp_run_id(updates, self.run_id), commit=False)

    def record_unprocessable(self, unprocessable: Iterable[tuple]) -> None:
        """
        Record harvest-quality failures for granules that will not be dispatched
        (no source path, or a source file that is missing/too small). The parent owns
        this Solr write (Decision 1) so workers only ever receive processable granules.
        Mirrors prepopulate_jobs' existing-id-vs-uuid handling; one bulk write.
        """
        if not unprocessable:
            return
        completed_dt = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        updates = []
        for granule, grid_fields in unprocessable:
            filename = granule["filename_s"]
            source_path = granule.get("pre_transformation_file_path_s")
            file_size = granule.get("file_size_l") or 0
            if not source_path:
                error_msg = (
                    "Granule not harvested properly: no source file path recorded."
                )
            else:
                error_msg = (
                    f"Granule not harvested properly: source file missing or too small "
                    f"({file_size} bytes)."
                )
            logger.error(f"{filename}: {error_msg} Skipping.")
            hemi = self._granule_hemi(filename)
            for grid_name, fields in grid_fields.items():
                for field in fields:
                    existing_id = self.existing_tx_ids.get(
                        (filename, grid_name, field.name)
                    )
                    if existing_id:
                        updates.append(
                            {
                                "id": existing_id,
                                "success_b": {"set": False},
                                "transformation_in_progress_b": {"set": False},
                                "transformation_completed_dt": {"set": completed_dt},
                                "error_message_s": {"set": error_msg},
                            }
                        )
                    else:
                        # No doc yet — create one so the failure is visible on the
                        # dashboard instead of silently skipped.
                        updates.append(
                            {
                                "id": str(uuid.uuid4()),
                                "type_s": "transformation",
                                "dataset_s": self.ds_name,
                                "date_dt": granule.get("date_dt"),
                                "grid_name_s": grid_name,
                                "field_s": field.name,
                                "hemisphere_s": hemi,
                                "pre_transformation_file_path_s": source_path or "",
                                "transformation_started_dt": completed_dt,
                                "transformation_completed_dt": completed_dt,
                                "transformation_in_progress_b": False,
                                "success_b": False,
                                "error_message_s": error_msg,
                            }
                        )
        if updates:
            solr_utils.solr_update(stamp_run_id(updates, self.run_id), commit=False)
        self.unprocessable_count = len(unprocessable)

    def _granule_hemi(self, filename: str) -> str:
        """
        Hemisphere tag ('nh'/'sh', or '' for non-hemispherical datasets) for a granule
        filename, matching the convention in reconstruct_tx_solr_doc.
        """
        if self.hemi_pattern:
            if self.hemi_pattern["north"] in filename:
                return "nh"
            elif self.hemi_pattern["south"] in filename:
                return "sh"
        return ""

    def get_tx_jobs(self):
        fq = [f"dataset_s:{self.ds_name}", "type_s:transformation"]
        # fl scoped to the tx fields used below + in need_to_update(). This is the
        # largest query in the stage (granules x grids x fields); keep in sync if new
        # tx fields are read here.
        solr_txs = solr_utils.solr_query(
            fq,
            fl="id,pre_transformation_file_path_s,field_s,grid_name_s,success_b,transformation_version_f,origin_checksum_s,input_fingerprint_s,transformation_file_path_s",
        )
        tx_dict = defaultdict(list)
        self.existing_tx_ids = {}
        for tx in solr_txs:
            filename = tx["pre_transformation_file_path_s"].split("/")[-1]
            tx_dict[filename].append(tx)
            # Let prepopulate_jobs / record_unprocessable reuse this doc's id (atomic
            # update) instead of reading it back or minting a new one.
            self.existing_tx_ids[(filename, tx["grid_name_s"], tx["field_s"])] = tx[
                "id"
            ]

        all_jobs = []
        reconstructed = 0
        recovered = []
        stale = []
        for granule in self.harvested_granules:
            if self.dependency and not self.dependency.covers(granule["date_dt"]):
                self.waiting_count += 1
                stale.extend(
                    tx
                    for tx in tx_dict[granule["filename_s"]]
                    if tx.get("transformation_version_f") != self.t_version
                    and tx["grid_name_s"] in self.grids
                )
                continue
            grid_fields = {}
            for grid in self.grids:
                fields_for_grid = []
                for field in self.fields:
                    update = True
                    for tx in tx_dict[granule["filename_s"]]:
                        if tx["field_s"] == field.name and tx["grid_name_s"] == grid:
                            update = self.need_to_update(granule, tx)
                            if update:
                                # An unsuccessful doc may be the residue of an
                                # interrupted run whose output is complete on disk;
                                # adopt it instead of re-transforming.
                                doc_id = self.recoverable_from_disk(
                                    granule, tx, grid, field
                                )
                                if doc_id:
                                    recovered.append((doc_id, granule, grid, field))
                                    update = False
                            break
                    else:
                        update = self.need_to_transform(granule, grid, field)
                        if not update:
                            self.reconstruct_tx_solr_doc(granule, grid, field)
                            reconstructed += 1
                            # Reconstruction hashes each output file, so a large
                            # backlog takes minutes — log progress so job generation
                            # doesn't look hung.
                            if reconstructed % 250 == 0:
                                logger.info(
                                    f"Reconstructed {reconstructed} missing transformation "
                                    f"docs from existing outputs so far..."
                                )
                    if update:
                        fields_for_grid.append(field)
                if fields_for_grid:
                    grid_fields[grid] = fields_for_grid
            if grid_fields:
                all_jobs.append((granule, grid_fields))

        self.reconstructed_count = reconstructed
        if self.waiting_count:
            logger.info(
                f"{self.waiting_count} granule(s) waiting on {self.dependency.name}, "
                f"which reaches {self.dependency.coverage_end}"
            )
        self.retire_stale_held(stale)
        self.record_recovered(recovered)
        if reconstructed or recovered:
            if reconstructed:
                logger.info(
                    f"Reconstructed {reconstructed} missing transformation Solr doc(s) from "
                    f"existing outputs (no re-transformation needed)."
                )
            # reconstruct_tx_solr_doc and record_recovered use commitWithin; flush the
            # batch now so the docs are searchable before pipeline_cleanup counts them.
            solr_utils.commit_solr()
        return all_jobs

    def retire_stale_held(self, txs: list[dict]) -> None:
        """
        Delete the outputs and docs of held granules that were made at an older t_version.

        After a version bump the covered days re-transform and the held ones cannot until
        MERRA2 reaches them. Aggregation takes every successful doc regardless of version, so
        keeping the old outputs would build one year from two methods; a gap at the end of
        the record is the honest state until the held days transform.
        """
        if not txs:
            return
        for tx in txs:
            path = tx.get("transformation_file_path_s")
            if path and os.path.exists(path):
                os.remove(path)
        solr_utils.solr_update({"delete": [tx["id"] for tx in txs]})
        logger.info(
            f"Retired {len(txs)} transformation(s) of held granules made at an older "
            f"t_version; they re-transform once {self.dependency.name} reaches them."
        )

    def record_recovered(self, recovered: Iterable[tuple]) -> None:
        """
        Mark transformation docs left unsuccessful by an interrupted run as successful,
        using the output already on disk. One bulk atomic update with commitWithin.

        These are atomic updates against the existing doc id, NOT new docs via
        reconstruct_tx_solr_doc: that function mints a fresh uuid and a full doc, which
        would duplicate a doc that already exists here.

        Hashing the outputs is the expensive part (one md5 per file), but it is the same
        work reconstruct_tx_solr_doc already does and is orders of magnitude cheaper
        than re-running the transformations.
        """
        if not recovered:
            return

        updates = []
        for doc_id, granule, grid_name, field in recovered:
            output_path = self._output_path(granule, grid_name, field)
            completed_dt = datetime.utcfromtimestamp(
                os.path.getmtime(output_path)
            ).strftime("%Y-%m-%dT%H:%M:%SZ")
            updates.append(
                {
                    "id": doc_id,
                    "transformation_in_progress_b": {"set": False},
                    "success_b": {"set": True},
                    "filename_s": {"set": os.path.basename(output_path)},
                    "transformation_file_path_s": {"set": output_path},
                    "transformation_checksum_s": {"set": file_utils.md5(output_path)},
                    "transformation_version_f": {"set": self.t_version},
                    "transformation_completed_dt": {"set": completed_dt},
                    "error_message_s": {"set": ""},
                }
            )
            if len(updates) % 250 == 0:
                logger.info(
                    f"Recovered {len(updates)} interrupted transformation(s) from "
                    f"existing outputs so far..."
                )

        self.recovered_count = len(updates)
        logger.info(
            f"Recovered {self.recovered_count} transformation(s) left unfinished by an "
            f"interrupted run; outputs on disk are current, so no re-transformation needed."
        )
        solr_utils.solr_update(stamp_run_id(updates, self.run_id), commit=False)

    def need_to_update(self, granule: dict, tx: dict) -> bool:
        """
        Triple if:
        1. do we have a version entry,
        2. compare transformation version number and current transformation version number
        3. compare checksum of harvested file (currently in solr) and checksum
        of the harvested file that was previously transformed (recorded in transformation entry)
        """
        if (
            tx.get("success_b")
            and tx.get("transformation_version_f") == self.t_version
            and tx["origin_checksum_s"] == granule["checksum_s"]
            and self._fingerprint_matches(granule, tx)
        ):
            return False
        return True

    def _fingerprint_matches(self, granule: dict, tx: dict) -> bool:
        """
        Whether the upstream inputs a successful doc was built from are still current.

        A doc with no fingerprint is accepted as current, so adding ``requires`` to a dataset
        does not by itself re-transform everything; a ``t_version`` bump does.
        """
        if not self.dependency:
            return True
        have = tx.get("input_fingerprint_s")
        if have is None:
            return True
        return have == self.dependency.fingerprint(granule["date_dt"])

    def recoverable_from_disk(self, granule: dict, tx: dict, grid_name: str, field):
        """
        Decide whether an unsuccessful transformation doc is merely the residue of an
        interrupted run whose output is in fact complete on disk. Returns the doc id to
        mark successful, or None to re-transform.

        Why this exists: prepopulate_jobs writes a doc with success_b=False for every
        dispatched (grid, field) using commitWithin, so on a long run those docs are
        committed well before a late crash. On the next run get_tx_jobs finds them and
        routes to need_to_update, which re-transforms — meaning the filesystem fallback
        in need_to_transform (reached only when NO doc exists) never fires, and a
        25k-job run that dies at the end redoes all 25k despite every output netCDF
        sitting valid on disk. This is the gap in ADR 0001's stated recovery story.

        Guards, in order of cost:
        - Only an unsuccessful doc is a recovery candidate; a successful one is already
          handled by need_to_update.
        - origin_checksum_s must still match the granule's current checksum. If the
          granule was re-harvested since that doc was written, the output on disk came
          from the old source and must be rebuilt no matter how current it looks.
        - The output itself must pass usable_output_exists (version + failure
          placeholder + mtime), which is where the file is actually opened.
        """
        if tx.get("success_b"):
            return None
        if not tx.get("id"):
            return None
        if tx.get("origin_checksum_s") != granule.get("checksum_s"):
            return None
        if self.dependency and tx.get(
            "input_fingerprint_s"
        ) != self.dependency.fingerprint(granule["date_dt"]):
            return None
        if not self.usable_output_exists(granule, grid_name, field):
            return None
        return tx["id"]

    def _output_path(self, granule: dict, grid_name: str, field) -> str:
        """
        Conventional path of the transformed output for a granule/grid/field. Must stay
        in step with grid_transformation.transform(), which builds the same path from
        the same parts when it writes the file.
        """
        stem = os.path.splitext(granule["filename_s"])[0]
        return os.path.join(
            OUTPUT_DIR,
            self.ds_name,
            "transformed_products",
            grid_name,
            "transformed",
            field.name,
            f"{grid_name}_{field.name}_{stem}.nc",
        )

    def usable_output_exists(self, granule: dict, grid_name: str, field) -> bool:
        """
        True when the transformed output on disk can be trusted as a completed,
        successful transformation: it exists, is newer than its source granule, was
        produced by the current transformation version, and is not a failure
        placeholder.

        The version check is what makes bumping t_version in config the single lever
        that forces re-transformation after any output-affecting code change.

        The failure-placeholder check is essential, not defensive: a failed mapping
        still writes an output netCDF (an all-fill-value record) stamped with the
        current version and a fresh mtime, so exists + newer + current version is NOT
        sufficient to conclude success. Without this check a real failure would be
        accepted as a finished transformation and recorded success_b=True.
        """
        output_path = self._output_path(granule, grid_name, field)
        if not os.path.exists(output_path):
            return False
        source_path = granule.get("pre_transformation_file_path_s")
        if not source_path or not os.path.exists(source_path):
            return False
        if os.path.getmtime(output_path) <= os.path.getmtime(source_path):
            return False

        version, failed = self._inspect_output_file(output_path)
        if version != self.t_version:
            logger.info(
                f"Existing transformed file {output_path} was produced by a "
                f"different transformation version — will re-transform."
            )
            return False
        if failed:
            logger.info(
                f"Existing transformed file {output_path} is a failure placeholder "
                f"(empty record written by a failed transformation) — will re-transform."
            )
            return False
        return True

    def need_to_transform(self, granule: dict, grid_name: str, field) -> bool:
        """
        Filesystem fallback used when no Solr transformation doc exists for a
        granule/grid/field combination. Skip reprocessing only if the output on disk is
        trustworthy per usable_output_exists().
        """
        return not self.usable_output_exists(granule, grid_name, field)

    def _inspect_output_file(self, output_path: str) -> tuple:
        """
        Read back the two things that decide whether an existing output netCDF can be
        trusted as a completed transformation: ``(transformation_version, failed)``.

        ``transformation_version`` is a *global* attribute; ``empty_record_note`` is set
        on the DataArray and so lands as a *variable* attribute — hence the two
        different lookups. Both are read in one open, because this runs once per
        candidate output file and a large backlog means tens of thousands of opens.

        ``failed`` is True when any data variable carries a failure note
        (is_failure_note), i.e. the file is a placeholder written by a failed
        transformation. An unreadable file returns ``(None, True)``: it is both a
        version mismatch and untrustworthy, so every caller re-transforms.
        """
        try:
            with xr.open_dataset(output_path) as ds:
                version = ds.attrs.get("transformation_version")
                failed = any(
                    is_failure_note(ds[var].attrs.get("empty_record_note"))
                    for var in ds.data_vars
                )
        except Exception:
            return None, True

        if version is not None:
            try:
                version = float(version)
            except (TypeError, ValueError):
                pass
        return version, failed

    def reconstruct_tx_solr_doc(self, granule: dict, grid_name: str, field) -> None:
        """
        Creates a Solr transformation doc from an existing output file when the
        doc is missing but processing was determined to be unnecessary.  Mirrors
        the fields written by prepopulate_jobs() + record_results() (a completed,
        successful transformation).
        """
        stem = os.path.splitext(granule["filename_s"])[0]
        output_filename = f"{grid_name}_{field.name}_{stem}.nc"
        output_path = os.path.join(
            OUTPUT_DIR,
            self.ds_name,
            "transformed_products",
            grid_name,
            "transformed",
            field.name,
            output_filename,
        )

        hemi = ""
        if self.hemi_pattern:
            if self.hemi_pattern["north"] in granule["filename_s"]:
                hemi = "nh"
            elif self.hemi_pattern["south"] in granule["filename_s"]:
                hemi = "sh"

        completed_dt = datetime.utcfromtimestamp(
            os.path.getmtime(output_path)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

        doc = {
            "type_s": "transformation",
            "date_dt": granule["date_dt"],
            "dataset_s": self.ds_name,
            "pre_transformation_file_path_s": granule.get(
                "pre_transformation_file_path_s"
            ),
            "hemisphere_s": hemi,
            "origin_checksum_s": granule.get("checksum_s"),
            "grid_name_s": grid_name,
            "field_s": field.name,
            "transformation_in_progress_b": False,
            "transformation_started_dt": completed_dt,
            "success_b": True,
            "filename_s": output_filename,
            "transformation_file_path_s": output_path,
            "transformation_completed_dt": completed_dt,
            "transformation_checksum_s": file_utils.md5(output_path),
            "transformation_version_f": self.t_version,
            "error_message_s": "",
            **self._fingerprint_update(granule, atomic=False),
        }

        # commit=False: these are written in bulk from get_tx_jobs (one per missing
        # grid/field/granule doc) and are not read back within the same run. A hard
        # commit per doc was a commit/searcher-warming storm that made job generation
        # hang for minutes on datasets with many existing outputs. get_tx_jobs issues
        # a single commit after the batch.
        r = solr_utils.solr_update(
            stamp_run_id([doc], self.run_id), r=True, commit=False
        )
        if r.status_code == 200:
            logger.debug(
                f"Reconstructed missing Solr transformation doc for {output_filename}"
            )
        else:
            logger.warning(
                f"Failed to reconstruct Solr transformation doc for {output_filename}"
            )
