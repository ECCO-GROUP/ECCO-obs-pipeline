import logging
import os
import pickle
import warnings
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import current_process
from typing import Iterable, List, Optional, Tuple

import netCDF4 as nc4
import numpy as np
import pyresample as pr
import xarray as xr
from baseclasses import Dataset, Field
from conf.global_settings import OUTPUT_DIR
from utils.pipeline_utils import file_utils, grid_registry
from utils.processing_utils import ds_functions, records, transformation_utils
from utils.processing_utils.ds_functions import (
    PosttransformationFuncs,
    PreprocessingFuncs,
    PretransformationFuncs,
)

logger = logging.getLogger(str(current_process().pid))


@dataclass
class TxResult:
    """
    Outcome of transforming one (grid, field) for one granule, returned by a worker
    to the parent (see ADR 0001). Workers are pure compute: they write the output
    netCDF and hand back these records; the parent (TxJobFactory) does all Solr I/O
    in batch, keyed by ``doc_id``.

    ``doc_id`` is preassigned by the parent in prepopulate_jobs() before dispatch, so
    no per-field Solr read-back is needed to locate the doc. On failure the
    file-related fields stay None and ``error_message`` explains why.
    """

    doc_id: Optional[str]
    grid: str
    field: str
    success: bool
    output_filename: Optional[str] = None
    output_path: Optional[str] = None
    checksum: Optional[str] = None
    error_message: str = ""


BINARY_DTYPE = "f4"
NETCDF_FILL_VALUE = nc4.default_fillvals[BINARY_DTYPE]
# Source-dataset attributes carried into each output; see merra2_ib.inverse_barometer_at.
PROVENANCE_ATTR_PREFIXES = ("merra2_", "ib_", "air_tide_", "atmospheric_correction")

# Per-process caches. Populated lazily by the first job to touch a given grid /
# factors file in a worker, then reused for every subsequent granule that worker
# handles. Module-level globals => each forked worker gets its own copy; there is
# no cross-process sharing or synchronisation to worry about.
_grid_ds_cache: dict = {}
_factors_cache: dict = {}


def load_grid(grid_name: str) -> xr.Dataset:
    """
    Open a target grid file once per worker process and reuse it thereafter.

    Cached post-``reset_coords()`` to match the transform() call site. The returned
    dataset is treated as read-only downstream (make_factors / transform only read
    from it); any caller that needs to mutate it must copy first.

    The path comes from the grid registry rather than ``f"grids/{grid_name}.nc"``: a
    grid's name is its ``name`` global attribute, which is allowed to differ from its
    filename, and rebuilding the path from the name raised FileNotFoundError here for
    any grid where the two diverge.
    """
    grid_ds = _grid_ds_cache.get(grid_name)
    if grid_ds is None:
        grid_ds = xr.open_dataset(grid_registry.grid_path(grid_name)).reset_coords()
        _grid_ds_cache[grid_name] = grid_ds
    return grid_ds


class Transformation(Dataset):
    def __init__(self, config: dict, source_file_path: str, granule_date: str):
        super().__init__(config)
        self.file_name: str = os.path.splitext(source_file_path.split("/")[-1])[0]
        self.transformation_version: float = config.get("t_version")
        self.date: str = granule_date
        self.hemi: str = self._get_hemi(config)

        # Projection information
        self.data_res: float = self._compute_data_res(config)
        self.area_extent: Iterable = config.get(f"area_extent{self.hemi}")
        self.dims: Iterable = config.get(f"dims{self.hemi}")
        self.proj_info: dict = config.get(f"proj_info{self.hemi}")

        # Processing information
        self.time_bounds_var: str = config.get("time_bounds_var", None)
        self.transpose: bool = config.get("transpose", False)

        self.mapping_operation: str = config.get("mapping_operation", "mean")

        # Source geometry: "grid" (default, regular lon/lat grid, unchanged) or
        # "along_track" (1-D per-sample lat/lon observations binned to nearest cell).
        self.source_type: str = config.get("source_type", "grid")
        self.lat_var: str = config.get("lat_var", "latitude")
        self.lon_var: str = config.get("lon_var", "longitude")
        # Whether transform_to_target_grid may fill point-free cells with a nearest
        # neighbor. Off by default for along_track (keeps output honestly sparse);
        # on by default for grid (today's behavior).
        self.allow_nearest_neighbor: bool = config.get(
            "allow_nearest_neighbor", self.source_type == "grid"
        )

    def _compute_data_res(self, config):
        """ """
        res = config.get("data_res")
        if type(res) is str:
            if "/" in res:
                num, den = res.replace(" ", "").split("/")
                res = float(num) / float(den)
            else:
                res = float(res)
        return res

    def _get_hemi(self, config):
        """
        Extracts hemisphere from filename. One of either 'nh' or 'sh'
        """
        if "hemi_pattern" in config:
            if config["hemi_pattern"]["north"] in self.file_name:
                return "_nh"
            elif config["hemi_pattern"]["south"] in self.file_name:
                return "_sh"
        return ""

    def apply_funcs(self, data_object, funcs: Iterable):
        logger = logging.getLogger(str(current_process().pid))
        for func_to_run in funcs:
            logger.debug(f"Applying {func_to_run} to {self.file_name} data")
            try:
                callable_func = getattr(ds_functions, func_to_run)
                data_object = callable_func(data_object)
                logger.debug(f"{func_to_run} successfully ran on {self.file_name}")
            except Exception as e:
                logger.exception(
                    f"{func_to_run} failed to run on {self.file_name}: {e}"
                )
                raise Exception(f"{func_to_run} failed to run on {self.file_name}")
        return data_object

    def make_factors(
        self, grid_ds: xr.Dataset, ds: xr.Dataset = None
    ) -> Tuple[dict, np.ndarray, dict]:
        """
        Generate mappings from source to target grid.

        grid_ds : target ECCO grid dataset
        ds      : the loaded source granule. Required for source_type == "along_track"
                  (per-sample lat/lon differ every granule); the grid path ignores it
                  and synthesizes a static source grid from the config instead, so it
                  defaults to None for grid-path callers (tests, quicklook notebooks).

        Returns Tuple
        (source_indices_within_target_radius_i,
        num_source_indices_within_target_radius_i,
        nearest_source_index_to_target_index_i)

        """
        logger = logging.getLogger(str(current_process().pid))

        grid_name = grid_ds.name

        # Along-track factors are NOT cacheable: the source lat/lon differ every
        # granule, so the grid+hemi+t_version cache key would collide across granules
        # and silently reuse the first granule's factors. Bypass both caches and
        # compute fresh per granule (ADR 0002).
        if self.source_type == "along_track":
            # Factors depend only on the per-sample coordinates, which are shared
            # across all fields of the granule, so a single set serves every field —
            # exactly like the grid path. But the coordinates differ every granule, so
            # they are NOT cacheable: bypass both the in-memory _factors_cache and the
            # on-disk pickle and recompute fresh per granule (ADR 0002).
            logger.debug(
                f"Creating {grid_name} along-track factors for {self.file_name}"
            )
            return transformation_utils.along_track_factors(
                ds[self.lon_var].values,
                ds[self.lat_var].values,
                grid_ds,
            )

        factors_file = f"{grid_name}{self.hemi}_v{self.transformation_version}_factors"
        factors_path = os.path.join(
            OUTPUT_DIR, self.ds_name, "transformed_products", factors_file
        )
        os.makedirs(os.path.dirname(factors_path), exist_ok=True)

        # factors_path already encodes grid + hemi + t_version, so it is a correct
        # cache key for hemispherical datasets and survives a t_version bump.
        cached = _factors_cache.get(factors_path)
        if cached is not None:
            return cached

        if os.path.exists(factors_path):
            logger.debug(f"Loading {grid_name} factors")
            with open(factors_path, "rb") as f:
                factors = pickle.load(f)
            _factors_cache[factors_path] = factors
            return factors
        else:
            logger.info(f"Creating {grid_name} factors for {self.ds_name}")

        # Use hemisphere specific variables if data is hemisphere specific
        source_grid_min_L, source_grid_max_L, source_grid = (
            transformation_utils.generalized_grid_product(
                self.data_res, self.area_extent, self.dims, self.proj_info
            )
        )

        # Define the 'swath' as the lats/lon pairs of the model grid
        target_grid = pr.geometry.SwathDefinition(
            lons=grid_ds.XC.values.ravel(), lats=grid_ds.YC.values.ravel()
        )

        # Retrieve target_grid_radius from model_grid file
        if "effective_grid_radius" in grid_ds:
            target_grid_radius = grid_ds.effective_grid_radius.values.ravel()
        elif "effective_radius" in grid_ds:
            target_grid_radius = grid_ds.effective_radius.values.ravel()
        elif "RAD" in grid_ds:
            target_grid_radius = grid_ds.RAD.values.ravel()
        elif "rA" in grid_ds:
            target_grid_radius = 0.5 * np.sqrt(grid_ds.rA.values.ravel())
        else:
            logger.exception(
                f"Unable to extract grid radius from {grid_ds.name}. Grid not supported"
            )

        factors = transformation_utils.find_mappings_from_source_to_target(
            source_grid,
            target_grid,
            target_grid_radius,
            source_grid_min_L,
            source_grid_max_L,
            grid_name=grid_name,
        )
        logger.debug(f"Saving {grid_name} factors")

        with open(factors_path, "wb") as f:
            pickle.dump(factors, f)
        _factors_cache[factors_path] = factors
        return factors

    def perform_mapping(
        self, ds: xr.Dataset, factors: Tuple, field: Field, model_grid: xr.Dataset
    ) -> xr.DataArray:
        """
        Maps source data to target grid and applies metadata
        """
        logger = logging.getLogger(str(current_process().pid))

        data_DA = records.make_empty_record(self.date, model_grid)

        data_DA.attrs["long_name"] = field.long_name
        data_DA.attrs["standard_name"] = field.standard_name
        data_DA.attrs["units"] = field.units
        data_DA.attrs["original_filename"] = self.file_name
        data_DA.attrs["original_field_name"] = field.name
        data_DA.attrs["interpolation_parameters"] = "bin averaging"
        data_DA.attrs["interpolation_code"] = "pyresample"
        data_DA.attrs["interpolation_date"] = str(np.datetime64(datetime.now(), "D"))

        data_DA.time.attrs["long_name"] = "center time of averaging period"

        data_DA.name = f"{field.name}_interpolated_to_{model_grid.name}"

        if self.transpose:
            orig_data = ds[field.name].values[0, :].T
        else:
            orig_data = ds[field.name].values

        # see if we have any valid data
        if np.sum(~np.isnan(orig_data)) > 0:
            data_model_projection = transformation_utils.transform_to_target_grid(
                *factors,
                orig_data,
                model_grid.XC.shape,
                operation=self.mapping_operation,
                allow_nearest_neighbor=self.allow_nearest_neighbor,
            )

            # put the new data values into the data_DA array.
            # --where the mapped data are not nan, replace the original values
            # --where they are nan, just leave the original values alone
            data_DA.values = np.where(
                ~np.isnan(data_model_projection), data_model_projection, data_DA.values
            )
            record_notes = ""
        else:
            logger.debug(
                f"Empty granule for {self.file_name} (no data to transform to grid {model_grid.name})"
            )
            record_notes = " -- empty record -- "

        if self.time_bounds_var:
            if self.time_bounds_var in ds:
                time_start = str(ds[self.time_bounds_var].values.ravel()[0])
                time_end = str(ds[self.time_bounds_var].values.ravel()[0])
            else:
                logger.info(
                    f"time_bounds_var {self.time_bounds_var} does not exist in file but is defined in config. \
                    Using other method for obtaining start/end times."
                )

        else:
            time_start = self.date
            if self.data_time_scale.upper() == "MONTHLY":
                month = str(np.datetime64(self.date, "M") + 1)
                time_end = str(np.datetime64(month, "ns"))
            elif self.data_time_scale.upper() == "DAILY":
                time_end = str(np.datetime64(self.date, "D") + np.timedelta64(1, "D"))

        if "-" not in time_start:
            time_start = f"{time_start[0:4]}-{time_start[4:6]}-{time_start[6:8]}"
            time_end = f"{time_end[0:4]}-{time_end[4:6]}-{time_end[6:8]}"

        data_DA.time_start.values[0] = time_start.replace("Z", "")
        data_DA.time_end.values[0] = time_end.replace("Z", "")

        # A granule's time can be a per-sample coordinate (along-track), so an empty
        # granule has a size-0 time array. Guard the [0] access and fall back to the
        # nominal record date rather than crashing on IndexError.
        if "time" in ds and ds["time"].values.size:
            data_DA.time.values[0] = ds["time"].values.ravel()[0]
        elif "Time" in ds and ds["Time"].values.size:
            data_DA.time.values[0] = ds["Time"].values.ravel()[0]
        else:
            data_DA.time.values[0] = self.date

        data_DA.attrs["notes"] = record_notes
        data_DA.attrs["original_time"] = str(data_DA.time.values[0])
        data_DA.attrs["original_time_start"] = str(data_DA.time_start.values[0])
        data_DA.attrs["original_time_end"] = str(data_DA.time_end.values[0])

        return data_DA

    def transform(
        self,
        model_grid: xr.Dataset,
        factors: Tuple,
        ds: xr.Dataset,
        fields: Iterable["Field"] = None,
    ) -> Iterable[Tuple[xr.Dataset, bool]]:
        """
        Function that actually performs the transformations. Returns a list of transformed
        xarray datasets, one dataset for each field being transformed for the given grid.
        If `fields` is provided, only those fields are transformed (must be a subset of
        self.fields). The returned list is aligned with the `fields` argument.
        """
        logger = logging.getLogger(str(current_process().pid))

        fields_iter = fields if fields is not None else self.fields

        logger.info(
            f"Transforming {len(fields_iter)} fields on {self.date} to {model_grid.name}"
        )

        record_date = self.date.replace("Z", "")

        field_DSs = []

        # =====================================================
        # Loop through fields to transform
        # =====================================================
        def empty_for(field: "Field", note: str) -> xr.DataArray:
            """
            Target-shaped empty record for a field that could not be mapped.

            The name must match perform_mapping's output so downstream hemisphere merging
            (open_and_concat) sees a consistent var.
            """
            da = records.make_empty_record(record_date, model_grid)
            da.name = f"{field.name}_interpolated_to_{model_grid.name}"
            da.attrs["long_name"] = field.long_name
            da.attrs["standard_name"] = field.standard_name
            da.attrs["units"] = field.units
            da.attrs["empty_record_note"] = note
            return da

        for field in fields_iter:
            logger.debug(f"Transforming {self.file_name} for field {field.name}")

            pre_error = ""
            if field.pre_transformations:
                try:
                    func_machine = PretransformationFuncs()
                    ds = func_machine.call_functions(field.pre_transformations, ds)
                except ds_functions.PretransformationError as e:
                    # The pre-transformation says its failure invalidates the output (e.g. the
                    # MERRA2 IB could not be built). Fail the field rather than mapping values
                    # that are missing a correction the config says they carry; success_b=False
                    # makes need_to_update retry it on the next run.
                    logger.error(f"Pre-transformation failed for {field.name}: {e}")
                    pre_error = str(e)
                except Exception as e:
                    logger.exception(e)

            error_message = ""
            if pre_error:
                error_message = f"Pre-transformation failed: {pre_error}"
                field_DA = empty_for(field, error_message)
                mapping_success = False
            elif field.name in ds.data_vars:
                try:
                    field_DA = self.perform_mapping(ds, factors, field, model_grid)
                    mapping_success = True
                except Exception as e:
                    logger.exception(f"Transformation failed: {e}")
                    error_message = str(e)
                    field_DA = empty_for(field, "Transformation failed")
                    mapping_success = False
            else:
                logger.warning(
                    f"Field {field.name} is missing from source data. Making empty record."
                )
                # mapping_success stays True: an empty record is valid output and we
                # don't want to re-transform this every run. The error_message carries
                # the data-quality issue so it surfaces on the dashboard as a warning.
                error_message = f"Field '{field.name}' missing from source data — empty record created"
                field_DA = empty_for(field, f"{field.name} missing from source data")
                mapping_success = True

            # =====================================================
            # Post transformation functions
            # =====================================================
            if mapping_success:
                try:
                    func_machine = PosttransformationFuncs()
                    field_DA = func_machine.call_functions(
                        field.post_transformations, field_DA
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        field_DA.attrs["valid_min"] = np.nanmin(field_DA.values)
                        field_DA.attrs["valid_max"] = np.nanmax(field_DA.values)
                except Exception as e:
                    logger.exception(f"Post-transformation failed: {e}")
                    error_message = str(e)
                    field_DA = empty_for(field, "Post transformation(s) failed")
                    mapping_success = False

            field_DA.values = np.where(
                np.isnan(field_DA.values), NETCDF_FILL_VALUE, field_DA.values
            )

            # Make dataarray into dataset
            field_DS = field_DA.to_dataset()

            # Dataset metadata
            ds_meta = {
                "interpolated_grid": model_grid.name,
                "model_grid_type": model_grid.type,
                "original_dataset_title": self.og_ds_metadata.get(
                    "original_dataset_title"
                ),
                "original_dataset_short_name": self.og_ds_metadata.get(
                    "original_dataset_short_name"
                ),
                "original_dataset_url": self.og_ds_metadata.get("original_dataset_url"),
                "original_dataset_reference": self.og_ds_metadata.get(
                    "original_dataset_reference"
                ),
                "original_dataset_doi": self.og_ds_metadata.get("original_dataset_doi"),
                "interpolated_grid_id": model_grid.name,
                "transformation_version": self.transformation_version,
                "notes": self.note,
            }
            # Inputs a pre-transformation built the values from (the MERRA2 days and their
            # checksums), so the output can be traced back to them without the run's logs.
            ds_meta.update(
                {
                    k: v
                    for k, v in ds.attrs.items()
                    if k.startswith(PROVENANCE_ATTR_PREFIXES)
                }
            )

            field_DS = field_DS.assign_attrs(ds_meta)

            # add time_bnds coordinate
            # [start_time, end_time] dimensions
            start_time = field_DS.time_start.values
            end_time = field_DS.time_end.values

            time_bnds = np.array([start_time, end_time], dtype="datetime64")
            time_bnds = time_bnds.T
            field_DS = field_DS.assign_coords(
                {"time_bnds": (["time", "nv"], time_bnds)}
            )

            field_DS.time.attrs.update(bounds="time_bnds")

            # time stuff
            data_time_scale = self.data_time_scale
            if data_time_scale == "daily":
                period = "AVG_DAY"
                rec_end = field_DS.time_bnds.values[0][1]
            elif data_time_scale == "monthly":
                period = "AVG_MON"
                cur_year = int(self.date[:4])
                cur_month = int(self.date[5:7])

                if cur_month < 12:
                    rec_end = np.datetime64(
                        f"{cur_year}-{str(cur_month + 1).zfill(2)}-01", "ns"
                    )
                else:
                    rec_end = np.datetime64(f"{cur_year + 1}-01-01", "ns")

            if "DEBIAS_LOCEAN" in self.ds_name:
                rec_end = field_DS.time.values[0] + np.timedelta64(1, "D")

            tb = records.TimeBound(rec_avg_end=rec_end, period=period)
            field_DS.time.values[0] = tb.center
            field_DS.time_bnds.values[0][0] = tb.bounds[0]
            field_DS.time_bnds.values[0][1] = tb.bounds[1]

            field_DS = field_DS.drop("time_start")
            field_DS = field_DS.drop("time_end")
            field_DSs.append((field_DS, mapping_success, error_message))

        return field_DSs

    def load_file(self, source_file_path: str) -> xr.Dataset:
        if self.preprocessing_function:
            logging.info(
                f"Applying preprocessing function {self.preprocessing_function}"
            )
            func_machine = PreprocessingFuncs()
            ds = func_machine.call_function(
                self.preprocessing_function, source_file_path, self.fields
            )
        else:
            ds = xr.open_dataset(source_file_path, decode_times=True)
        ds.attrs["original_file_name"] = self.file_name
        return ds


def transform(
    source_file_path: str,
    tx_jobs: dict,
    config: dict,
    granule_date: str,
    doc_id_map: dict,
) -> List[TxResult]:
    """
    Pure compute (ADR 0001): performs and saves locally all remaining transformations
    for one source granule and returns a ``TxResult`` per (grid, field). Makes NO Solr
    calls — the parent (TxJobFactory) records every returned result in batch, mapping
    each back to its doc via the preassigned ``doc_id``.

    ``doc_id_map`` maps ``(grid_name, field_name) -> doc_id`` for every (grid, field)
    in ``tx_jobs``; the parent assigned these ids in prepopulate_jobs() before dispatch.
    """
    T = Transformation(config, source_file_path, granule_date)

    logger.debug(f"Loading {T.file_name} data")
    ds = T.load_file(source_file_path)

    grid_fields = [
        [f"({grid_name}, {field})" for field in tx_jobs[grid_name]]
        for grid_name in tx_jobs.keys()
    ]
    logger.debug(f"{T.file_name} needs to transform: {grid_fields} ")

    results: List[TxResult] = []

    # Iterate through grids in remaining_transformations
    for grid_name in tx_jobs.keys():
        fields: Iterable[Field] = tx_jobs[grid_name]

        try:
            logger.debug(f"Loading {grid_name} model grid")
            grid_ds = load_grid(grid_name)
            factors = T.make_factors(grid_ds, ds)

            # =====================================================
            # Run transformation
            # =====================================================
            logger.debug(f"Running transformations for {T.file_name}")

            # Returns list of transformed DSs, one per entry in `fields` (subset of
            # self.fields), aligned with `fields` so the zip below pairs correctly.
            field_DSs = T.transform(grid_ds, factors, ds, fields)

            # =====================================================
            # Save the output in netCDF format
            # =====================================================
            # Save each transformed granule for the current field
            for field, (field_DS, success, error_message) in zip(fields, field_DSs):
                output_filename = f"{grid_name}_{field.name}_{T.file_name}.nc"

                output_path = os.path.join(
                    OUTPUT_DIR,
                    T.ds_name,
                    "transformed_products",
                    grid_name,
                    "transformed",
                    field.name,
                )
                os.makedirs(output_path, exist_ok=True)

                transformed_location = os.path.join(output_path, output_filename)

                # save field_DS
                records.save_netcdf(field_DS, output_filename, output_path)

                # Checksum the just-written file here in the worker (local I/O on a
                # fresh file); the parent only records the value, never re-reads it.
                results.append(
                    TxResult(
                        doc_id=doc_id_map.get((grid_name, field.name)),
                        grid=grid_name,
                        field=field.name,
                        success=success,
                        output_filename=output_filename,
                        output_path=transformed_location,
                        checksum=file_utils.md5(transformed_location),
                        error_message=error_message,
                    )
                )

        except Exception as e:
            error_str = str(e) or repr(e)
            logger.exception(
                f"Transformation failed for {T.file_name} on grid {grid_name}: {error_str}"
            )
            # A grid-level failure (load_grid, make_factors, or an unexpected error)
            # fails every field for this grid; emit a failure result for each so the
            # parent marks them failed rather than leaving them stuck in-progress.
            for field in fields:
                results.append(
                    TxResult(
                        doc_id=doc_id_map.get((grid_name, field.name)),
                        grid=grid_name,
                        field=field.name,
                        success=False,
                        error_message=error_str,
                    )
                )

        logger.debug(
            f"CPU id {os.getpid()} saved {T.file_name} output files for grid {grid_name}"
        )

    return results
