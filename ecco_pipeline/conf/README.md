# Configuration files

## Dataset configs

Config file per dataset contains all information needed for a dataset to be run through the pipeline from harvesting through aggregation. See README in `ecco_pipeline/conf/ds_configs` for more information. `ecco_pipeline/conf/ds_configs/deprecated` contains configs for datasets no longer supported, typically because they have been supplanted by a newer version.

## global_settings.py

Script that contains some settings that are used globally throughout the pipeline, such as the location of the output directory. This file must be manually set up after cloning the repo. Start from `global_settings.py.example`.

### MERRA2 inverse barometer

`NASA_SSH_REF_ALONGTRACK_V11` synthesises its inverse barometer correction from MERRA2 sea level pressure rather than using the producer's `inv_bar_cor` (see [`docs/adr/0003-merra2-inverse-barometer.md`](../../docs/adr/0003-merra2-inverse-barometer.md)). Two settings support it:

- `MERRA2_SLP_DIR` — directory of annual hourly MERRA2 SLP on llc90, as MITgcm compact binaries named `SLP_merra2tollc90_<YYYY>`. About 3.7 GB per year, but only the ~26 hourly records bracketing a granule are read, so this can live on slower storage than `OUTPUT_DIR`.
- `MERRA2_IB_ANCILLARY_DIR` — per-year air-tide coefficients and hourly reference pressure derived from the above. Defaults to `MERRA2_SLP_DIR / 'ib_ancillary'`.

The ancillary must be built before the first transform, and rebuilt for any year whose SLP file has grown (the current year, as MERRA2 publishes):

```
python ecco_pipeline/utils/processing_utils/merra2_ib.py --years 1992-2026 \
    --grid-geometry /path/to/ECCO-GRID.nc
```

Years whose ancillary already matches the SLP file on disk are skipped, so this is safe to re-run; `--force` rebuilds anyway. About 25 MB per year. A granule MERRA2 cannot reach is reported as a failed transformation and retried on a later run, rather than being written with a different correction.