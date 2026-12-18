# MERRA2 is kept as a native-grid store the pipeline maintains, and granules wait for it

## Status

proposed. Supersedes the inputs, the per-year ancillary, the nearest-llc90-cell sampling and
the fail-on-missing policy of [ADR 0003](0003-merra2-inverse-barometer.md). The IB formula, the
air-tide removal from the field, and leaving M2 in are unchanged.

## Context

ADR 0003 read hourly SLP from `SLP_merra2tollc90_<YYYY>` binaries and an annual
`ib_ancillary` built from each. Both were made outside the repo: `merra2_scripts/` (reference
material from the scientist who produced them, not committed) wget the full `M2I1NXASM` daily
files from `goldsmr4.gesdisc.eosdis.nasa.gov` under a hard-coded stream id `400`,
concatenate them per year to native-grid `>f4` binaries, and a further regrid step we do not
have puts them on llc90. That left three problems.

- The correction could not be reproduced by anyone outside, since the llc90 step was not
  available and the binaries are not published.
- Every MERRA2 month needed hand work: regenerate the year's binary, rebuild its ancillary.
  Until then every granule past the old end of the year failed.
- Rebuilding an ancillary refit that year's air tide, so the IB of granules already
  transformed changed under them without anything recording it.

## Decision

**The pipeline keeps its own MERRA2 SLP store on the native grid.** A `merra2` stage (`python
-m merra2 sync`, and first in `--step all` when any dataset sets `requires: [merra2_slp]`)
discovers `M2I1NXASM` v5.12.4 days through CMR (concept C1276812820-GES_DISC, DOI
10.5067/3Z173KIE2TPD) and fetches SLP alone through OPeNDAP, 8 MB a day against the 207 MB
file. CMR returns the real granule name, so the stream id (100/200/300/400 by era, 401 for a
reissued month) is never assumed. Each day is validated (shape, 00-23Z times, 80-110 kPa,
grid origin) and written to `MERRA2_DIR/slp/YYYY/MERRA2_SLP_YYYYMMDD.nc` with its source
granule, stream, CMR `updated` time and a checksum of the values. Solr holds one
`merra2_day` doc per day and a `merra2_status` doc with the end of the contiguous record. The
ocean fraction `FROCEAN` comes once from `M2C0NXASM` (DOI 10.5067/ME5QX6Q5IGGU).

**The IB is sampled on the native grid,** bilinear in space with longitude wrap and linear in
time, reading the granule's day and the next. There is no llc90 step anywhere.

**`P_ref` is computed at run time** as the `FROCEAN`·cos(lat)-weighted mean of the
tide-removed field at each hour, replacing the llc90 wet-mask area weights of the ancillary.

**The air tide is one fixed climatology,** the mean of the per-year S1/S2/S3 fits with
seasonal modulation over the complete years 1992-2025, written once to
`merra2_air_tide_climatology_v1.nc`. It is not refit when MERRA2 extends.

**A granule MERRA2 does not yet cover waits.** `TxJobFactory` does not dispatch a granule
whose next midnight is past the store's coverage. It gets no transformation doc and no
placeholder file, is counted as waiting in the status text and on the dataset doc, and
transforms on the first run after coverage reaches it. `PretransformationError` stays as the
guard for a real gap inside the record. A held granule's outputs from an older `t_version` are
deleted with their docs: aggregation takes every successful doc whatever its version, so
keeping them would build the last year from two IB methods, and a gap at the end of the record
is visible where a mid-year change of method is not.

**Reissued MERRA2 re-transforms automatically; the climatology is refit by hand.** Each
transformation doc stores `input_fingerprint_s`, a hash of the checksums of the two MERRA2
days it read plus the climatology id. A reissued day changes its checksum, so the granules
that read it no longer match and re-transform, and their years re-aggregate. The sync warns
when 5% of the climatology's fit-period days have been reissued since the fit; refitting is
then `python -m merra2 build-climatology` and a `t_version` bump.

**No MERRA2 data goes in git or is published.** The store, the constants file and the
climatology are all reproducible from public MERRA2 with an Earthdata login that has
authorized the GES DISC application. Outputs cite Gelaro et al. (2017) and the DOIs and record
the MERRA2 days, their checksums and the climatology id used.

## Considered options

- **Keep the external llc90 binaries and automate their production.** Rejected: the regrid
  step is not ours to run, the binaries are 125 GB of derived data no one else can rebuild,
  and llc90 sampling is coarser than the source for an along-track correction.
- **Treat MERRA2 as a Dataset.** Rejected: a Dataset config is swept into transform and
  aggregate and must declare Fields, and MERRA2 is an input to a correction, not an output.
- **An SLP climatology as the fallback past coverage.** Rejected: SLP anomalies are the
  signal. A climatological pressure would replace the IB with its seasonal mean for the most
  recent month and then change every one of those granules when the real data arrived.
- **Fail past coverage, as ADR 0003 did.** Rejected: MERRA2 lags by about a month, so every
  weekly run would record the newest month as failed and the run digest would report it as a
  failure every week. A wait is the true state.
- **Refit the air tide per year, automatically.** Rejected: a refit year changes the IB of
  granules already transformed. The climatology moves the ocean-mean IB by under 0.1 mm (1.1
  to 1.6 mm rms per cell) against the per-year fits, while extrapolating a per-year fit past
  its fit period is off by 9 mm rms, which is what the current partial year would need.
- **Re-transform on climatology changes automatically.** Rejected: one reissued month moves a
  34-year mean by far less than 0.1 mm, so the cost of a full reprocessing is not justified
  until the drift warning says enough has changed.

## Consequences

- Against the ADR 0003 llc90 IB, with the air tide off in both so only grid, sampling and
  `P_ref` differ, six days of March 2024 give per-sample correlation 0.9997, a difference std
  of 3.1-3.4 mm against an IB std of 125-154 mm, and a mean offset of +0.1 to +0.6 mm. The
  spread is consistent with nearest-cell sampling at 1 degree against bilinear at 0.5 degree;
  the offset is the change of `P_ref` domain from the llc90 wet mask to `FROCEAN`. Native SLP
  sampled at llc90 centres matches the llc90 binary to 5.6 Pa rms at the same hour and 52 Pa
  at one hour off, which confirms the time alignment.
- Area-weighted llc90 GMSL over 2020-01 to 2026-07 (2388 days, 241 cycles, identical cell
  coverage), with the climatology fitted over 2020-2025 only: native minus the ADR 0003 llc90
  IB is +0.26 mm with a per-cycle std of 0.24 mm, against a GMSL std of 8.3 mm. The offset
  holds between 0.21 and 0.29 mm in every year, with no trend (+0.004 mm/yr) and no step at
  the Jason-3 to Sentinel-6a handover (-0.04 ± 0.03 mm), so it is the `FROCEAN` `P_ref`
  domain and not drift. Against DAC the annual amplitude of the difference drops from 0.47 mm
  with the llc90 IB to 0.38 mm with the native one.
- About 8 MB a day, 3 GB a year, in `MERRA2_DIR`. A backfill from 1992 is about six hours
  with `MERRA2_WORKERS=12`.
- `MERRA2_SLP_DIR` and `MERRA2_IB_ANCILLARY_DIR` are gone; `MERRA2_DIR` replaces them.
- `t_version` for `NASA_SSH_REF_ALONGTRACK_V11` goes to 3.0.
- Transformation docs written before fingerprints existed carry none and are accepted as
  they are, so adopting this does not by itself force a rerun beyond the version bump.
- The 59-day alias and the annual-cycle residual against DAC described in ADR 0003 are
  properties of MERRA2 against ECMWF, not of the sampling, and are expected unchanged.

## References

- Gelaro, R. et al. (2017), The Modern-Era Retrospective Analysis for Research and
  Applications, Version 2 (MERRA-2), J. Climate, doi:10.1175/JCLI-D-16-0758.1
- GMAO (2015), MERRA-2 inst1_2d_asm_Nx, doi:10.5067/3Z173KIE2TPD
- GMAO (2015), MERRA-2 const_2d_asm_Nx, doi:10.5067/ME5QX6Q5IGGU
