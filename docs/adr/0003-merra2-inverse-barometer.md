# The inverse barometer is synthesised from MERRA2, not taken from inv_bar_cor

## Status

accepted

## Context

NASA-SSH along-track `ssha` arrives with the producer's dynamic atmospheric correction
(`dac`) already applied. ECCO wants the simpler static inverse barometer instead, so the
transformation un-applies `dac` and adds an IB back: `ssha_out = ssha - dac + ib`. Until now
`ib` was the producer's own `inv_bar_cor`, the IB portion of the same DAC, shipped in the
granule.

Two things made that untenable.

**`inv_bar_cor` is not consistent across the reference-mission handover.** NASA-SSH runs one
cycle counter across missions: 866-1087 is Jason-3, 1088-1226 is Sentinel-6a, and the
boundary falls on 2022-03-28. `inv_bar_cor` is inherited from each source mission's GDR
(Jason-3 GDR_F, then Sentinel-6a G01), and the two partition the DAC into an IB plus a
high-frequency remainder using reference pressures that differ by about 0.093 hPa.

The cleanest measurement of this uses only the producer's own two fields, with MERRA2 nowhere
in it. `dac - inv_bar_cor` is the high-frequency remainder, whose global mean is near zero by
construction. Over 2,170 granules aggregated to 217 repeat cycles:

| | Jason-3 | Sentinel-6a | step |
| --- | --- | --- | --- |
| `mean(dac - inv_bar_cor)` | -0.460 +- 0.067 mm | +0.466 +- 0.048 mm | +0.926 +- 0.082 mm (11.2 sigma) |

A free breakpoint scan over ~200 candidate cycles lands on cycle 1092, and the step has the
same sign in all seven latitude bands (+0.73 to +1.35 mm). An era-blind MERRA2 IB steps
against `inv_bar_cor` by a matching +0.85 to +1.07 mm, which identifies `inv_bar_cor` as the
field that moved: had `dac` been the one to change, a correction independent of mission would
show no step. `dac` is consistent.

The size matters because it is not small next to what it corrupts. GMSL trend is about
3 mm/yr, so a 0.93 mm offset injected once in the middle of a 6-year record reads as roughly
a 2 mm apparent drift, which is what first surfaced this.

**The forthcoming high-latitude collections carry `dac` but no `inv_bar_cor`**, so an IB has
to be synthesised for them regardless. Doing it for the reference-mission collection too
keeps one correction across all of them.

## Decision

Compute the IB in-pipeline from hourly MERRA2 sea-level pressure on llc90, in a new
pre-transformation `NASA_SSH_apply_dac_merra2_ib` backed by
`utils/processing_utils/merra2_ib.py`. `inv_bar_cor` is not read, even when present.

`ib = -(P - P_ref) / (rho g)` with rho = 1025 kg/m^3 and g = 9.80665 m/s^2, giving
9.948 mm/hPa. Each observation is assigned to its nearest llc90 cell and interpolated
linearly in time between the bracketing hourly records, to its own timestamp. `P_ref` is the
ocean-area-weighted mean of the pressure field.

Four parts of this are load-bearing.

**The solar air tide is removed from the pressure field before sampling.** The DAC is forced
by ECMWF pressures with the air tides deliberately removed (Carrere et al., 2016), while raw
MERRA2 contains them: measured as the fraction of MERRA2's air tide each field carries, in the
tropics, `inv_bar_cor` reads -0.015 against an instantaneous MERRA2 IB's 1.0. MERRA2's S2 is
13 mm of IB response at the equator and 8.1 mm in the ocean-area mean. The reference orbit
samples a 12-hour tide at one local solar time per cycle, that phase rotates cycle to cycle,
and the result is a 7 mm oscillation in per-cycle GMSL at 58.74 days. Removing S1/S2/S3 is
therefore not a patch; it reproduces what the producer's forcing already did.

Removing it from the *field* rather than from the per-sample IB is required: subtracting from
the IB would leave `P_ref` carrying a tide the local pressure no longer has, which is a
spurious globally uniform oscillation.

**Fitted per cell as three harmonics with annual and semiannual modulation.** A
month-by-month fit would put twelve discontinuities a year into the correction, and a step in
a sea level correction is worse than the tide it removes. The seasonal cycle is real (monthly
S2 swings 7.29 to 8.94 mm about 8.10 mm), so it is modelled smoothly instead. Fitted per year,
which also sidesteps a faint 1995-2000 / 2001-2007 step that looks like a MERRA-2
observing-system change; tropical S2 is stationary to 1.8% over 1992-2025, so a single
climatology would also have worked.

**Lunar M2 is left in.** The DAC removes only solar air tides, so matching the producer means
leaving it, and it is not a function of local solar time so this model could not represent it.

**A granule MERRA2 cannot reach fails rather than falling back.** Three triggers: the annual
SLP file does not cover the granule's times, the year's ancillary is missing, or the
ancillary's recorded source size does not match the file on disk. All three raise
`PretransformationError`, which `transform` turns into `success_b=False` so `need_to_update`
retries the granule on a later run.

## Considered options

- **Keep `inv_bar_cor` and correct the step.** Rejected: it would need a per-mission offset
  calibrated from the data, which bakes a fitted constant into a geophysical correction, and
  it does nothing for the high-latitude collections that lack the field entirely.
- **A 24-hour mean of the pressure field.** A boxcar nulls S1-S4 exactly, and it does remove
  the GMSL alias. Rejected because it also destroys genuine sub-daily synoptic variability,
  worst exactly where the new collections live: rms against `inv_bar_cor` degrades from 12.28
  to 19.71 mm in 90S-60S and 9.14 to 14.21 mm in 45N-60N, while improving the tropics. Ray
  (2025, section 5.3.2) rejected the same recipe from the other direction, noting a simple IB
  is a poor representation of oceanic variability at periods shorter than 20 days, most
  apparent at higher latitudes. Removing only the tide keeps the synoptic signal: the filtered
  IB improves all seven bands and holds the instantaneous IB's high-latitude agreement to
  within 0.03 mm.
- **An instantaneous IB from raw MERRA2.** Rejected: it carries the full air tide, which is
  the 7 mm 59-day GMSL alias. Its alias amplitude is 7.15 mm against the reference's 1.20 mm,
  with 95% of its difference from the reference in the 50-70 day band.
- **Compute everything per granule.** Rejected: fitting the air tide needs one pass over a
  3.7 GB annual file. Split into an offline builder (per year) and a runtime sampler (per
  granule, ~26 hourly records, 11 MB).
- **Harvest native MERRA2 and interpolate to llc90 in-pipeline.** Rejected as scope: it
  re-derives a field that already exists as `SLP_merra2tollc90_<YYYY>` binaries.

## Consequences

- Measured against `inv_bar_cor` over 2020-01-01 to 2026-08-01 (2,383 granules, 128 million
  flagged-good samples, 218 cycles), the filtered IB cuts global per-sample std 19% (10.01 to
  8.09 mm), improves all seven latitude bands, and drops the GMSL alias amplitude from 7.15 to
  1.09 mm against the reference's own 1.20 mm.
- `MERRA2_SLP_DIR` and `MERRA2_IB_ANCILLARY_DIR` are new required settings for any dataset
  using this correction, and the ancillary has to be built before the first transform. About
  25 MB per year, against the 125 GB of SLP it serves.
- **Not validated poleward of 66.15 degrees.** The reference-mission file stops there, and the
  new collections carry no `inv_bar_cor` to check against at any latitude. Two things bound
  the risk rather than removing it: the air tide poleward of 66 degrees is only about 1.4 mm,
  and the filtered IB sits within 0.03 mm of the unfiltered one in 90S-60S, so the filter is
  doing very little there.
- **About 0.4 mm of tide-model inconsistency remains, and is not new.** The V6.1 ocean tide
  model is GOT5.6D, whose `D` marks the unadjusted solution, kept so the air tide leaked into
  the DAC cancels against it; Ray (2025, section 6) says it should be used only when the
  present-day DAC is applied. Replacing `dac` with any IB leaves that uncancelled, bounded at
  +0.042 of the air tide by the `dac - inv_bar_cor` measurement. This applied equally to the
  previous `inv_bar_cor` path.
- **Two llc90 grid vintages disagree on the wet mask.** ECCO-GRID.nc marks 60,646 wet cells
  and the MITgcm binaries 60,570, differing on 252 cells between 80S and 62S. That is 0.38 Pa
  of reference pressure, a uniform 0.041 mm of IB, with no spatial structure possible since
  `P_ref` is one scalar per hour. The builder accepts either and records the wet-cell count
  and total ocean area so a vintage change is visible.
- `t_version` for `NASA_SSH_REF_ALONGTRACK_V11` goes to 2.0, so all of it retransforms.
- `PretransformationError` changes the pre-transformation contract: previously every exception
  was logged and swallowed. That default is kept for QC maskers (a failed mask leaves data
  unmasked, which is conservative) and overridden for applied corrections.

## References

- `explore/MERRA2_IB_AIR_TIDE.md` — the measurements, the alternatives, and the figures
- `explore/GMSL_S2_ALIAS_NOTE.md` — how a 12-hour tide becomes a 59-day GMSL signal
- `explore/ib_mission_step.py` — reproduces the cycle-1088 step, including the MERRA2-free test
- Carrere, L. and Lyard, F. et al. (2016), on the DAC and its forcing
- Ray, R. (2025), NASA TM-20250002085, sections 5.3 and 6, on GOT5.6D and daily-mean IB
