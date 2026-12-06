# Round 18 pre-registration (sub-tenth, Rossmann): state weather rebuilt from official DWD station data

Written 2026-12-05 03:55 IST, before any R18w model was fitted or scored.

## Status when this was written

- `data/dwd_state_weather.csv` is built (505 DWD stations, 13 states, 2013-01-01..2015-09-17, no missing state-day).
- The weather join code (`code/wx18.py`) and its self-test passed (`logs/selftest18.log`, `results/selftest18.json`):
  - fed the OLD weather table, the same join reproduces the cached round-3 weather columns exactly (float32, NaN
    included) on 6 cached blocks (254,352 rows) - so only the table changes, not the mechanics;
  - the DWD columns have no missing value on those rows, are in range, and read only (Store, Date) (poison test).
- The scorer (`code/score18.py`) was checked: scoring the saved R17 members against the round-12 blend reproduces
  r17 exactly (LH window mean +0.001768, t_win 4.06, the same per-window gains and subset gains), and R17 against R17
  gives exactly 0 (`logs/scorer_check18.log`).
- No R18w prediction exists. The only data looked at are weather-vs-weather comparisons (below), never sales.

**How much a PASS means.** The six windows have been used 25-35 times. R17 itself was selected on them. A PASS is an
in-sample result on a weather arm that targets data-quality bugs, not an independent test. The private leaderboard is the
real test.

## Data-quality findings (weather vs weather; no sales involved)

Official DWD daily climate data (`observations_germany/climate/daily/kl/historical`, public). Per state and day, the mean
over all stations of that state with a valid value that day (505 stations; 55-120 per large state, 2-6 in HH/HB/BE).
States with no Rossmann store (Brandenburg, Mecklenburg-Vorpommern, Saarland) were not downloaded.

Comparison with the current `weather.csv` (one airport per state), state-day, 2013-01-01..2015-09-17:

| Variable | Pearson r, all 12 store states | per state |
|---|---|---|
| max temperature (TXK) | 0.990 | 0.982-0.998 |
| mean temperature (TMK) | 0.986 | 0.981-0.995 |
| min temperature (TNK) | 0.970 | 0.960-0.991 |
| humidity (UPM) | 0.927 | 0.872-0.985 |
| max wind (FX gust x 3.6; the best of FX / FM) | 0.807 | 0.79-0.93 |
| cloud (NM) | 0.646 | 0.32-0.87 (RP lowest) |
| precipitation (RSK) | 0.591 | 0.445-0.795 |

- **Bayern precipitation.** weather.csv: 0 on 990 of 990 days (a bug). DWD: mean 2.27 mm/day, 868 of 990 days above 0,
  annual totals 904 mm (2013) and 804 mm (2014).
- **Schleswig-Holstein.** weather.csv precipitation is 0 on all 315 days 2013-01-01..2013-11-11 (a bug) and its Rain flag
  is 0.35 there against 0.68 afterwards. DWD mean 2.04 mm/day in that span.
- **MV** is an exact copy of SH in weather.csv (Events, temperature); it has no stores, so it does not matter.
- **Precipitation r is only 0.45-0.80 elsewhere**: a single airport rain gauge and a state-wide station mean disagree on
  where it rained. That is the main thing a state table can change.
- **HB,NI.** The pipeline maps the store group `HB,NI` to the weather state `Niedersachsen`; the table keeps that: it
  is the mean over Niedersachsen's 58 stations (Bremen's 2 stations are a separate row, as in weather.csv, unused).

## Data, windows, row sets

Unchanged from round 17 (`../subtenth_r17/PREREG.md`, itself r16's): the round-3 cutoff copy of train.csv, six 48-day
windows from origins 2014-06-13, **2014-07-31**, 2014-09-17, 2015-01-20, 2015-03-09, 2015-04-26; clean rows
(29,539 / 27,680 / 26,785 / 29,972 / 33,559 / 32,930), near-closure rows (545 pooled), all-store rows. Weather is
realised (hindsight), as in every round since round 2; the DWD table is realised weather too.

## Baseline (fixed): R17

The R17 blend: `expm1(0.7 * mean log1p(R17 LGB, seeds 1-6) + 0.3 * mean log1p(six nets))` on the same six windows.
Its six LightGBM members are `../subtenth_r17/preds/predictions/*_r17_seed{1..6}.csv.gz`, the nets are the round-12
baseline's (already x0.985). Against the round-12 blend it gains +0.001768 (LH).

## Arm R18w (one arm, no variants)

R17's model with the weather columns recomputed from the DWD table, everything else identical (rows, origins 0/16/32,
1/y^2 weights, parameters: lr 0.025, 255 leaves, min_child_samples 160, subsample 0.85, colsample 0.15, lambda 24.1,
1,000 trees, deterministic, seeds 1-6, `StateCode` categorical). Total 148 features = R17's 146 + 2 new.

| Column | Source | Status |
|---|---|---|
| `Max_TemperatureC` | TXK | replaced in place |
| `Mean_TemperatureC` | TMK | replaced in place |
| `Min_TemperatureC` | TNK | replaced in place |
| `Mean_Humidity` | UPM | replaced in place |
| `Max_Wind_SpeedKm_h` | FX x 3.6 (max gust, m/s to km/h) | replaced in place |
| `Precipitationmm` | RSK (state mean, mm) | replaced in place |
| `CloudCover` | NM (eighths, 0-8, as before) | replaced in place |
| `Weather_Rain` | 1 if the share of the state's stations with RSK >= 1 mm is >= 0.25 | replaced in place |
| `Sunshine_Hours` | SDK | new, appended |
| `Rain_Share` | share of the state's stations with RSK >= 1 mm | new, appended |
| `Weather_Snow`, `Weather_Fog`, `Weather_Thunderstorm`, `Weather_Hail` | weather.csv Events | unchanged (no comparable DWD-kl variable) |

- Per-state-day means use whatever stations have a valid value that day; no gap filling. A state-day with no station
  would be NaN (none occurs).
- All columns are pure functions of (Store, Date) through the state mapping. The 0.25 threshold for `Weather_Rain` and the
  FX choice were fixed from weather-vs-weather checks only (rain-day base rate and correlation with the old column).
- Column positions of the 12 old weather columns are unchanged; the two new columns come last (after the 4
  refurbishment counters). LightGBM column sampling therefore differs from R17's for the same seed; that is part of the
  null noise (below).

## Statistics (as in r17)

Gain on a window = baseline (R17) RMSPE - arm RMSPE on clean rows (positive = better). The decision uses the
**level-held (LH)** version: the arm's blended prediction x exp(c_w), c_w = mean log(R17 blend) - mean log(arm) over the
window's clean rows; the same c_w applies to that window's all-store and near-closure rows.
- W = mean of the six window gains; SD = their sample SD (ddof = 1); t_win = W / (SD / sqrt 6).
- **Reseed null:** r16's `reseed` arm (round-12 model, LightGBM seeds 7-12) against the round-12 blend, scored by the same
  code. LH null: mean -0.000173, SD 0.000266; |m0| + 2 s0 = 0.000704. (raw: -0.000162, 0.000212, 0.000586.)
  It is an imperfect null here (round-12 model, not R17), reported as is; no R17 reseed is run unless the result is marginal.

## Decision rule (LH; all five must hold)

1. W > 0 and t_win > 2.
2. W >= |m0| + 2 s0 = 0.000704 ("2x the null's window-level SD" read literally, as in r17). The SD/sqrt(6) version
   (0.000390) is reported as a diagnostic only.
3. The 2014-07-31 window is not worse: its LH clean gain >= 0.
4. All-store guard: mean per-window all-store gain >= -0.0005.
5. Near-closure guard: pooled near-closure gain (545 rows) >= -0.0005.

PASS = 1-5 all hold. A FAIL is a valid result and stops the round (no final retrain).

**Reported, never deciding:** the raw version of every check; the store x ISO-week bootstrap t (known miscalibrated for
retrained arms); windows improved; LightGBM-alone clean RMSPE; the R18w-vs-round-12-blend numbers (continuity with r17);
pooled clean gains per state group (NW, BY, SH, HE, BW, RP, HH, HB,NI), with the reseed null's gain on the same rows; the
r17 subsets (BTS, payday, first business day) as in r17. The Bayern and SH-2013 fixes are expected to act on the BY rows
and the SH rows of the early windows; that expectation is not a decision rule.

## If R18w PASSES: full-data version (candidate W, no post-hoc calendar fix), in `final/`

1. Start from R17's full-data matrix (round-12 `fit_inputs.pkl.gz` + `final/prepared/r17_extra.pkl.gz`, read only,
   hash-checked); overwrite the 8 weather columns from the DWD table for the 1,989,705 training rows and the 41,088 test
   rows (by Store, Date) and append the 2 new columns. Training to 2015-07-31.
2. Fit seeds 1-6 with R17's parameters.
3. Blend `expm1(0.7 * mean log1p(6 R18w LGB) + 0.3 * mean log1p(6 final7 nets))` on open rows, 0 on closed rows;
   write `final/candidate_W_no_calfix.csv` (Id, Sales; 41,088 rows; Id order = test.csv). The post-hoc back-to-school fix is
   NOT applied.
4. Sanity (report only): mean log level and per-date level vs `../subtenth_r17/final/candidate_B.csv`.

## Compute

At most 16 threads of my own (2 processes x 8). No GPU. Nothing is submitted to Kaggle. Nothing under `rossmann_v2/` is
modified. No git push.

## Appendix (entries added after scoring; nothing above changes)

- 2026-12-05 04:35 IST (R18w scored). The fits ran 03:55-04:30: 36 members, 2 processes x 8 threads, 71-133 s each.
  Scored with `code/score18.py r18w --base r17` (`results/score18_r18w_vsr17.json`, `logs/score_r18w_vs_r17.log`).
  **Primary rule (LH): FAIL. Checks 1, 2 and 5 fail; 3 and 4 pass.**
  - **LH, R18w vs the R17 blend:** window mean clean gain +0.00016, SD 0.00058, t_win 0.69 (needs > 2); threshold
    0.000704 (diagnostic SE-threshold 0.000390: also missed). Windows: -0.00022 (2014-06-13) / +0.00006 (2014-07-31) /
    +0.00049 (2014-09-17) / +0.00003 (2015-01-20) / +0.00113 (2015-03-09) / -0.00051 (2015-04-26); 4 of 6 positive.
    All-store +0.00006 (passes). Near-closure pooled -0.00459 on 545 rows (R17 baseline RMSPE 0.4672, arm 0.4718):
    fails the -0.0005 guard (these rows are very noisy; the bootstrap does not decide).
  - **Raw:** window mean +0.00029, t_win 0.85, 3 of 6 positive; same three checks fail.
  - **Continuity view, R18w vs the round-12 blend (LH):** +0.00194, t_win 4.55 (R17 itself: +0.00177), i.e. the
    weather change adds +0.00016 on top of R17, which is inside the null's noise (null SD 0.00027).
  - **LightGBM alone** (clean RMSPE mean, no nets): R17 0.098418, R18w 0.098199 (-0.00022; better in 3 of 6 windows, with
    2015-03-09 -0.0023 and 2014-06-13 +0.0008 / 2015-04-26 +0.0006 worse). The nets (30% of the blend, fed no weather)
    dilute it.
  - **Subsets (LH, pooled clean, vs R17):** BTS (Assortment c) -0.00146, SH BTS -0.00433, non-c BTS +0.00008, payday
    -0.00061, first business day +0.00220.
  - **State groups (LH, pooled clean gain vs R17; reseed-null gain vs round-12 in brackets):** NW -0.00002 [-0.00012], BY
    +0.00093 [-0.00024], SH +0.00000 [-0.00040], HE +0.00021 [-0.00019], BW +0.00039 [-0.00017], RP +0.00013 [-0.00012],
    HH -0.00025 [+0.00006], HB,NI +0.00026 [-0.00029]. BY has clean rows in only 4 of the 6 windows (none in the two
    summer ones); its per-window gains are -0.0007 / +0.0022 / +0.0017 / -0.0005 (2014-06-13, 2015-01-20, 2015-03-09,
    2015-04-26). The Bayern/SH precipitation fix therefore shows at most a small BY effect, not a reliable one.
- The pre-registered consequence of a FAIL applies: no final retrain and no candidate file. The instruction to also write
  `candidate_W.csv` (back-to-school fix on top, `--lbd 1.0`) was conditional on a PASS and is therefore moot. Nothing was
  submitted. `final/final18.py` (prepare / fit / blend incl. calfix / sanity) exists and its `prepare` step ran (the old
  weather table, joined by the same code, reproduces the round-12 final matrix's weather columns exactly for all
  1,989,705 training rows and 41,088 test rows; the DWD columns have no missing value); no model was fitted on it.
