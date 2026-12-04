# Round 17 pre-registration (sub-tenth, Rossmann): calendar signals inside LightGBM

Written 2026-12-05 02:38 IST, before any R17 model was fitted.

## Status when this was written

- The R17 feature code (`code/cal17.py`) and its self-tests and poison tests passed (`logs/selftest17.log`,
  `results/selftest17.json`).
- r16's refurbishment self-test passed again.
- The scorer (`code/score17.py`) was checked by scoring r16's reseed null against itself
  (`results/score17_reseed_scorercheck.json`). It reproduces r16 exactly: LH -0.00017, window t -1.60, near -0.00195,
  all-store -0.00034.
- That check also showed the **baseline's and the null's** errors on the back-to-school (BTS) and payday row sets
  defined below. No R17 model exists yet and no R17 prediction has been seen.

**How much a PASS means.** All six windows have been used 23-32 times before. Both calendar signals were *found*
on these same windows:
- **Back-to-school (BTS):** the forensics compared the baseline's errors on 2014-07-31 with 2013-14 actuals.
- **Payday:** the last-business-day effect was found as a leave-one-window-out (LOWO) factor over all six windows.

Earlier tests of related features:
- **Summer:** a close relative was tested in rounds 3-4 (`holiday` arm: days to the summer start and end, ±60, and
  InSummerHoliday). On LightGBM alone it gained +0.0023 on 2014-07-31 and about 0 elsewhere, and failed its gate.
- **Refurbishment:** the counters (R16b) were scored in r16. Clean LH gain +0.00003, near-closure +0.071; they failed
  the primary rule and passed the closure criterion.

So a PASS here is in-sample confirmation of known signals, not an independent test. The private leaderboard
(Submission B) is the real test.

## Data, windows, row sets, baseline

Everything is unchanged from round 16 (`../subtenth_r16/PREREG.md`):
- the round-3 cutoff copy of train.csv;
- realised weather;
- six 48-day windows from these origins: 2014-06-13, **2014-07-31**, 2014-09-17, 2015-01-20, 2015-03-09, 2015-04-26.

**Row sets:**

| Row set | Rows per window | Pooled |
|---|---|---|
| Clean | 29,539 / 27,680 / 26,785 / 29,972 / 33,559 / 32,930 | |
| Near-closure | | 545 |
| All-store | all scored rows | |

**Baseline:** the round-12 final blend. Six `winner` LightGBM members plus six `nn` networks (already ×0.985), a
0.7/0.3 log blend. Clean mean RMSPE 0.097250.

## Arm R17 (one arm, no variants)

Round-12 `winner` LightGBM: 135 features, same training rows (48-day blocks from origins offset 0/16/32 days before
each window), same 1/y² weights. Parameters:
- learning rate 0.025, 255 leaves, min_child_samples 160;
- subsample 0.85, colsample 0.15, lambda 24.1;
- 1,000 trees, deterministic, 24 threads;
- seeds 1-6.

It has these changes:

**(d) IsPromo2Month fix.** `scripts/features.py` looks for "Sep", but store.csv writes "Sept". So September is never a
Promo2 month for the 106 "Mar,Jun,Sept,Dec" stores. The column is recomputed with "Sept"; the definition is
otherwise unchanged. Verified: only September rows of those stores change (1,025 rows in block 2014-09-17).

**(a) Summer school holidays.** Per state and year, from `external/summer_holidays.csv`, which is published in
advance. It is the file rounds 3-4 used, and it agrees with the KMK dates except Berlin's start, which is one day
later. Weekends are inside the span, so the flag does not reset at weekends.
- `R17_InSummer` = 1 if Start ≤ Date ≤ End (same calendar year).
- `R17_DaysSinceSummerEnd` = Date - End if 0..21, 22 if later in that year, missing before End.
- `R17_DaysToSummerEnd` = End - Date if 0..21, 22 if earlier in that year, missing after End.
- `R17_DaysSinceSummerStart` = Date - Start, clipped to -22..22.

Interaction with Assortment is left to the trees; there are no explicit interaction columns.

**(b) Payday.** A business day is Monday-Friday and not a German national public holiday: New Year, Good Friday,
Easter Monday, 1 May, Ascension, Whit Monday, 3 Oct, 25-26 Dec. This list equals the forensics list.
- `R17_IsLastBizDay`
- `R17_BizDaysToMonthEnd` = business days after Date in the same month (every calendar day)
- `R17_IsFirstBizDay`

**(c) Refurbishment counters.** r16's four counters, unchanged, from r16's `extra16` tables:
- `Refurb_DaysSince`, `Refurb_DaysUntil` (capped at 15);
- `Refurb_LenPrev`, `Refurb_LenNext`.

They read Open only, and only up to origin + 48.

In total, 146 features: the 135 (IsPromo2Month replaced in place), then the 7 calendar columns, then the 4 counters.

**What the features read.**
- (a), (b) and (d) are pure functions of Store, Date and fixed calendars.
- Poison test: on 5 origins, the features are unchanged when Sales, Customers, Open, Promo, SchoolHoliday,
  StateHoliday and DayOfWeek after the origin are replaced. The features computed from Store and Date alone are
  identical too.
- The synthetic value checks (SH and BY end and start days, 12 known last business days, 5 first business days, the
  Promo2 row count) passed.

## Statistics

The **gain** on a window is baseline RMSPE minus arm RMSPE on clean rows (positive = better). The decision uses the
**level-held (LH)** version: the blended arm prediction × exp(c_w), with c_w = mean log(baseline) - mean log(arm) over
the window's clean rows. The same c_w is applied to that window's all-store, near-closure and subset rows.

**Window level.**
- W = the mean of the six window gains.
- SD = their sample SD (ddof = 1).
- t_win = W / (SD / √6).

**Reseed null.** r16's `reseed` arm: the unchanged round-12 model with LightGBM seeds 7-12, already saved in r16
`preds/`. It is scored by the same code against the same baseline.

| Null statistic | LH | raw |
|---|---|---|
| mean | -0.000173 | -0.000162 |
| SD | 0.000266 | 0.000212 |
| |m0| + 2·s0 | 0.000704 | 0.000586 |

## Decision rule (LH; all five must hold)

1. W > 0 and t_win > 2.
2. W ≥ |m0| + 2·s0 (LH: W ≥ 0.000704).
   - "2× its window-level SD" is read literally as the SD of the null's six window gains, not SD/√6.
   - The SD/√6 version (LH threshold 0.000390) is reported as a diagnostic only.
3. The 2014-07-31 window improves: its LH clean gain > 0.
4. All-store guard: the mean per-window all-store gain ≥ -0.0005.
5. Near-closure guard: the pooled near-closure gain (545 rows) ≥ -0.0005.

PASS = 1-5 all hold. A FAIL is a valid result and stops the round (no final retrain).

**Reported, never deciding:**
- the raw version of every check;
- r16's store×ISO-week bootstrap t, which is known to be miscalibrated for retrained arms;
- the number of windows improved;
- the LightGBM-alone clean RMSPE;
- these row subsets, per window and pooled, each with the reseed null's gain on the same rows beside it:

| Subset | Definition | Clean rows |
|---|---|---|
| BTS | Assortment-c stores, Date - End of the state's summer in -1..12 | 4,326 (4,020 in 2014-07-31, 306 in 2014-09-17) |
| BTS, SH only | as above, Schleswig-Holstein stores | 1,240 |
| BTS, non-c | same dates, other assortments | |
| Payday | last business day | 7,816 |
| First business day | first business day of the month | |

The BTS and payday subsets are also reported on all rows (not only clean rows). The reseed null alone moves payday
rows by -0.0014 (LH), so subset gains of that size are within the noise.

## If R17 PASSES: final retrain (Submission B candidate), in `final/`

1. **Prepare.** Start from round 12's full-data fit matrix:
   - source: `rossmann_v2/final12_20261130/prepared/fit_inputs.pkl.gz`, read only, checked against its manifest hash;
   - it was built from train_full.csv to 2015-07-31 and the FULL weather.csv (sha256 equal to the files in
     `data/rossmann/`);
   - 1,989,705 rows, 135 columns.

   Then add the R17 columns:
   - Date = Year/Month/Day; origin = Date - Horizon.
   - IsPromo2Month is fixed, and the 7 calendar columns are added.
   - The refurbishment counters come from `refurb16.build` on train_full + test.csv, with test Open NaN → 1, for each
     training origin and for 2015-07-31.

   Poison check: changing test-period Sales/Customers/Open beyond 2015-09-17 changes nothing.
2. **Fit.** Seeds 1-6, the same parameters as above, 24 threads, ≤ 2 processes.
3. **Blend.** `expm1(0.7 * mean log1p(6 R17 LGB) + 0.3 * mean log1p(6 final7 nets))` on open rows, 0 on closed rows.
   The nets are unchanged, with 0.985 already inside them. Write `final/candidate_B.csv` (Id, Sales; 41,088 rows).
4. **Calendar-fix variant.** Write `final/candidate_B_plus_calfix.csv`: `forensics/apply_calendar_fix.py` on
   candidate_B with its defaults except `--lbd 1.0`.
   - The payday factor is not re-applied, because payday is now in the model.
   - The BTS part is self-calibrating against the prediction's own pattern, so it shrinks if the model already
     captures BTS.
   - This is a labelled alternative, not the primary candidate.
5. **Sanity checks (report only; nothing is tuned on them):**
   - the mean log level over open rows vs the 0.09983 rebuild (`runs/final12_rebuild/rebuilt_0.09983.csv` if present);
   - the per-date level difference;
   - SH × Assortment-c back-to-school day pattern in the test predictions vs the 2013-14 actual pattern (forensics
     `bts_test.py` method);
   - the payday-day (Mon 31 Aug 2015) ratio vs 0.09983.

   No rescaling is applied to candidate_B.

## Compute

Shared server. At most 48 threads of my own (2 fit processes × 24). No GPU. Nothing is submitted to Kaggle. Nothing
under `rossmann_v2/` is modified (caches and the fit matrix are read only). No git push.

## Appendix (entries added after scoring; nothing above changes)
- 2026-12-05 03:05 (R17 scored). The fits ran 02:38-03:05: 36 members, 24 threads × 2 processes. Scored with
  `code/score17.py r17` (`results/score17_r17.json`, `logs/score_r17.log`). **Primary rule (LH): PASS on all five
  checks.**
  - **LH:**
    - window mean clean gain +0.00177, SD 0.00107, t_win 4.06; all six windows improve
      (+0.00177 / +0.00343 / +0.00083 / +0.00263 / +0.00090 / +0.00104);
    - null threshold 0.00070;
    - all-store +0.00214; near-closure +0.0737 (545 rows).
  - **Raw:** +0.00161, t_win 2.85, 5 of 6 windows (2015-03-09 is -0.00034); all checks hold.
  - **Row subsets (LH, pooled clean rows; reseed-null gain on the same rows in brackets):**
    - BTS +0.0117 [+0.0002] (2014-07-31: +0.0124);
    - SH BTS +0.0188 [+0.0001];
    - non-c BTS +0.0042;
    - payday +0.0159 [-0.0014], positive in all six windows;
    - first business day +0.0008.
- 2026-12-05 03:08. DIAGNOSTIC, not pre-registered, cannot change anything: `code/diag17.py`, an exact additive
  decomposition of each window's LH clean gain by row group. Of the mean +0.00177:
  - payday rows +0.00091; the model raises them by 3.7% in log terms relative to the baseline;
  - BTS Assortment-c rows +0.00024 (all of it +0.00145 in 2014-07-31);
  - remaining rows +0.00041; the null's remaining-row contribution ranges -0.0005..+0.0003 across windows;
  - summer-start zone +0.00005; Sept Promo2 rows +0.00001; others about 0.
- 2026-12-05 03:06. Final prepare done (`final/prepared/prepare17_manifest.json`).
  - IsPromo2Month changed on 15,192 training rows and 1,547 test rows.
  - The test has 8,997 rows 0-12 days after a summer end and 856 payday rows (Mon 31 Aug).
  - Poison checks passed.
  - The refurbishment counters for the shared origin 2015-04-26 are identical to the validation `extra16` table.
- 2026-12-05 03:12. Final retrain done: six seeds, 80-103 s each, 24 threads × 2 processes.
  - Blend written as `final/candidate_B.csv`: 41,088 rows, closed rows 0, Id order equal to test.csv.
    sha256 4f716320c4356fe99abc8a6bf78d6d928bc95899de5f908df1cc03804a889c7f.
  - Variant written as `final/candidate_B_plus_calfix.csv`: apply_calendar_fix.py with `--lbd 1.0`.
    sha256 158bd17d14dcf5fedd0dd0b5c81460dd4145b20e962e48e36999414836c930aa.
  - Not submitted.
  - The R17 columns take 0.96% of the total split gain; 0.47% is R17_BizDaysToMonthEnd.
- 2026-12-05 03:13. Sanity checks (`final/sanity17.txt`):
  - **Level.** Mean log(B / 0.09983 rebuild) over the 35,104 open rows is -0.00074 (sd 0.013). By date: -0.02 to
    +0.018; Mon 31 Aug is +0.018.
  - **Back-to-school (BTS).** In the test, B raises SH Assortment-c days 1-5 after the summer end only a little.
    Measured as mean dev: 3.2 → 4.3 points, against 25.1 (2013 actual) and 16.0 (2014 actual). The calfix variant
    brings it to 14.7.
  - **Payday.** Chain level on Mon 31 Aug: 8.5 (0.09983) → 10.0 (B). Submission A has 17.2.
- DIAGNOSTICS, not pre-registered, cannot change anything:
  - **(i) The post-hoc BTS correction still adds on top of R17** (`code/diag17_calfix.py`, A's method, built from
    the previous year only).
    - 2014-07-31: baseline +0.00309; R17 raw +0.00209; R17 LH +0.00206.
    - 2014-06-13 and 2014-09-17: about 0.
    - So the in-model summer features capture only part of BTS.
  - **(ii) A leave-one-window-out payday factor on top of R17 is about 1.03** and gains +0.00023 (5 of 6 windows).
    On the baseline it is 1.065-1.075 and gains +0.00099. R17 still under-predicts every last business day
    (-1% to -12% mean log error, against -4% to -15% for the baseline).
  - It was not re-applied, as instructed.
