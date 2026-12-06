# Round 19 pre-registration (sub-tenth, Rossmann): back-to-school (BTS) inside LightGBM

Written 2026-12-05 04:20 IST (committed 04:20:05; the first fit started 04:20:11), after the feature code and its poison tests passed and **before any R19 model was
fitted or any R19 prediction was seen**.

## Why this round, and how much a PASS can mean

- Kaggle private so far: original 0.09983; R17 alone 0.09866; B = R17 + post-hoc calendar fix (`--lbd 1.0`) 0.09719.
- R17's in-model summer features capture only about one tenth of the BTS spike (test SH × Assortment-c days 1-5 after
  the summer end: 4.3 points predicted vs 25.1 / 16.0 actual in 2013 / 2014; `subtenth_r17/final/sanity17.txt`).
- Forensics round 2 (`runs/forensics2/`) located the spike in Assortment c, about 4× larger in Schleswig-Holstein (SH)
  than in other states, with store amplitudes in SH-c correlated 0.743 from 2013 to 2014. R17 cannot isolate it:
  `min_child_samples` 160 is larger than the ~101 SH-c rows per offset and summer, and `colsample_bytree` 0.15 rarely
  samples offset × assortment × state together.

**Selection risk, stated plainly.** The BTS hypothesis, the offset range (-7..14), the grouping (SH/rest ×
Assortment), the 0.75 shrink, the 0.8 store weight and the post-hoc v2 layer were all chosen by looking at the same
validation windows (chiefly 2014-07-31) and the 2013/2014 actuals. **2014-07-31 is the only validation window with
summer school starts** (2014-09-17 only has a short tail: BW, HB/NI, HE, RP at offsets 3..14, 760 c rows). So nothing
below is an independent test of BTS. What the validation can honestly show is:

- (a) R19 does not hurt the five windows without school starts (window-level guard);
- (b) on 2014-07-31 the BTS-zone rows improve against R17;
- (c) the comparisons that matter for the submission: **R19 + post-hoc v2 vs R17 + post-hoc v2**, and **R19 alone vs
  R17 + post-hoc v2**, on 2014-07-31 clean rows.

The private leaderboard is the real test.

## Data, windows, rows (unchanged from R17)

- Round-3 cutoff copy of train.csv (to 2015-06-13), realised weather, six 48-day windows from origins 2014-06-13,
  **2014-07-31**, 2014-09-17, 2015-01-20, 2015-03-09, 2015-04-26.
- R17's training rows (48-day blocks from origins offset 0/16/32 days), 1/y² weights, scored rows, clean / all-store /
  near-closure row sets (r16 `frames16.pkl`).

## Reference

**R17 blend** = `expm1(0.7 × mean log1p(6 R17 LGB) + 0.3 × mean log1p(6 round-7 nets))` per window, from
`subtenth_r17/preds` (the R17 that became Submission B). All gains below are R17 RMSPE minus arm RMSPE (positive = arm
better). The arm blend uses the same nets and weights.

## Arms (features fixed in `code/bts19.py`, fits in `code/fit19.py`)

R17's 146 features, plus 8 new columns = 154 features. Parameters are R17's, unchanged: learning rate 0.025,
255 leaves, min_child_samples 160, subsample 0.85, colsample 0.15, lambda 24.1, 1,000 trees, deterministic,
seeds 1-6.

- **R19**: exactly that.
- **R19b**: identical except `min_child_samples = 80` (fixed now; no other value will be tried), so leaves can isolate
  SH-c.

### New columns

`dev` = log Sales − median log Sales of the same store × weekday × Promo over 1 Jul - 30 Sep of that year − the chain
mean of that residual on that date. Open days, Sales > 0, Monday-Saturday, all stores.
Groups (`Grp`) = SH vs rest × Assortment.

| Column | Definition |
|---|---|
| `FSD_Off` (F1) | Date − KMK first school day of the store's state in that calendar year (`runs/scout/...kmk_2013_2015.csv`; NI's dates for "HB,NI"), clipped to -14..28. |
| `BTS_GroupDev` (F2) | 0 outside FSD_Off -7..14. Inside: mean `dev` of the store's Grp at the same FSD_Off, pooled over the rows of earlier summers (years < row year) that are complete (30 Sep) before the forecast origin. Training rows with no earlier summer (all of 2013) use the same-year Grp mean leaving the store out (LOSO). Cells with < 10 history rows give 0. |
| `BTS_StoreAmp` (F3) | Inside -7..14 only (missing elsewhere): the store's mean `dev` over FSD_Off 0..4 in its latest earlier complete summer with ≥ 3 such rows, minus the mean of that amplitude over its Grp in the same summer. Missing when there is none (all 2013 rows). BY in 2015 falls back to 2013 because every BY store is missing Jul-Dec 2014. |
| `BTS_Expected` (F4) | Assortment-c rows inside -7..14: 0.75 × (F2 + clip(0.8 × F3 × F2 / A, -1, 1)), where A = mean of the store's F2 profile over offsets 0..4. The store term is 0 when F3 is missing or \|A\| < 0.02. All other rows: 0. |
| `FSD_Off_c` | FSD_Off for Assortment-c stores, missing otherwise. |
| `OpenOnStateHoliday_prevNormal` | Rows open on a date with StateHoliday ≠ 0 (missing elsewhere): mean over the store's last ≤ 3 earlier open-on-state-holiday days **before the row's origin** of (log Sales − median log Sales of its open non-holiday same-weekday days in the 56 days before). Aimed at the 26 BY stores open on Sat 15 Aug 2015, which R17 predicts 16% low although they looked normal on 15 Aug 2013. |
| `ClosedRunBefore` / `ClosedRunAfter` | Length of the closed (Open = 0) run that ends the day before / starts the day after the row; read from the Open schedule only up to origin + 48; missing calendar days end a run; capped at 14. |

**Choices beyond the brief, fixed here:** history and amplitudes use all stores (the forensics layer uses test
stores only); F3 is limited to the -7..14 zone; the store term uses forensics' ±1 clip and is applied to all c stores
(as briefed), with the |A| < 0.02 guard; F2's cell minimum is 10 rows.

**Known design risk (reported, not fixed):** for the 2014-07-31 window, every training row in the zone is from 2013
and gets the LOSO same-year F2, which contains that day's real group signal; validation rows get the previous year's
profile. LightGBM may therefore learn to trust F2/F4 more than a prior-year profile deserves (2013's SH-c spike was
larger than 2014's).

**Leakage checks passed** (`logs/selftest19.log`, `results/selftest19.json`):

- Synthetic values: FSD offsets for SH, NI and BY; the brute-force 2013 SH-c offset-0 group mean (0.371); the LOSO value
  (0.372); and F3 for one SH-c store.
- Per window, all 8 columns are identical for every training and held-out row when Sales and Customers on/after the
  origin are replaced and Open after origin + 48 is flipped.
- The BTS columns are also unchanged when every sale after the last complete summer (from 1 Oct) is replaced.
- The schedule columns of the latest training block are unchanged when sales from that block's own origin onward are
  replaced.

Exposure: 2014-07-31 has 16,228 held-out zone rows (7,781 Assortment c); 2014-09-17 has 1,555 (760 c); the other
windows have none. The training rows in the zone number 63,711 for the 2014 windows and 117,060 for the 2015 windows.

## Statistics

Same machinery as R17 (`subtenth_r17/code/score17.py`), with the R17 blend as the reference.

- **LH (level-held):** arm × exp(c_w), with c_w = mean log(R17) − mean log(arm) over the window's clean rows.
- **raw:** the arm unchanged.
- **Window-level:** W = mean of the six clean gains, SD (ddof 1), t_win = W / (SD / √6).
- **Reseed null:** r16's `reseed` arm (round-12 winner with seeds 7-12) against the round-12 baseline, scored by the
  same code. R17's numbers: LH mean -0.000173, SD 0.000266, |m0| + 2·s0 = 0.000704. The null's gain on each row subset
  is reported beside the arm's.
- **Post-hoc v2 layer (validation version):** `forensics2/bts_common.py` `correction()` with forensics2's BEST settings
  (FSD -7..14, SH/rest × Assortment, shrink 0.75, c only, SH-c store term 0.8). History = complete summers before the
  origin (2013 for the 2014 windows). It is computed against the prediction it is applied to, and it changes nothing
  outside the zone.

## Decision rule (per arm; all must hold for the arm to QUALIFY)

| Check | Rule | Version |
|---|---|---|
| G1: five-window guard | Each of the five windows other than 2014-07-31 has clean gain ≥ -0.0007, **and** their mean ≥ -0.00025 (about 2 SE of a five-window null mean). | LH |
| G2: R17's guards | Mean per-window all-store gain ≥ -0.0005; pooled near-closure gain (545 rows) ≥ -0.0005. | LH |
| S1: season window | 2014-07-31 clean gain > 0. | raw (LH reported) |
| B1: BTS zone | 2014-07-31 clean rows with Assortment c and FSD_Off -7..14: gain > 0 in raw **and** in LH, and the raw gain > 2 × \|the reseed null's gain on the same rows\|. | raw and LH |
| C1: beats the fallback | On 2014-07-31 clean rows, min(RMSPE(arm), RMSPE(arm + v2)) < RMSPE(R17 + v2). | raw (LH reported) |

Why S1, B1 and C1 use raw: both the in-model spike and the post-hoc layer raise the BTS rows, and so the window's
level, by design. LH would cancel part of the effect being tested, and the submitted files are not level-held.
LH is kept for the guard windows, where only level noise is expected.

**Choosing between R19 and R19b.** If both qualify, take the one with the larger six-window mean LH clean gain. If they
are within 0.00005, take R19 (unchanged parameters). If neither qualifies, stop: no final retrain, and R17 + post-hoc v2
remains the fallback.

**Which final file the validation favours** (both are written; this is only a recommendation): favour
`candidate_R19_bts2` if the v2 layer on top of the chosen arm gains ≥ 0.0003 raw on 2014-07-31 clean rows (about one
null SD, plus a margin because v2 was tuned on this window) and costs no more than 0.0001 on 2014-09-17. Otherwise
favour `candidate_R19`.

**Reported, never deciding:**
- t_win and the null comparison W ≥ \|m0\| + 2·s0 (BTS lives in one window, so a six-window t > 2 is not expected);
- the per-window table in LH and raw;
- LightGBM-alone clean RMSPE;
- these subsets, with the null's gains beside them:
  - BTS zone (c, FSD -7..14);
  - SH-c zone;
  - rest-c zone;
  - non-c zone;
  - R17's BTS definition (c, summer End -1..12);
  - payday (last business day);
  - first business day;
  - open-on-state-holiday rows;
  - rows next to a closed run of ≥ 2 days;
- **BTS capture fraction** on 2014-07-31: mean predicted `dev` over mean actual `dev` for SH-c and rest-c at FSD_Off
  0..4, plus the SH-c profile over -7..14, for R17, R19, R19b and each + v2. Same `dev` as forensics2: normalised
  within the window frame, test stores;
- the five non-summer windows separately;
- the R19 columns' share of split gain.

## If an arm qualifies: final retrain (in `final/`)

Extend `subtenth_r17/final/final17.py`:

1. **Prepare.** Round 12's full-data matrix (train_full.csv to 2015-07-31, FULL weather; hash-checked), plus R17's
   extra columns (`subtenth_r17/final/prepared/r17_extra.pkl.gz`, hash-checked), plus the 8 R19 columns.
   - Training rows: forecast origin 2015-07-31 for the BTS history (2013 rows use LOSO; 2014 rows use 2013).
   - Test rows: history = summers 2013 + 2014; per-row origin for the holiday feature; Open read only up to
     origin + 48.
   - Poison check: test-period changes and Open beyond 2015-09-17 change nothing.
2. **Fit** seeds 1-6, with the chosen arm's parameters, 24 threads, one process.
3. **Blend** 0.7 LGB + 0.3 unchanged final7 nets (log1p), 0 on closed rows. Write:
   - `final/candidate_R19.csv` (no post-hoc);
   - `final/candidate_R19_bts2.csv` (forensics2 BTS v2 on top, history 2013 + 2014, computed against R19's own pattern
     so it does not double count).

   Both have 41,088 rows, Id order = test.csv, and closed rows = 0.
4. **Sanity (report only, nothing tuned):**
   - the SH-c BTS pattern on test days vs the 2013/2014 actuals and vs candidate_B / B + calfix / R17 + v2;
   - the level vs candidate_B (mean log ratio overall and by date);
   - the 26 BY stores on 15 Aug 2015.

## Compute and constraints

- At most 24 CPU threads in total: R19 and R19b run as two processes × 12 threads; the final runs as one process ×
  24 threads.
- No GPU. Nothing is submitted to Kaggle. `rossmann_v2/` is read only. No git push. `runs/subtenth_r18_*` are not
  touched.

## Appendix (entries added after fitting; nothing above changes)
- **2026-12-05 04:21-05:21. Validation fits.** 72 members (R19 and R19b, seeds 1-6, six windows), run as two
  processes × 11 threads.
  - The pre-registration said 2 × 12. The first launch (2 × 12) was killed after about 90 s, before any member had
    finished or any prediction was written, and restarted at 2 × 11 to leave a thread for scoring.
  - Fit times were 71-127 s.
  - The R19 columns take 0.59% of split gain (R19b 0.60%): ClosedRunAfter 0.12%, FSD_Off 0.10%, FSD_Off_c 0.09%,
    BTS_GroupDev 0.08%, OpenOnStateHoliday_prevNormal 0.07%, ClosedRunBefore 0.07%, BTS_Expected 0.06%,
    BTS_StoreAmp 0.004%.
- **2026-12-05 05:21. Scored** with `code/score19.py r19 r19b` (`results/score19_r19_r19b.json`,
  `logs/score_r19_r19b.log`). The scorer was first checked on R17 against itself
  (`logs/score_selfcheck_r17.log`: every gain 0; the null reproduces R17's numbers).
  **Both arms QUALIFY on all nine checks.**

  Clean RMSPE by window:

  | Window | R17 | R17+v2 | R19 raw | R19 LH | R19+v2 | gain raw | gain LH | R19b raw | R19b+v2 |
  |---|---|---|---|---|---|---|---|---|---|
  | 2014-06-13 | 0.09832 | 0.09832 | 0.09845 | 0.09824 | 0.09845 | -0.00013 | +0.00008 | 0.09855 | 0.09855 |
  | **2014-07-31** | 0.09468 | 0.09035 | 0.09133 | 0.09161 | **0.09027** | +0.00335 | +0.00307 | 0.09142 | 0.09025 |
  | 2014-09-17 | 0.09454 | 0.09457 | 0.09439 | 0.09454 | 0.09443 | +0.00015 | +0.00000 | 0.09435 | 0.09439 |
  | 2015-01-20 | 0.09546 | 0.09546 | 0.09643 | 0.09586 | 0.09643 | -0.00097 | -0.00040 | 0.09633 | 0.09633 |
  | 2015-03-09 | 0.09935 | 0.09935 | 0.09931 | 0.09928 | 0.09931 | +0.00004 | +0.00007 | 0.09904 | 0.09904 |
  | 2015-04-26 | 0.09145 | 0.09145 | 0.09112 | 0.09111 | 0.09112 | +0.00033 | +0.00034 | 0.09122 | 0.09122 |

  - **R19 (LH):** window mean +0.00053, SD 0.00127, t_win 1.02 (raw +0.00046, t_win 0.76). Below the null threshold
    of 0.00070, which is reported only.
    - G1: the other five windows' mean is +0.00002 and the worst is -0.00040.
    - G2: all-store -0.00010; near-closure +0.00144 (545 rows).
    - S1: 2014-07-31 raw +0.00335.
    - B1: zone-c clean rows on 2014-07-31 gain +0.0128 raw and +0.0117 LH; the null on the same rows is -0.0003.
      SH-c zone +0.0299; SH-c days 0..4 +0.058; rest-c zone +0.0035.
    - C1: R19 + v2 0.09027 < R17 + v2 0.09035 (+0.00008). R19 alone, 0.09133, does NOT beat R17 + v2.
  - **R19b (LH):** window mean +0.00055, t_win 1.10; other-five mean +0.00006; near-closure -0.00034;
    2014-07-31 + v2 0.09025.
  - **Choice: R19.** The two six-window LH means are within 0.00005 (0.00053 vs 0.00055).
  - **Favoured file: `candidate_R19_bts2`.** The v2 layer on top of R19 gains +0.00106 raw on 2014-07-31 and costs
    0.00004 on 2014-09-17.
  - **BTS capture on 2014-07-31,** as mean dev at FSD 0..4, predicted / actual:

    | | SH-c | rest-c |
    |---|---|---|
    | Actual | 13.8 | 4.3 |
    | R17 | 3.8 (0.28) | 1.5 (0.35) |
    | R19 | 9.6 (0.69) | 2.3 (0.52) |
    | R19b | 0.67 | 0.54 |
    | R17 + v2 | 13.8 (1.00) | 0.79 |
    | R19 + v2 | 16.2 (1.18, overshoots) | 0.92 |

  - **Other subsets (raw pooled; null in brackets):**
    - payday -0.0009 [-0.0017];
    - first business day -0.0003 [+0.0001];
    - open-on-state-holiday rows +0.025 [+0.004] (355 rows);
    - rows next to a closed run of ≥ 2 days +0.0004 [+0.0013].
  - The store × week bootstrap t (miscalibrated, diagnostic) is 11.4.
- **2026-12-05 05:22-05:38. Final retrain.** `final/final19.py`.
  - prepare (run at 04:22, before scoring; it does not depend on any prediction): poison checks passed;
    test zone rows 15,261; mean BTS_Expected for SH-c days 0..4 is 0.147.
  - fit: R19, seeds 1-6, 143-177 s each, **22 threads** rather than 24, to leave headroom.
  - blend; sanity.
  - `final/candidate_R19.csv` sha256 0a4acd0cfe6a39e6725599761e531c1de075c4de5340278c3ed744b98218392d.
  - `final/candidate_R19_bts2.csv` sha256 3181fb351fe281288730babcca88f44c3f9c743abe311cd9b0ecd65f9a487c94.
  - Both files: 41,088 rows, Id order = test.csv, closed rows 0, open rows > 0. Not submitted.
- **Sanity (`final/sanity19.txt`).**
  - **Test SH-c mean dev over days 0..4:** actual 2013 21.6, 2014 16.6; B 3.4; B + calfix 12.5; R17 + v2 13.4;
    **R19 7.4**; **R19 + v2 14.8**. In-model capture on the test (about 0.45 of 2014) is lower than on validation
    (0.69).
  - **Level vs candidate_B:** R19 +0.10%; R19 + v2 +0.45%; R17 + v2 +0.47%.
  - **R19 + v2 vs R17 + v2:** mean |log diff| 0.63%; only 54 rows differ by more than 5%.
  - **The 26 BY stores open on Sat 15 Aug 2015,** log(pred / median of their other Saturdays): R19 -2.2%;
    B / B + calfix / R17 + v2 -16%.
- **DIAGNOSTIC (after scoring, cannot change anything; `code/diag19_levels.py`, `logs/diag19_levels.log`).** R19's
  2015-01-20 loss (raw -0.00097) is a near-uniform level drop of about 0.5% in every state. R17 already under-predicts
  that window, so the drop hurts raw. It is not tied to any BTS row. A plausible but unproven cause is FSD_Off acting
  as a season proxy (0.09-0.14% of split gain in the 2015 windows, where it has no BTS role).
- **The comparison that matters, summarised.** R19 + v2 vs R17 + v2:

  | | 2014-07-31 | six-window mean |
  |---|---|---|
  | raw | +0.00008 | -0.00009 |
  | LH | +0.00009 | +0.00003 |

  That is a tie within reseed noise (null SD 0.00027 per window). R19 alone vs R17 + v2: -0.00098 on 2014-07-31.
