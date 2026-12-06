# Round 18 (nets) pre-registration (sub-tenth, Rossmann): R17 calendar inputs inside the round-7 networks

Written 2026-12-05 03:43 IST, before any R18n or null network was fitted on a window, and before anything was scored.

## Status when this was written

- Code: `code/nets18.py` (features, network, fits) and `code/score18.py` (scorer). Self-tests passed
  (`logs/selftest18.log`, `results/selftest18.json`):
  - round 7's own leak test passes on this code path;
  - poison test: changing Sales, Customers, Promo and SchoolHoliday after the origin changes none of the added inputs
    (2 origins, 60 stores);
  - known values for an SH store (2014 summer end) and a BY store (2015), and the last-business-day flag;
  - with round 7's category table, the copied `train_and_predict` equals round 7's exactly on CPU (max rel diff 0);
  - a 60-store, 2-epoch R18n run on GPU 0 gives finite, positive predictions.
- Timing only: one 1-epoch fit of each network type on the 2015-04-26 window (seed 99), never saved and never scored.
- The baseline below was rebuilt from saved predictions (`logs/baseline18.log`). It reproduces round 17's R17-blend
  numbers exactly. No R18n or null prediction exists.

**How much a PASS means.** All six windows have been used 24-33 times. Both calendar signals were found on these windows
(BTS on 2014-07-31, payday as a leave-one-window-out factor over all six), and round 17 already confirmed them inside
LightGBM on the same windows. The nets' low level (3.4-5.4% in every window) was found on these windows too; it is
removed by level holding and is not what this arm tests. So a PASS is in-sample confirmation that the nets can use
the same known signals, not an independent test. The private leaderboard is the real test.

## Data, windows, row sets

Unchanged from rounds 16-17 (`../subtenth_r16/PREREG.md`, `../subtenth_r17/PREREG.md`):
- the round-3 cutoff copy of train.csv, realised weather;
- six 48-day windows from these origins: 2014-06-13, **2014-07-31**, 2014-09-17, 2015-01-20, 2015-03-09, 2015-04-26;
- clean rows 29,539 / 27,680 / 26,785 / 29,972 / 33,559 / 32,930; near-closure rows 545 pooled; all-store = all scored rows.

## Baseline (fixed): the R17 blend

The six R17 LightGBM members (`../subtenth_r17/preds/predictions/*_r17_seed{1..6}`) plus the six saved round-7 nets
(`rossmann_v2/round3/results7/predictions/*_nn_seed{1..6}`, 0.985 already inside). Each family is log-mean averaged,
then `expm1(0.7*log1p(LGB) + 0.3*log1p(NN))`.
- Clean RMSPE: 0.09832 / 0.09468 / 0.09454 / 0.09546 / 0.09935 / 0.09145, mean 0.095635. This is round 17's R17 arm
  (raw), reproduced to < 1e-9.
- Saved nets alone, clean mean log bias: -0.035 / -0.054 / -0.034 / -0.042 / -0.054 / -0.045.

## Arm R18n (one arm, no variants)

The round-7 `nn` network (`round7_nn.py`), with everything unchanged:
- training rows = every open day with Sales > 0 from 2013-01-01 up to the window origin;
- store averages from rows <= origin; realised weather; the 22 round-7 categories and 29 numeric inputs;
- 2 residual blocks (512, 256), dropout 0.03 / 0.2;
- 25 epochs, batch 2048, Adam lr 1e-3, absolute error on min-max-scaled log sales, sigmoid output;
- x0.985 on the output; seeds 1-6 (`torch.manual_seed`), GPU 0.

It adds the 7 R17 calendar columns as inputs. They come from `../subtenth_r17/code/cal17.py`, are pure functions of
(Store, Date) and fixed calendars, and are computed for every row of the table.

**Embedded counters** (new embedding tables, uniform(-0.05, 0.05) initialisation like the others):

| Input | Source | Index | Levels | Dim |
|---|---|---|---|---|
| SumEndSince | R17_DaysSinceSummerEnd 0..22 | value; missing (before the state's summer end) -> 23 | 24 | 6 |
| SumEndUntil | R17_DaysToSummerEnd 0..22 | value; missing (after the end) -> 23 | 24 | 6 |
| SumStart | R17_DaysSinceSummerStart -22..22 | value + 22 | 45 | 8 |
| BizToMonthEnd | R17_BizDaysToMonthEnd 0..22 | value | 23 | 6 |

**Binary flags** (numeric 0/1, appended to the numeric inputs): R17_InSummer, R17_IsLastBizDay, R17_IsFirstBizDay.

The input width goes from 212 to 241. Interactions with Assortment and State are left to the network; there are no
explicit interaction inputs.

**Not added:**
- **r16's refurbishment counters.** The nets already have ClosureSince and ClosureUntil embeddings: days since or until
  a closure of 5 or more days, capped at 15. These are the same counters, so the four r16 columns are not added and the
  closure lengths are not used.
- **The Promo2 "Sept" fix.** It does not apply: round 7 maps the full PromoInterval string, so September is already
  correct for the "Mar,Jun,Sept,Dec" stores.

**Blend.** `expm1(0.7*log1p(R17 LGB) + 0.3*log1p(R18n))`, using the same six R17 LightGBM members as the baseline.
The 0.7/0.3 weights are fixed in advance; no weight or level is tuned.

## Reseed null and reproducibility control

**Null (`nnre`).** The six unchanged round-7 nets, retrained by round 7's own `train_and_predict` with seeds 7-12 on
all six windows (same machine, GPU 0, same code path otherwise). The null blend is the R17 LightGBM members + these
nets at 0.7/0.3. It is scored against the same baseline by the same code. This measures how far a mere retrain moves
the blend:
- GPU nondeterminism;
- seed choice;
- any environment difference from the saved round-7 nets.

**Control (`nnrep`, reported only).** Round-7 net seed 1 retrained on 2014-06-13 and compared with the saved
`nn_seed1`. This checks whether a same-seed retrain reproduces the saved net.

## Statistics (as round 17)

- Gain per window = baseline clean RMSPE - arm clean RMSPE (positive = better).
- **Level-held (LH, decides):** the arm blend is multiplied by exp(c_w), c_w = mean log(baseline) - mean log(arm) over
  the window's clean rows. The same c_w is applied to the all-store, near-closure and subset rows. **Raw:** no
  rescaling; reported for every check, but never decides.
- Window level: W = mean of the six gains; SD = their sample SD (ddof 1); t_win = W / (SD / sqrt 6).
- Null threshold: m0, s0 = mean and SD (ddof 1) of the null's six window gains (same version, LH or raw).
  The threshold is |m0| + 2·s0. The SD/sqrt 6 version is a diagnostic only.

## Decision rule (LH; all five must hold)

1. W > 0 and t_win > 2.
2. W ≥ |m0| + 2·s0 (reseed null of the old nets).
3. The season-matched window 2014-07-31 does not get worse: its LH clean gain ≥ 0.
4. All-store guard: the mean per-window all-store gain ≥ -0.0005.
5. Near-closure guard: the pooled near-closure gain (545 rows) ≥ -0.0005.

PASS = 1-5 all hold. A FAIL is a valid result and stops the round (no full-data retrain, no candidate C).

**Reported, never deciding:**
- the raw version of every check;
- r16's store×ISO-week bootstrap t, which is known to be miscalibrated;
- the number of windows improved;
- these row subsets, per window and pooled, each with the null's gain on the same rows beside it: BTS
  (Assortment c, -1..12 days from the state's summer end), SH-only BTS, non-c BTS, payday clean and all, first
  business day, near-closure;
- **net bias:** for the saved, null and R18n nets alone, the mean log(net / actual) per window on clean, BTS, payday
  and near-closure rows, and the nets-alone clean RMSPE. This answers whether the nets still sit low;
- the reproducibility control.

**Secondary (DIAGNOSTIC only, never a pass route).** The leave-one-window-out net weight on top of R18n, using r16's
R16a-LH rule: w on the grid 0.20..0.60 chosen by the mean LH clean RMSPE of the other five windows. The same rule is
also run on the saved and the null nets for reference.

## If R18n PASSES: full-data retrain (candidate C), in `final/`

1. **Data.** `data/rossmann/train_full.csv` (to 2015-07-31), test.csv, and the FULL weather.csv to 2015-09-17
   (sha256 2df9748e…, equal to `rossmann_v2/final7/external/weather.csv`). store, store_states and state_names come
   from `data/rossmann`; summer holidays come from round 3's external copy, which has the identical sha.
   - As in `final7/final_blend.py`: test rows are appended with Open NaN -> 1. Open test rows get a placeholder Sales,
     which only marks them for prediction.
   - Self-test: the placeholder value changes no input and no training target.
   - Training rows = every open day with Sales > 0 to 2015-07-31 (844,338). Prediction rows = the 35,104 open test
     rows.
2. **Fit.** The six R18n nets, seeds 1-6, 25 epochs, GPU 0.
3. **Blend.** `expm1(0.7*mean log1p(6 R17 final LGB members) + 0.3*mean log1p(6 new nets))` on open rows, 0 on closed
   rows. The LGB members are `../subtenth_r17/final/members/seed{1..6}_pred.npy`, hash-checked against their
   manifests. The result is written to `final/candidate_C_no_calfix.csv`.
4. **Calendar fix.** `forensics/apply_calendar_fix.py` defaults with `--lbd 1.0`, exactly as for Submission B, gives
   `final/candidate_C.csv`. Both files have 41,088 rows, closed rows 0, and Id order equal to test.csv.
   No other rescaling is applied.
5. **Sanity checks (report only; nothing is tuned on them):**
   - the mean log level vs candidate_B and its calfix version, overall and by date;
   - the new nets' mean log level vs the final7 nets;
   - the SH Assortment-c back-to-school pattern, days 1-5 and 6-12, vs the 2013-14 actuals (sanity17 method);
   - the payday (Mon 31 Aug 2015) chain level.

## Compute

Shared server. GPU 0 only: GPU 1 is busy, and GPU 0 is shared with another user's job. At most 3 fit processes × 4
CPU threads. Nothing is submitted to Kaggle. Nothing under `rossmann_v2/` is modified; it is read only, and no
bytecode is written. No git push.

## Appendix (entries added after this point; nothing above changes)
- 2026-12-05 04:40 (R18n scored). **Primary rule (LH): FAIL. Checks 1 and 2 fail; checks 3, 4 and 5 hold.** The round
  stops here: no full-data retrain and no candidate C.
  - **Fits.** 73 window fits ran 03:44-04:38 on GPU 0, 3 processes × 4 threads, about 100-130 s per net.
  - **Scoring.** `code/score18.py score` → `results/score18.json`, `logs/score18.log`. The baseline reproduces the R17
    blend (clean mean 0.095635).
  - **LH:**
    - per-window gains +0.00086 / +0.00108 / -0.00023 / -0.00005 / +0.00037 / +0.00043 (4 of 6 windows);
    - W +0.00041, SD 0.00050, t_win 1.99 (check 1 fails, just below 2);
    - null of the old nets with seeds 7-12: mean -0.00010, SD 0.00051, threshold 0.00113 (check 2 fails; the SE
      version 0.00052 also fails);
    - 2014-07-31 +0.00108 (check 3 holds); all-store +0.00047 (holds); near-closure +0.00075 (holds).
  - **Raw:** W +0.00038, t_win 1.67; null threshold 0.00144. Not a pass either.
  - **Row subsets (LH, pooled; null gain in brackets):**
    - BTS +0.0043 [-0.0007]; SH BTS +0.0072 [-0.0019]; non-c BTS +0.0011;
    - payday +0.0037 [+0.0000] (5 of 6 windows; 2014-09-17 is -0.0025);
    - first business day -0.0001 [-0.0020].
    The targeted rows move. The window means do not separate from seed noise.
  - **Nets still sit low.** The R18n nets alone have a clean mean log bias of -0.040 / -0.054 / -0.035 / -0.043 /
    -0.057 / -0.047, the same as the saved nets (-0.035..-0.054).
  - **Reproducibility control.** Round-7 seed 1 retrained on 2014-06-13 equals the saved net exactly (max rel diff
    0.0). GPU training is deterministic here, so the null is pure seed variance. That variance is large: 6-net
    ensembles alone differ by up to 0.006 clean RMSPE per window between seed sets.
  - **DIAGNOSTIC (not a pass route; cannot change the decision).** The leave-one-window-out net weight on R18n picks
    w = 0.50-0.55 and gives LH +0.00094 (t_win 4.4) but raw +0.00029 (t 0.5); near-closure -0.0031. The same rule on
    the saved nets gives LH +0.00015, and on the null nets +0.00002.
