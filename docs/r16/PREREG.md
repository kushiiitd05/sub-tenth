# Round 16 pre-registration (sub-tenth, Rossmann) — written 2026-12-04 before any R16 arm was scored

Status when written: the baseline had been rebuilt from saved predictions (clean mean 0.097250, all-store mean 0.107750),
the refurbishment-feature code and its poison tests had been run (no model fitted with it), and one reproducibility refit
of the unchanged round-12 model was running. No R16 arm prediction existed. The prior review (notes/02, section B) had
already looked at the network level/weight question on these same windows (in-sample and leave-one-window-out, raw
level), so R16a is a second look, not a fresh test. All six windows have been used 23-32 times before; a PASS here is
weaker evidence than a PASS on unseen data, and the one-time confirmation on origin 2015-06-13 stays the real test.

## Data and windows
- Data: the round-3 cutoff copy (`rossmann_v2/round3/data/train.csv`, refuses dates after 2015-06-13). Realised weather,
  as in rounds 2-15.
- Six windows, each 48 days after its origin: 2014-06-13, 2014-07-31, 2014-09-17, 2015-01-20, 2015-03-09, 2015-04-26.
- Scored rows: every row of the window's hold block with Sales > 0 (all 1,115 stores where present).
- **Clean rows** (main metric; same as rounds 9-15): the real test's 856 stores, excluding rows within 14 days of a
  closure of >= 5 consecutive days (computed on the full calendar to 2015-06-13, `round7_nn.test_like_keys`), and
  excluding Carnival week (Rose Monday -4..+2) and 3 October. Rows: 29,539 / 27,680 / 26,785 / 29,972 / 33,559 / 32,930.
- **Near-closure rows** (guard and R16b secondary): scored rows of any store with days-since or days-until a >= 5-day
  closure <= 14 (full calendar). Rows: 208 / 214 / 46 / 35 / 27 / 15 (545 pooled).
- **All-store rows**: all scored rows.

## Baseline (fixed)
Round 12 final blend: six `winner` LightGBM members (135 features, `round3/results12/predictions/*_winner_seed{1..6}`)
and six `nn` networks (`round3/results7/predictions/*_nn_seed{1..6}`, already multiplied by 0.985), each family
log-mean averaged, then `expm1(0.7*log1p(LGB) + 0.3*log1p(NN))`. Reproduced: clean mean RMSPE 0.097250
(0.09987, 0.09849, 0.09547, 0.09777, 0.09901, 0.09288).

## Metric and comparison
- RMSPE per window on a row set; an arm's **gain** on a window = baseline RMSPE - arm RMSPE (positive = better);
  the arm's score is the mean of the six per-window gains (clean and all-store), or the pooled-row gain (near-closure).
- **Level-held (LH)** version, used for the decision: on each window, the arm's final blended prediction is multiplied
  by exp(c_w), c_w = mean(log baseline) - mean(log arm) over that window's clean rows (label-free). The same c_w is
  applied to that window's all-store and near-closure rows. **Raw** version: no rescaling. Both are reported.
- **Paired block bootstrap**: blocks = (store, ISO year, ISO week) within each window; 2,000 replicates, numpy seed 16;
  blocks are resampled with replacement within each window independently, the same resample is used for arm and
  baseline, the per-window RMSPEs are recomputed on the resampled rows and the replicate's mean gain recorded.
  SE = standard deviation of the replicate gains; t = observed mean gain / SE; 95% percentile interval reported.
  For R16a the leave-one-window-out choice is not redone inside the bootstrap (selection uncertainty not included).
  A store-level block bootstrap (blocks = store within window) is reported as a diagnostic only.

## Decision rule (primary, applied to the LH version)
An arm PASSES if all hold:
1. mean clean gain > 0 and t = gain / SE > 2 (store x ISO-week bootstrap);
2. clean gain > 0 on at least 4 of the 6 windows;
3. all-store: mean per-window all-store gain >= -0.0005;
4. near-closure: pooled near-closure gain (545 rows) >= -0.0005.
FAIL is a valid result. Raw-version results are reported but cannot pass or fail an arm.

## Arms
**R16a — network recalibration (no training).** Candidate = `expm1((1-w)*log1p(LGB) + w*(log1p(NN) + k))` with the
saved NN predictions (which include the 0.985; k = 0.0151 removes it). Grid: k in {-0.010, -0.005, ..., 0.060}
(15 values), w in {0.20, 0.25, ..., 0.60} (9 values). Leave-one-window-out only: for each window, (k, w) is the grid
point with the lowest mean clean RMSPE on the other five windows, then applied to the held-out window.
- R16a-LH (decides): under level holding a constant log shift is removed, so only w matters; w is chosen LOWO by the
  mean **LH** clean RMSPE on the other five windows (k reported as 0).
- R16a-raw (reported): (k, w) chosen LOWO by the mean raw clean RMSPE on the other five windows.
- Diagnostics (fixed, never pass): drop 0.985 at w = 0.3; w = 0.5 with no shift.

**R16b — refurbishment counters.** The 135-feature `winner` model plus 4 features (`code/refurb16.py`):
Refurb_DaysSince, Refurb_DaysUntil (calendar days to/from a day inside a >= 5-day closure, capped at 15),
Refurb_LenPrev, Refurb_LenNext (that closure's length when within 14 days, else missing). Leakage rule identical to
the existing schedule features (`codex/run_study.frozen`): only Open is read, only for dates <= origin + 48; a closure
past the horizon end is cut there. Poison tests (`fit_arm.py self-test`): changing Sales/Customers after the origin and
Open after the horizon end changes no feature on 5 origins; flipping Open inside the horizon does change them; synthetic
and truncation cases pass. Features are appended after the 135 columns. Six members x six windows retrained with
round 12's rows, parameters, seeds 1-6 and 1,000 trees. On clean rows the four features are constant, so the clean-row
effect is expected to be near zero (changed column sampling and leaves only).
- Primary rule as above.
- Secondary, pre-registered "closure" criterion (reported separately, cannot override a primary FAIL into a primary
  PASS): pooled near-closure LH gain > 0 with near-row bootstrap t > 2, AND mean clean LH gain >= -0.0002, AND the
  all-store guard. The real test has 24 such rows out of ~35,000 open rows, so any test effect is bounded and small.

**R16c — robust 1/y^2 weights (one variant, chosen now).** Weight cap: each training row's weight becomes
1 / max(y, 0.4*m)^2 (then divided by the mean, as now), where y = Sales/10^4 and m = the median Sales/10^4 of open days
with Sales > 0 for the same store, weekday and Promo, over dates <= the window origin. Everything else is round 12's.
The drop-rows variant (sales < 0.3*m) is NOT run.

**R16d — time-decay weights (if time allows).** Weight = (1/y^2) * 0.5^(age/365), age = window origin - target date in
days (half-life fixed at 365 days), then divided by the mean. Everything else is round 12's.

**Stack (only for arms that pass the primary rule).** Passing LightGBM changes are combined in one retrain (features
added and weights combined; R16c and R16d are not combined with each other — if both pass, the one with the larger
LH gain is used). If R16a passes, its network weight is re-chosen leave-one-window-out (same grid, LH objective) on the
stacked LightGBM members. The stack is judged by the same primary rule against the same baseline.

## Reproducibility control
LightGBM is run with `deterministic=True` but at 24 threads (round 12's thread count is not recorded). A refit of
`winner` seed 1 on window 2014-06-13 is compared with the saved round-12 prediction before any arm is fitted. If it
differs (max relative difference > 1e-6), all 36 control members are refit at the same thread count and the LightGBM
arms are additionally reported against a control blend (refit control LGB + same NN) so that thread-count noise is not
counted as a gain; in that case the decision uses the control-based comparison. The outcome of this check is appended
below without changing anything above.

## Compute
Shared server (128 cores, other users). At most 48 threads in total: two fit processes x 24 threads. No GPU.
Nothing is submitted to Kaggle; nothing under `rossmann_v2/` is modified.

## Appendix (added after writing; does not change the rules)
- 2026-12-04 17:48 — Reproducibility control: refit of `winner` seed 1, window 2014-06-13, 24 threads, matches the saved
  round-12 prediction to max relative difference 4.4e-16 (RMSPE 0.1076392 both). No control refit is needed; arms are
  compared with the saved baseline. Fit time 58 s for that member.
- 2026-12-04 17:49 — R16a was scored (results/r16a.json) before this appendix entry; nothing above was changed.
  An extra, non-deciding diagnostic is added to the scorer output from here on: a window-level t
  (mean of the six per-window gains / (their SD / sqrt 6)), because the store x ISO-week bootstrap holds the six windows
  fixed and does not include window-to-window variation. It does not change the decision rule.
- 2026-12-04 18:27 — R16b and R16c scored (results/lgb_refurb_robust.json). A non-pre-registered diagnostic,
  refurb members + R16a leave-one-window-out weight (results/lgb_refurb_DIAG_r16a.json), was also computed; it is
  labelled DIAG and is not the pre-registered stack (the stack only takes arms that pass the primary rule).
- 2026-12-04 18:47 — R16d scored (results/lgb_decay.json). Primary-rule outcome: only R16a passes, so the stack is R16a
  alone (no combined retrain). Added now, diagnostic only (cannot pass or change any decision): a null control
  `reseed` = the unchanged round-12 `winner` model refit with LightGBM seeds 7-12, scored by the same rule, to show how
  far reseeding alone moves the clean-row bootstrap t and the near-closure rows.
- 2026-12-04 19:12 — Reseed null scored (results/lgb_reseed_NULL.json): clean LH -0.00017, bootstrap t -7.7, window t
  -1.6, near-closure -0.0019. Conclusion recorded here, rules unchanged: the store x ISO-week bootstrap SE does not
  include LightGBM training-seed noise, so for retrained arms |t| > 2 can come from reseeding alone. Diagnostic
  results/diag_r16a_on_other_members.json: the R16a weight rule applied to five independent LightGBM member sets.
