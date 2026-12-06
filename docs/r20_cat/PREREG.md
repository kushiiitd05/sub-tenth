# Round 20c pre-registration (sub-tenth, Rossmann): CatBoost as a third tree family on the R17 features

Written 2026-12-05 ~10:03 IST. The 36 window fits were launched at 09:57:29 IST, because the arm is fully fixed by the
brief. **No CatBoost prediction file has been opened, read or scored when this file is committed.** The scorer only runs
after the commit.

Question: R18x showed that a second tree family (XGBoost) added to the six R17 LightGBM members gains 0.00085 on the
private board (D 0.09571 against C 0.09656). Does a THIRD family, CatBoost, add further? This round copies R18x's
protocol, code layout and checks (`../subtenth_r18_xgb/PREREG.md`, including its Addendum D), with the changes below.
It is a late, unranked entry; nothing is submitted by this round.

## Status when this was written

- `code/fit20.py check --threads 8` (`logs/check20.log`): the loader refits R17 LightGBM seed 1 on window 2014-07-31
  with this round's loader at 8 threads and reproduces the saved R17 member (max relative difference 4.4e-16). So the
  rows, scored rows and the 146 columns are exactly R17's.
- `code/fit20.py smoke` (`logs/smoke20.log`): a 20-iteration CatBoost run end to end on window 2014-06-13, 8 threads,
  about 0.1 s per iteration. The printed RMSPE of that run is not a result. The log also records CatBoost's full
  parameter list (defaults included) from a 5-iteration probe.
- Environment: `.venv`, a plain venv made from `rossmann_v2/.venv/bin/python`, with a `.pth` file pointing at the
  rossmann_v2 venv's site-packages (as R18). **catboost 1.2.10** was installed with `--no-deps`, plus `six 1.17.0`
  (`--no-deps`; catboost imports it). numpy 2.5.5, pandas 3.1.1, scipy 1.18.1 and lightgbm 4.7.0 are the rossmann_v2
  packages, unchanged.

**How much a PASS means.** The six windows have been used many times (24-33 by R17, more since), and the 12 LightGBM +
XGBoost members are known. This is an in-sample confirmation of whether a third family adds on these windows. The
private leaderboard is the real test.

## Data, windows, row sets

Unchanged from rounds 16-18 (`../subtenth_r16/PREREG.md`, `../subtenth_r17/PREREG.md`, `../subtenth_r18_xgb/PREREG.md`):
- the round-3 cutoff train.csv and realised weather;
- six 48-day windows from origins 2014-06-13, **2014-07-31**, 2014-09-17, 2015-01-20, 2015-03-09, 2015-04-26;
- frames from r16's `results/frames16.pkl`, with the row sets Clean (test-like rows, without Carnival week and 3 Oct),
  All-store (all scored rows), Near-closure (545 pooled rows).

## Baseline: the R18x window blend (tree half = LightGBM and XGBoost)

- T_base = equal-weight mean of log1p over 12 members: R17 LightGBM seeds 1-6
  (`../subtenth_r17/preds/predictions/{w}_r17_seed{s}.csv.gz`) and R18 XGBoost `x18` seeds 1-6
  (`../subtenth_r18_xgb/preds/predictions/{w}_x18_seed{s}.csv.gz`). This equals (1/2) LGB-mean + (1/2) XGB-mean.
- Nets N = mean log1p of the six round-7 `nn` window members (0.985 inside).
- Blend: `expm1(0.7*T + 0.3*N)`, exactly `score_arms.blend` as in score18.
- **First check:** this baseline must reproduce R18x's arm numbers in `../subtenth_r18_xgb/results/score18_r18x.json`
  exactly (that round's arm). The scorer stops if the per-window clean RMSPEs of the baseline do not equal the R18x
  arm's `arm_clean_rmspe_raw` values to 1e-12.

## Arm R20c (one arm, no variants)

**CatBoost members `c20`, seeds 1-6, fixed now, before any score.**
- `CatBoostRegressor`, loss RMSE on log(Sales), **unweighted** (the same target as R18's XGBoost).
- depth 8, learning_rate 0.05, iterations 3000, l2_leaf_reg 3, border_count 254.
- bootstrap_type Bernoulli, subsample 0.8, rsm 0.5.
- All 146 columns numeric, no `cat_features`: one float32 matrix, as the XGBoost members (StateCode is its integer
  code, missing values stay missing, CatBoost's default `nan_mode` Min).
- random_seed = member seed 1-6, thread_count 8.
- Prediction = exp(output) x 0.985 (`round6.LOG_SCALE`, the same 0.985 as the XGBoost recipe).
- All other CatBoost parameters are library defaults (CatBoost 1.2.10: Plain boosting, SymmetricTree, Cosine score,
  RMSE leaf estimation by Newton, 1 iteration, `random_strength` 1, `boost_from_average` true).

**Timing rule.** I might have changed only `iterations` and `learning_rate` after one timing fit, if a single fit would
exceed about 45 minutes. It does not. The smoke run costs about 0.1 s per iteration on a 0.93M-row window at 8 threads
and idle load, so a 3,000-iteration fit is about 5 minutes. With the 6 concurrent processes the first real fits (window
2014-06-13, 0.93M rows, `logs/work_w*.log`) run at about 0.2-0.4 s per iteration, i.e. about 10-20 minutes per member.
Scaling by row count, the largest window (1.73M rows) is at most about 35 minutes. **No change to iterations or
learning rate.** (The timing is read from the running fits' own logs, not from a separate timing fit.)

The members use exactly R17's training rows and scored rows, `fit17.load_window` (1,050,634 training rows on
2014-07-31), and the 146 R17 columns.

**Tree half.** T_arm = (1/3) mean-log1p(LGB 1-6) + (1/3) mean-log1p(XGB 1-6) + (1/3) mean-log1p(CatBoost 1-6), i.e.
equal family weights. Blend: `expm1(0.7*T_arm + 0.3*N)`. No rescaling: the 0.985 stays inside the CatBoost members.

## Null (no new fits)

T_null = (1/3) mean-log1p(LGB 1-6) + (1/3) mean-log1p(XGB 1-6) + (1/3) mean-log1p(LGB 7-12). The LGB 7-12 members
already exist (`../subtenth_r18_xgb/preds/predictions/{w}_r17_seed{7..12}.csv.gz`). Blended and scored exactly like
the arm. This separates "a third, different family" from "one more set of six members at weight 1/3".

## Statistics (same as R17/R18)

- **Gain** on a window = baseline clean RMSPE - arm clean RMSPE (positive = better).
- **Level-held (LH)**: arm x exp(c_w), with c_w = mean log(baseline) - mean log(arm) over that window's clean rows. The
  same c_w is applied to the window's all-store, near-closure and subset rows.
- **W** = mean of the six window gains. **SD** = their sample SD (ddof 1). **t_win** = W / (SD / sqrt 6).
- **m0, s0** = mean and sample SD (ddof 1) of the null's six window gains against the same baseline, computed the same
  way (LH for LH).

## Decision rule (the LH version decides, as R17/R18; the raw version is reported). ALL five must hold

1. W > 0 and t_win > 2.
2. W >= |m0| + 2*s0 (s0 read literally as the SD of the six null window gains, not SD/sqrt 6; the SD/sqrt 6 version is a
   diagnostic only).
3. The 2014-07-31 window improves: its LH clean gain is > 0.
4. All-store guard: the mean per-window all-store gain is >= -0.0005.
5. **Near-closure guard, null-relative (declared now, not post hoc):** the arm's pooled near-closure gain (545 rows) >=
   the null's pooled near-closure gain - 0.0005. (R18's absolute -0.0005 guard measured seed luck on 545 rows; its
   Addendum D replaced it post hoc by this form. Here it is fixed in advance. The absolute version is reported.)

PASS = 1-5 all hold. A FAIL is a valid result: it stops the round, with no final retrain, and I will not rescue it with
new checks.

**Reported, never deciding:**
- the raw version of every check, and arm minus null per window (mean, t, windows positive);
- r16's store x ISO-week bootstrap t (known to be miscalibrated) and the number of windows improved;
- family-alone clean RMSPE and mean log error: LGB 1-6, XGB 1-6, CatBoost 1-6 (with and without 0.985), LGB 1-6 +
  XGB 1-6 (the baseline tree half) and the arm tree half;
- log-error and relative-error correlations per window and their mean, on clean rows: CatBoost vs LGB, CatBoost vs XGB,
  CatBoost vs the nets, for scale LGB vs XGB and LGB 1-6 vs LGB 7-12; and the SD of the log difference between
  families;
- the CatBoost-only tree part (0.7 x CatBoost + 0.3 x nets) against the baseline, LH and raw;
- BTS and payday row subsets exactly as score18 does (R17's subsets, per window and pooled, each with the null's gain
  on the same rows beside it);
- **bts2 diagnostic** (`code/diag20_bts2.py`, as `diag18_bts2.py`): the forensics-2 back-to-school v2 layer applied to
  baseline, arm and null on windows 2014-07-31 and 2014-09-17; arm + layer vs baseline + layer (the E vs D analogue);
- near-closure RMSPE of each family alone (`code/diag20_near.py`, as `diag18_near.py`).

## If R20c PASSES: final retrain (`final/final20.py`) and candidate E

1. Six CatBoost members, seeds 1-6, exactly as R18's `final18.py fit` does for XGBoost: R17's prepared full-data matrix
   (rossmann_v2 `final12_20261130/prepared/fit_inputs.pkl.gz`, read only, plus
   `runs/subtenth_r17/final/prepared/r17_extra.pkl.gz`, both sha256-checked against
   `runs/subtenth_r17/final/prepared/prepare17_manifest.json`), assembled by `final17.assemble` in the 146-column order
   of the manifest; 1,989,705 training rows to 2015-07-31, 41,088 test rows, target log(Sales) with a check that all
   targets are > 0, prediction x 0.985, manifests with sha256, 6 processes x 8 threads.
2. Candidate E with the existing assembler `runs/assembly/assemble.py` (no new blender; no edit to that file): spec
   `runs/assembly/spec_E.json` with families `lgb_r17` (weight 0.7/3), `xgb_r18` (0.7/3), `cat_r20` (0.7/3) and `nets`
   (0.3), `bts2` true; weights are written as 0.23333333333333334 x 3 + 0.3 and the assembler's sum-to-1 assert is
   checked (the last decimal adjusted only if the assert needs it).
3. Comparison E vs D (`runs/assembly/out/D.csv`): mean log difference, SD, 1st/99th percentiles, by state and by
   month, and every row with |log difference| > 0.15 with the per-family predictions. Report only. No rescaling and
   no tuning of E.

## Compute and rules

- At most 48 threads in total (6 processes x 8; server load was about 10 at launch). CPU only; both GPUs are in use by
  other users.
- Nothing is submitted to Kaggle. Nothing under `rossmann_v2/`, the R16-R19 run folders, `runs/assembly/assemble.py` or
  `to_mac/` is modified. No git push. No server hostnames or addresses in any committed file.

## Appendix (entries added after scoring; nothing above changes)

### Scoring result (2026-12-06 ~11:50): R20c FAILS the pre-registered rule
All 36 window fits finished (1,561–1,978 s each on the last window). The orchestrating session was stopped on 5 Dec, and
the detached workers ran to completion. Scoring was run on 6 Dec with `code/score20.py score` (`logs/score20.log`,
`results/score20_r20c.json`). The baseline reproduces the R18x arm exactly.

| | 06-13 | 07-31 | 09-17 | 01-20 | 03-09 | 04-26 | mean | t_win |
|---|---|---|---|---|---|---|---|---|
| R20c, level-held | +0.00034 | +0.00006 | +0.00026 | −0.00001 | +0.00086 | +0.00054 | +0.00034 | 2.61 |
| R20c, raw | +0.00030 | −0.00008 | +0.00025 | −0.00045 | +0.00020 | +0.00067 | +0.00015 | 0.96 |
| Null, level-held | −0.00019 | −0.00020 | −0.00025 | −0.00026 | −0.00045 | −0.00024 | −0.00026 | – |

**Checks (level-held):**
1. pass (t 2.61);
2. **FAIL**: 0.00034 < threshold 0.00045, i.e. |null mean| 0.00026 + 2 × null SD 0.00009;
3. pass (+0.00006);
4. pass (all-store +0.00067);
5. pass (near-closure arm +0.00340 vs null −0.00064).

Verdict FAIL. No final retrain, and no candidate E.

**Diagnostics (cannot change the verdict):**
- Arm minus null per window: +0.00061, t 3.74, 6/6 positive. The null mean is negative partly because it dilutes the
  XGBoost family from 1/2 to 1/3; noted, not acted on.
- Raw (the Kaggle metric) is weak: +0.00015, t 0.96, and negative on the season-matched 2014-07-31 window.
- CatBoost alone has clean RMSPE 0.09779, between LightGBM (0.09842) and XGBoost (0.09648). Log-error correlation is
  0.957 with LightGBM and 0.962 with XGBoost, the most diverse family yet.
- But it is worse on back-to-school rows: Schleswig-Holstein BTS −0.0032 level-held, −0.0040 raw.
- **Layer diagnostic** (`logs/diag20_bts2.log`), with C's layer on both, E-analogue vs D-analogue: +0.00025 (2014-07-31)
  and +0.00026 (2014-09-17). The null gives −0.00010 and −0.00033. For comparison, D's analogue was +0.00037 and +0.00127
  and realised +0.00085 on private.
- **Near-closure** (`logs/diag20_near.log`): CatBoost is the best family on those 545 rows (RMSPE 0.4580), and the R20c
  blend scores 0.4667 vs the baseline's 0.4707.

**Decision:** D (private 0.09571) stays final. The rule is not revised after the fact this time: the raw evidence is
weak, and expected private gain is about +0.0002, too small to justify another look at the private leaderboard.
