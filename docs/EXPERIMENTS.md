# Every test from round 3 onward

A round's rules were set before its models were trained. **Gain** is the drop in mean validation RMSPE against that round's
baseline, so higher is better. **Baselines, windows, scored rows and pass marks changed between rounds, so don't add the gains
together or rank them.** The windows were reused, so small gains may be luck.

Rounds 1 and 2 were earlier studies, and some of their windows covered later dates. I found no scored result for round 5, so it
isn't counted as a pass or a fail.

| Round | What was tested | Mean gain | Result |
|---|---|---|---|
| 3 | **More training origins (`dense3`)** | +0.00370 | **Pass, used** |
| 3 | Summer-holiday dates by state (`holiday3`) | +0.00072 | Fail |
| 3 | Models trained only on nearby months (`base3+season3`) | -0.00217 | Fail |
| 3 | Customers x sales per customer (`base3+twopart3`) | +0.00035 | Fail |
| 4 | Six sets of origins (`dense6`) | +0.00003 | Fail |
| 4 | 2,000 trees (`trees2000`) | +0.00121 | Fail |
| 4 | More origins + summer-holiday dates (`dense_holiday`) | +0.00040 | Fail |
| 6 | Random feature subsets (`subspace6`) | -0.00062 | Fail |
| 6 | LightGBM trained on log sales (`full3+logobj3`) | +0.00081 | Fail |
| 6 | XGBoost with LightGBM (`full3+xgb3`) | +0.00206 | Pass, but a follow-up test in the 70/30 blend failed, so it wasn't used |
| 7 | **30% embedding networks (`nn`)** | +0.00613 | **Pass, used** |
| 7 | Networks + Google Trends (`nn_trends`) | +0.00578 | Pass, not chosen |
| 8 | Fresher training rows (`fresh`) | +0.00054 | Fail |
| 8 | Separate models by forecast distance (`spec`) | +0.00032 | Fail |
| 9 | Event features (`events`) | +0.00043 | Fail |
| 9 | Growth features (`growth`) | +0.00095 | Fail |
| 9 | Both sets (`both`) | +0.001498 (needed 0.0015) | **Fail** |
| 10 | Month-edge features: networks (`nn`) | 0.00000 | Fail |
| 10 | Month-edge features: trees (`lgb`) | +0.00042 | Fail |
| 10 | Month-edge features: both (`both`) | +0.00035 | Fail |
| 11 | Summer timing in the networks (`summer`) | +0.00032 | Fail |
| 11 | Recent sales in the networks (`recent`) | -0.00017 | Fail |
| 11 | Both (`both`) | +0.00019 | Fail |
| 12 | Round 9 features in all six tree models (`rnine`) | +0.00226 | Pass, not chosen |
| 12 | **Those + 19 history and calendar features (`winner`)** | +0.00300 | **Pass, final model** |
| 13 | XGBoost replaces three tree models (`xgbwin`) | +0.00085 | Fail |
| 14 | TabM replaces three networks (`net`) | -0.00033 | Fail |
| 14 | TabM replaces three tree models (`rich`) | +0.00126 | Fail |
| 15 | Models that ignore the latest 28 days of sales (`gap`) | -0.00061 | Fail |

## How much does weather matter?
In round 15, I refitted the full model without its 12 weather inputs. This test had no pass mark. Scores are validation RMSPE on
the main scored rows.

| Window starts after | With weather | Without weather |
|---|---|---|
| 13 Jun 2014 | 0.09987 | 0.10464 |
| 31 Jul 2014 | 0.09849 | 0.10057 |
| 17 Sep 2014 | 0.09547 | 0.09669 |
| 20 Jan 2015 | 0.09777 | 0.10172 |
| 9 Mar 2015 | 0.09901 | 0.10192 |
| 26 Apr 2015 | 0.09288 | 0.09523 |
| **Mean** | **0.09725** | **0.10013** |

These are validation scores, **not Kaggle scores**. They can't show whether a no-weather entry would beat 0.10021.
