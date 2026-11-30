"""Rossmann round 13: does XGBoost with all 135 features improve the blend that scored 0.09983?

One arm, with the same number of models as the reference:
  reference  0.7 x six round 12 `winner` LightGBM models + 0.3 x six `nn` networks, in log space
  xgbwin     0.7 x (`winner` 1-3 and three XGBoost models) + 0.3 x the same six networks

The XGBoost models use the same dense training rows and 135 features as `winner`. Their settings are round 6's, except
for 5,000 rounds. That number and the 0.3 column sample come from the 1st-place write-up; the other settings are not
confirmed as his. The target is log sales, and predictions are multiplied by round 6's fixed 0.985. Nothing is tuned.

Known before these rules were written: on clean rows, XGBoost with the OLD features changed the new reference blend by
-0.00005 when it replaced three LightGBM models, and by +0.00009 when it was added to all six. Alone, three of those
models had less error than six old-feature LightGBM models (0.1040 vs 0.1063). All six windows have been used before,
so even a pass may be partly luck. No XGBoost model with the new features had been trained.

Judged on round 9's CLEAN rows (test-like rows without Carnival week and 3 October). The arm passes only if:
- its mean CLEAN gain is >= 0.0015, and at least 5 of 6 windows improve;
- both summer windows and both latest windows improve, each on its own;
- each of three replicate pairs (`winner_i` + `xgbwin_i` against `winner_i` + `winner_(i+3)`, both with two networks)
  has a positive mean CLEAN gain;
- the mean CLEAN gain is not negative on days 20-48, or on school-holiday days (averaged over windows with at least
  1,000 such rows);
- the mean score over all rows (all stores and all dates) does not get worse.
The scores of each model type alone are diagnostics and can never pass.
Weather is REALISED (hindsight). Development data stops at 2015-06-13. Nothing here is submitted.

OMP_NUM_THREADS must not be set below --threads, because it silently limits XGBoost.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import round3 as r3
import round4 as r4
import round6 as r6
import round7_nn as r7
import round8 as r8
import round9 as r9
import round10 as r10
import round12 as r12

WINDOWS = r6.WINDOWS
ARM = "xgbwin"
REFERENCE = "winner"
MEMBERS = r8.MEMBERS
FEATURES = r12.ARMS[REFERENCE]
ROUNDS = 5000
GATE = 0.0015
CHECK_ORIGINS = ("2014-04-26", "2014-07-31", "2015-04-26")
CHECK_TOLERANCE = 1e-5


def check_threads(threads: int) -> None:
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT"):
        limit = os.environ.get(name)
        if limit is not None and int(limit) < threads:
            raise ValueError(f"{name}={limit} would limit XGBoost to fewer than {threads} threads")


def compare_tables(built: dict[str, Path], saved: dict[str, Path]) -> None:
    """Tables rebuilt here must match the ones round 12 used, apart from tiny rounding differences."""
    for name, folder in saved.items():
        for text in CHECK_ORIGINS:
            paths = [r9.extra_path(source, pd.Timestamp(text)) for source in (built[name], folder)]
            first, second = (pd.read_pickle(p).sort_values(r3.KEYS).reset_index(drop=True) for p in paths)
            pd.testing.assert_frame_equal(first, second, check_exact=False, rtol=CHECK_TOLERANCE,
                                          atol=CHECK_TOLERANCE)
            print(f"{name} {text}: matches round 12's table {second.shape}", flush=True)


def run_fits(out: Path, cache: Path, extra9: Path, extra12: Path, windows: list[str], threads: int,
             rounds: int) -> None:
    """Fit the chosen windows; splitting windows between processes does not change any model."""
    features = r3.make_context(r3.load_raw()).features
    columns = [*features, *FEATURES]
    if len(columns) != 135 or len(set(columns)) != len(columns):
        raise ValueError("expected 135 different features")
    for window in windows:
        pending = r10.pending_members(out, window, ARM, MEMBERS)
        if not pending:
            continue
        origin = pd.Timestamp(window)
        origins = r3.training_origins(window, r6.DENSE.offsets)
        rows = r9.add_extras(r9.add_extras(r4.training_rows(cache, window, r6.DENSE), extra9, origins), extra12,
                             origins)
        if rows["Date"].max() > origin:
            raise ValueError(f"{window}: a training target is later than the forecast origin")
        hold = r3.load_blocks(cache, [origin])
        hold = hold[hold["Sales"] > 0].reset_index(drop=True)
        hold = r9.add_extras(r9.add_extras(hold, extra9, [origin]), extra12, [origin])
        target = np.log(rows["Sales"].to_numpy(float))
        for member in pending:
            started = time.time()
            pred = np.exp(r6.fit_xgb(rows, hold, columns, target, member, threads, rounds)) * r6.LOG_SCALE
            r10.save_predictions(out, window, ARM, member, hold, pred)
            print(f"{window} member {member}: {len(rows)} rows, {time.time() - started:.0f}s", flush=True)


def load_window(window: str, dirs: dict[str, Path], out: Path, test_like: pd.DataFrame,
                school: pd.DataFrame) -> pd.DataFrame:
    frame = r12.load_window(window, dirs["full"], dirs["nn"], dirs["winner"], test_like, school)
    for member in MEMBERS:
        part = pd.read_csv(r3.prediction_path(out, window, ARM, member)).astype({"Sales": float})
        joined = frame.merge(part.rename(columns={"Prediction": f"{ARM}_{member}"}),
                             on=[*r3.KEYS, "Sales", "Horizon"], how="inner", validate="one_to_one")
        if len(joined) != len(part) or len(joined) != len(frame):
            raise ValueError(f"{window}/{ARM}/{member}: scored rows or targets differ")
        frame = joined
    return frame


def candidate_members() -> r10.Members:
    trees = tuple(f"{REFERENCE}_{m}" for m in MEMBERS) + tuple(f"{ARM}_{m}" for m in MEMBERS)
    return trees, r12.models(REFERENCE)[1]


def candidate_pair(member: int) -> r10.Members:
    return (f"{REFERENCE}_{member}", f"{ARM}_{member}"), r12.pair(REFERENCE, member)[1]


def make_checks(clean: dict[str, float], pairs: list[float], late: dict[str, float], school: dict[str, float],
                all_rows: dict[str, float]) -> dict[str, bool]:
    """Round 12's checks with this round's preset mean-gain gate."""
    return {**r12.make_checks(clean, pairs, late, school, all_rows), "mean_clean_gain": r12.mean(clean) >= GATE}


def summarise(dirs: dict[str, Path], out: Path, test_csv: Path) -> dict[str, object]:
    test_like = r7.test_like_keys(test_csv)
    school = r7.load_raw()[[*r3.KEYS, "SchoolHoliday"]]
    school = school.assign(Date=school["Date"].dt.strftime("%Y-%m-%d"))
    frames = {w: load_window(w, dirs, out, test_like, school) for w in WINDOWS}
    clean_rows = {w: f[f["Clean"]] for w, f in frames.items()}
    late_rows = {w: f[f["Horizon"] >= r12.LATE_DAY] for w, f in clean_rows.items()}
    school_rows = {w: f[f["SchoolHoliday"] == 1] for w, f in clean_rows.items()
                   if int((f["SchoolHoliday"] == 1).sum()) >= r12.MIN_SCHOOL_ROWS}
    reference = r12.models(REFERENCE)
    clean, late, by_school, all_rows = (r12.gains(candidate_members(), reference, parts)
                                        for parts in (clean_rows, late_rows, school_rows, frames))
    pairs = [r12.mean(r12.gains(candidate_pair(m), r12.pair(REFERENCE, m), clean_rows)) for m in MEMBERS]
    checks = make_checks(clean, pairs, late, by_school, all_rows)
    passed = all(checks.values())
    kinds = {"winner_first_three": [f"{REFERENCE}_{m}" for m in MEMBERS], "winner_six": list(reference[0]),
             "xgbwin_three": [f"{ARM}_{m}" for m in MEMBERS]}
    alone = {name: float(np.mean([r3.rmspe(f["Sales"].to_numpy(), r3.log_mean([f[c].to_numpy() for c in columns]))
                                  for f in clean_rows.values()])) for name, columns in kinds.items()}
    return {"gate": GATE, "nn_weight": r7.NN_WEIGHT, "rounds": ROUNDS, "clean_gains": clean,
            "mean_clean_gain": r12.mean(clean), "days_20_48_gains": late, "school_holiday_gains": by_school,
            "all_rows_gains": all_rows, "mean_all_rows_gain": r12.mean(all_rows), "pair_mean_gains": pairs,
            "diagnostic_trees_alone_clean_rmspe": alone, "checks": checks, "PASS": passed,
            "chosen": ARM if passed else None}


def self_test() -> None:
    if len(FEATURES) != 33 or r12.ARMS[REFERENCE] != FEATURES:
        raise AssertionError("the arm must use round 12's 33 extra features")
    trees, networks = candidate_members()
    reference = r12.models(REFERENCE)
    if len(set(trees)) != 6 or sum(name.startswith(ARM) for name in trees) != 3 or networks != reference[1]:
        raise AssertionError("the candidate must have three models of each tree type and the same networks")
    for member in MEMBERS:
        ours, theirs = candidate_pair(member), r12.pair(REFERENCE, member)
        if ours[1] != theirs[1] or ours[0][0] != theirs[0][0] or ours[0][1] != f"{ARM}_{member}":
            raise AssertionError("the replicate pairs are not matched")
    good = {w: 0.0016 for w in WINDOWS}
    if not all(make_checks(good, [0.001] * 3, good, good, good).values()):
        raise AssertionError("a result that meets every rule was rejected")
    low = {w: 0.0014 for w in WINDOWS}
    if make_checks(low, [0.001] * 3, good, good, good)["mean_clean_gain"]:
        raise AssertionError("a gain below the gate was accepted")
    if make_checks({**good, "2014-07-31": -0.0001}, [0.001] * 3, good, good, good)["both_summer_windows_improve"]:
        raise AssertionError("a worse summer window was accepted")
    with_limit = {**os.environ, "OMP_NUM_THREADS": "4"}
    original = os.environ.copy()
    try:
        os.environ.update(with_limit)
        check_threads(32)
    except ValueError:
        pass
    else:
        raise AssertionError("a low thread limit was not rejected")
    finally:
        os.environ.clear()
        os.environ.update(original)
    print("SELF TEST PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("self-test", "tables", "compare-tables", "fit", "summarise"))
    parser.add_argument("--windows", nargs="+", choices=WINDOWS, default=list(WINDOWS), help="fit: windows to train")
    parser.add_argument("--check9", type=Path, help="compare-tables: round 9 tables copied from the round 12 run")
    parser.add_argument("--check12", type=Path, help="compare-tables: saved round 12 tables")
    parser.add_argument("--out", type=Path, help="fit and summarise: output folder")
    parser.add_argument("--cache", type=Path, help="fit: existing block cache (read only)")
    parser.add_argument("--extra9", type=Path, help="round 9's feature tables")
    parser.add_argument("--extra12", type=Path, help="round 12's feature tables")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--build-jobs", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="fit: 20 rounds; not a result")
    parser.add_argument("--full", type=Path, help="summarise: round 6 output folder")
    parser.add_argument("--nn", type=Path, help="summarise: round 7 output folder")
    parser.add_argument("--winner", type=Path, help="summarise: round 12 output folder")
    parser.add_argument("--test-csv", type=Path, help="summarise: real test.csv, used only for its list of stores")
    args = parser.parse_args()
    r6.check_design()
    if args.step == "self-test":
        self_test()
        return
    required = {"tables": ("extra9", "extra12"), "compare-tables": ("extra9", "extra12", "check9", "check12"),
                "fit": ("out", "cache", "extra9", "extra12"),
                "summarise": ("out", "full", "nn", "winner", "test_csv")}
    missing = [name for name in required[args.step] if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.step} needs: " + ", ".join("--" + name.replace("_", "-") for name in missing))
    if args.step == "tables":
        r9.build_extras(args.extra9, args.build_jobs)
        r12.build_tables(args.extra12, args.build_jobs)
    elif args.step == "compare-tables":
        compare_tables({"round 9": args.extra9, "round 12": args.extra12},
                       {"round 9": args.check9, "round 12": args.check12})
    elif args.step == "fit":
        check_threads(args.threads)
        run_fits(args.out, args.cache, args.extra9, args.extra12, args.windows, args.threads,
                 r6.SMOKE_TREES if args.smoke else ROUNDS)
    else:
        dirs = {"full": args.full, "nn": args.nn, "winner": args.winner}
        summary = summarise(dirs, args.out, args.test_csv)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1))
    print(f"ROUND13 {args.step.upper()} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
