"""Rossmann round 12: does replacing all six LightGBM models with better-informed ones improve the 70/30 blend?

Arms. Each replaces all six `full` LightGBM models; the six `nn` networks and their 0.3 weight do not change:
  rnine   six models with round 9's 14 growth and special-day features (its `both` arm)
  winner  six models with those 14 features plus the 19 winner-style features in round12_features.py
Training rows, LightGBM settings and weights do not change. Round 9's saved `both` models are `rnine` members 1-3.

Why this is a separate test: round 9 replaced only three of the six LightGBM models, and its `both` arm missed the
0.0015 gate by 0.000002, so it stays a FAIL. On clean rows, three `both` models alone cut LightGBM error from 0.10654 to
0.10219, which suggests testing a full replacement. Those results were known before these rules were written, and all
six windows have been used before. `rnine` is therefore a second look at a near miss, and every rule is at least as
strict as round 9's. No full-replacement blend score had been calculated when the rules were written.

Judged on round 9's CLEAN rows (test-like rows without Carnival week and 3 October) against the submitted blend.
An arm passes only if:
- its mean CLEAN gain is >= 0.0020, and at least 5 of 6 windows improve;
- both summer windows and both latest windows improve, each on its own;
- each of three replicate pairs (two LightGBM models and two networks on each side) has a positive mean CLEAN gain;
- the mean CLEAN gain is not negative on days 20-48, or on school-holiday days (averaged over windows that have at
  least 1,000 such rows; about half of the real test's open rows are school-holiday days);
- the mean score over all rows (all stores and all dates) does not get worse.
If both arms pass, use `rnine` unless `winner` has a mean CLEAN gain at least 0.0005 larger. Before a final retrain,
any winner must also be tested together with a round 11 winner, if there is one.
Weather is REALISED (hindsight). Development data stops at 2015-06-13. Nothing here is submitted.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import round3 as r3
import round4 as r4
import round6 as r6
import round7_nn as r7
import round8 as r8
import round9 as r9
import round9_features as rf
import round10 as r10
import round12_features as wf

WINDOWS = r6.WINDOWS
MEMBERS = r7.NETS
REUSED_MEMBERS = r8.MEMBERS
ARMS: dict[str, tuple[str, ...]] = {"rnine": r9.ARMS["both"], "winner": (*r9.ARMS["both"], *wf.WINNER_COLUMNS)}
GATE = 0.0020
MIN_WINDOWS = 5
COMPLEXITY_MARGIN = 0.0005
LATE_DAY = 20
MIN_SCHOOL_ROWS = 1000

_RAW: pd.DataFrame | None = None


def _init_worker() -> None:
    global _RAW
    _RAW = r7.load_raw()


def _build(job: tuple[str, str]) -> str:
    text, path = job
    if _RAW is None:
        raise RuntimeError("worker was not initialised")
    origin = pd.Timestamp(text)
    temporary = Path(path + ".tmp")
    wf.build_winner(_RAW, wf.query_rows(_RAW, origin), origin).to_pickle(temporary)
    temporary.replace(path)
    return text


def build_tables(folder: Path, jobs: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    origins = {pd.Timestamp(w) for w in WINDOWS}
    origins.update(o for w in WINDOWS for o in r3.training_origins(w, r6.DENSE.offsets))
    todo = [(str(o.date()), str(r9.extra_path(folder, o))) for o in sorted(origins)
            if not r9.extra_path(folder, o).exists()]
    if todo:
        with concurrent.futures.ProcessPoolExecutor(jobs, initializer=_init_worker) as pool:
            for _ in pool.map(_build, todo):
                pass
    print(f"winner tables ready: {len(origins)} needed, {len(todo)} built", flush=True)


def reuse_round9(out: Path, round9_out: Path) -> None:
    """Round 9's `both` models use the same rows, features, settings and seeds as `rnine` members 1-3."""
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for window in WINDOWS:
        for member in REUSED_MEMBERS:
            target = r3.prediction_path(out, window, "rnine", member)
            if not target.exists():
                shutil.copyfile(r3.prediction_path(round9_out, window, "both", member), target)


def run_fits(out: Path, cache: Path, extra9: Path, extra12: Path, threads: int, trees: int) -> None:
    features = r3.make_context(r3.load_raw()).features
    if any(len(set([*features, *extra])) != len(features) + len(extra) for extra in ARMS.values()):
        raise ValueError("feature names are repeated")
    for window in WINDOWS:
        pending = [(arm, m) for arm in ARMS for m in r10.pending_members(out, window, arm, MEMBERS)]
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
        for arm, member in pending:
            pred = r3.fit_predict("base", rows, hold, [*features, *ARMS[arm]], member, threads, trees)
            r10.save_predictions(out, window, arm, member, hold, pred)


def load_window(window: str, full_out: Path, nn_out: Path, out: Path, test_like: pd.DataFrame,
                school: pd.DataFrame) -> pd.DataFrame:
    frame = r7.load_window(window, full_out, nn_out, test_like)
    for arm in ARMS:
        for member in MEMBERS:
            part = pd.read_csv(r3.prediction_path(out, window, arm, member)).astype({"Sales": float})
            joined = frame.merge(part.rename(columns={"Prediction": f"{arm}_{member}"}),
                                 on=[*r3.KEYS, "Sales", "Horizon"], how="inner", validate="one_to_one")
            if len(joined) != len(part) or len(joined) != len(frame):
                raise ValueError(f"{window}/{arm}/{member}: scored rows or targets differ")
            frame = joined
    frame = frame.merge(school, on=r3.KEYS, how="left", validate="one_to_one")
    return frame.assign(Clean=frame["TestLike"] & ~r9.special_days(frame["Date"]))


def models(kind: str) -> r10.Members:
    return tuple(f"{kind}_{m}" for m in MEMBERS), tuple(f"nn_{n}" for n in r7.NETS)


def pair(kind: str, member: int) -> r10.Members:
    return (f"{kind}_{member}", f"{kind}_{member + 3}"), tuple(f"nn_{n}" for n in r7.PAIRS[member - 1])


def gains(candidate: r10.Members, reference: r10.Members, parts: dict[str, pd.DataFrame]) -> dict[str, float]:
    return {w: r3.rmspe(f["Sales"].to_numpy(), r10.blend(f, reference))
            - r3.rmspe(f["Sales"].to_numpy(), r10.blend(f, candidate)) for w, f in parts.items()}


def mean(values: dict[str, float]) -> float:
    return float(np.mean(list(values.values())))


def make_checks(clean: dict[str, float], pairs: list[float], late: dict[str, float], school: dict[str, float],
                all_rows: dict[str, float]) -> dict[str, bool]:
    checks = {
        "mean_clean_gain": mean(clean) >= GATE,
        "five_windows_improve": sum(g > 0 for g in clean.values()) >= MIN_WINDOWS,
        "both_summer_windows_improve": all(clean[w] > 0 for w in r6.SUMMER_WINDOWS),
        "both_latest_windows_improve": all(clean[w] > 0 for w in r8.LATEST_WINDOWS),
        "every_pair_gains": all(g > 0 for g in pairs),
        "days_20_48_not_worse": mean(late) >= 0,
        "school_holidays_not_worse": bool(school) and mean(school) >= 0,
        "all_rows_mean_not_worse": mean(all_rows) >= 0,
    }
    return {name: bool(value) for name, value in checks.items()}


def judge(arm: str, frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    clean_rows = {w: f[f["Clean"]] for w, f in frames.items()}
    late_rows = {w: f[f["Horizon"] >= LATE_DAY] for w, f in clean_rows.items()}
    school_rows = {w: f[f["SchoolHoliday"] == 1] for w, f in clean_rows.items()
                   if int((f["SchoolHoliday"] == 1).sum()) >= MIN_SCHOOL_ROWS}
    clean, late, school, all_rows = (gains(models(arm), models("full"), parts)
                                     for parts in (clean_rows, late_rows, school_rows, frames))
    pairs = [mean(gains(pair(arm, m), pair("full", m), clean_rows)) for m in r8.MEMBERS]
    checks = make_checks(clean, pairs, late, school, all_rows)
    trees_alone = {kind: float(np.mean([r3.rmspe(f["Sales"].to_numpy(), r3.log_mean(
        [f[c].to_numpy() for c in models(kind)[0]])) for f in clean_rows.values()])) for kind in ("full", arm)}
    return {"clean_gains": clean, "mean_clean_gain": mean(clean), "days_20_48_gains": late,
            "school_holiday_gains": school, "all_rows_gains": all_rows, "mean_all_rows_gain": mean(all_rows),
            "pair_mean_gains": pairs, "diagnostic_lightgbm_alone_clean_rmspe": trees_alone,
            "checks": checks, "PASS": all(checks.values())}


def choose(results: dict[str, dict[str, object]]) -> str | None:
    chosen: str | None = None
    for arm in ARMS:
        if results[arm]["PASS"] and (chosen is None or float(results[arm]["mean_clean_gain"])
                                     >= float(results[chosen]["mean_clean_gain"]) + COMPLEXITY_MARGIN):
            chosen = arm
    return chosen


def summarise(out: Path, full_out: Path, nn_out: Path, test_csv: Path) -> dict[str, object]:
    test_like = r7.test_like_keys(test_csv)
    school = r7.load_raw()[[*r3.KEYS, "SchoolHoliday"]]
    school = school.assign(Date=school["Date"].dt.strftime("%Y-%m-%d"))
    frames = {w: load_window(w, full_out, nn_out, out, test_like, school) for w in WINDOWS}
    results = {arm: judge(arm, frames) for arm in ARMS}
    return {"gate": GATE, "nn_weight": r7.NN_WEIGHT, "results": results, "chosen": choose(results)}


def self_test() -> None:
    if len(ARMS["rnine"]) != 14 or len(wf.WINNER_COLUMNS) != 19 or set(ARMS["rnine"]) & set(wf.WINNER_COLUMNS):
        raise AssertionError("the arms have the wrong features")
    if models("full")[0] != r8.REFERENCE:
        raise AssertionError("the reference models are wrong")
    good = {w: 0.0021 for w in WINDOWS}
    if not all(make_checks(good, [0.001] * 3, good, good, good).values()):
        raise AssertionError("a result that meets every rule was rejected")
    failing = {
        "mean_clean_gain": make_checks({w: 0.0019 for w in WINDOWS}, [0.001] * 3, good, good, good),
        "both_latest_windows_improve": make_checks({**good, WINDOWS[-1]: -0.0001}, [0.001] * 3, good, good, good),
        "school_holidays_not_worse": make_checks(good, [0.001] * 3, good, {}, good),
    }
    if any(checks[name] for name, checks in failing.items()):
        raise AssertionError("a result that breaks a rule was accepted")
    made_up = {"rnine": (True, 0.0022), "winner": (True, 0.0026)}
    results = {arm: {"PASS": passed, "mean_clean_gain": gain} for arm, (passed, gain) in made_up.items()}
    if choose(results) != "rnine" or choose({**results, "winner": {"PASS": True, "mean_clean_gain": 0.003}}) != "winner":
        raise AssertionError("the arm choice rule is wrong")
    wf.self_test(r7.load_raw())
    print("SELF TEST PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("self-test", "fit", "summarise"))
    parser.add_argument("--out", type=Path, help="output folder; not needed for self-test")
    parser.add_argument("--cache", type=Path, help="fit: existing block cache (read only)")
    parser.add_argument("--extra9", type=Path, help="fit: round 9's feature tables (read only)")
    parser.add_argument("--extra12", type=Path, help="fit: folder for the new feature tables")
    parser.add_argument("--round9", type=Path, help="fit: round 9 output folder, to reuse its `both` predictions")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="20 trees and no reused predictions; not a result")
    parser.add_argument("--full", type=Path, help="summarise: round 6 output folder")
    parser.add_argument("--nn", type=Path, help="summarise: round 7 output folder")
    parser.add_argument("--test-csv", type=Path, help="summarise: real test.csv, used only for its list of stores")
    args = parser.parse_args()
    r6.check_design()
    if args.step == "self-test":
        self_test()
        return
    required = {"fit": ("out", "cache", "extra9", "extra12", *(() if args.smoke else ("round9",))),
                "summarise": ("out", "full", "nn", "test_csv")}
    missing = [name for name in required[args.step] if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.step} needs: " + ", ".join("--" + name.replace("_", "-") for name in missing))
    if args.step == "fit":
        build_tables(args.extra12, args.build_jobs)
        if not args.smoke:
            reuse_round9(args.out, args.round9)
        run_fits(args.out, args.cache, args.extra9, args.extra12, args.threads,
                 r6.SMOKE_TREES if args.smoke else r6.LGB_TREES)
    else:
        summary = summarise(args.out, args.full, args.nn, args.test_csv)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1))
    print(f"ROUND12 {args.step.upper()} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
