"""Rossmann round 11: do recent-sales inputs or summer-holiday timing improve the networks in the 70/30 blend?

Arms (six networks each, replacing the six `nn` networks; the six `full` LightGBM models and the 0.3 weight stay fixed):
  summer  adds two categories: weeks since the state's summer holidays started, and weeks until they end
  recent  adds round 9's ten growth inputs, the store's mean log sales over the last 28 and 56 days, the forecast
          distance and three missing-value flags
  both    adds all of these inputs

How `recent` avoids an easier training task: its inputs describe sales up to a forecast origin, not up to the day before
the target. For a window starting after W, the training origins are W-16, W-32, W-48 and so on, back to March 2013.
Each target date then has three possible origins: 1-16, 17-32 and 33-48 days earlier. Each network picks one of the
three at random for each training row, using a fixed seed, so training covers the same 1-48-day distances as the
forecast. Scored rows use W itself. Dates without a usable origin (early 2013) get zeros and a missing-value flag. Round
7's store averages still use all training dates up to W, as before; they are not calculated separately for each origin.

Judged on round 9's CLEAN rows (test-like rows without Carnival week and 3 October). These ideas came after error
analysis and outside suggestions, and all six windows have been used before. Rules fixed before any round 11 fit.
An arm passes only if:
- its mean CLEAN gain is >= 0.0015, at least 4 of 6 windows improve, and both summer windows improve;
- its mean gain over the two latest windows is positive;
- each of three replicate pairs (two LightGBM models and two networks on each side) has a positive mean CLEAN gain;
- the mean score over all rows (all stores and all dates) does not get worse.
If several arms pass, start with the first in the order summer, recent, both. Move to a later arm only if its mean
CLEAN gain is at least 0.0005 larger. Gains on days 20-48 and on school-holiday rows are diagnostics and can never
pass. If rounds 8-10 also have a winner, test the combination before using it.
Weather is REALISED (hindsight). Development data stops at 2015-06-13. Nothing here is submitted.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import round3 as r3
import round6 as r6
import round7_nn as r7
import round8 as r8
import round9 as r9
import round9_features as rf
import round10 as r10

WINDOWS = r6.WINDOWS
GRID_DAYS = r8.BUCKET_DAYS
BUCKETS = len(r8.BUCKETS)
GRID_START = pd.Timestamp("2013-03-01")
CONTEXT_SEED = 20261130
LOG_CENTRE = 8.7
LOG_COLUMNS = ("ExpectedLog364", "RecentLog28", "RecentLog56")
CHANGE_COLUMNS = tuple(c for c in rf.GROWTH_COLUMNS if c not in LOG_COLUMNS)
FLAG_COLUMNS = ("ExpectedLog364", "StoreYoY56", "RecentLog56")
WEEKS_BEFORE, WEEKS_AFTER = 4, 10
CATEGORIES = {**r7.CATEGORIES, "SummerStartWeek": (WEEKS_BEFORE + WEEKS_AFTER + 1, 6),
              "SummerEndWeek": (WEEKS_BEFORE + WEEKS_AFTER + 1, 6)}
ARMS: dict[str, tuple[bool, bool]] = {"summer": (False, True), "recent": (True, False), "both": (True, True)}
GATE = 0.0015
COMPLEXITY_MARGIN = 0.0005
LATE_DAY = 20


def grid_origins(window: str) -> list[pd.Timestamp]:
    """Training origins every 16 days, from 16 days before the window origin back to March 2013."""
    origin = pd.Timestamp(window) - pd.Timedelta(days=GRID_DAYS)
    count = (origin - GRID_START).days // GRID_DAYS + 1
    return sorted(origin - pd.Timedelta(days=GRID_DAYS * step) for step in range(count))


def build_recent(raw: pd.DataFrame, query: pd.DataFrame, states: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Round 9's growth features plus recent log sales, all calculated from sales up to the origin."""
    growth = rf.build_extra(raw, query, states, origin)[[*r3.KEYS, "Horizon", *rf.GROWTH_COLUMNS]]
    history = rf.open_history(raw, states, origin)

    def recent_log(days: int) -> pd.Series:
        grouped = history[history["Date"] > origin - pd.Timedelta(days=days)].groupby("Store")["LogSales"]
        return grouped.mean().where(grouped.size() >= days // 4)

    levels = pd.DataFrame({"RecentLog28": recent_log(28), "RecentLog56": recent_log(56)}).astype("float32")
    return growth.merge(levels, left_on="Store", right_index=True, how="left", validate="many_to_one")


_DATA: tuple[pd.DataFrame, pd.DataFrame] | None = None


def _init_worker() -> None:
    global _DATA
    _DATA = (r7.load_raw(), r9.load_states())


def _build(job: tuple[str, str]) -> str:
    text, path = job
    if _DATA is None:
        raise RuntimeError("worker was not initialised")
    raw, states = _DATA
    origin = pd.Timestamp(text)
    temporary = Path(path + ".tmp")
    build_recent(raw, rf.query_rows(raw, origin), states, origin).to_pickle(temporary)
    temporary.replace(path)
    return text


def build_tables(folder: Path, jobs: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    origins = {pd.Timestamp(w) for w in WINDOWS} | {o for w in WINDOWS for o in grid_origins(w)}
    todo = [(str(o.date()), str(r9.extra_path(folder, o))) for o in sorted(origins)
            if not r9.extra_path(folder, o).exists()]
    if todo:
        with concurrent.futures.ProcessPoolExecutor(jobs, initializer=_init_worker) as pool:
            for _ in pool.map(_build, todo):
                pass
    print(f"recent-sales tables ready: {len(origins)} needed, {len(todo)} built", flush=True)


def join_contexts(tables: list[pd.DataFrame], window: str) -> pd.DataFrame:
    """Training contexts dated up to the window origin, checked for duplicates, gaps and late origins."""
    origin = pd.Timestamp(window)
    contexts = pd.concat(tables, ignore_index=True)
    contexts = contexts[contexts["Date"] <= origin]
    horizon = contexts["Horizon"].astype(int)
    if not horizon.between(1, r3.HORIZON).all():
        raise ValueError(f"{window}: a training context is not 1-48 days ahead")
    made_at = contexts["Date"] - pd.to_timedelta(horizon, unit="D")
    if made_at.max() > origin - pd.Timedelta(days=GRID_DAYS):
        raise ValueError(f"{window}: a training context uses a late origin")
    contexts = contexts.assign(Bucket=(horizon - 1) // GRID_DAYS)
    if contexts.duplicated([*r3.KEYS, "Bucket"]).any():
        raise ValueError(f"{window}: a date has two contexts in one bucket")
    complete = contexts[contexts["Date"] > made_at.min() + pd.Timedelta(days=r3.HORIZON)]
    if not complete.groupby(r3.KEYS).size().eq(BUCKETS).all():
        raise ValueError(f"{window}: a date is missing a context")
    return contexts


def to_inputs(keys: pd.DataFrame, context: pd.DataFrame) -> np.ndarray:
    """Network inputs in `keys` order; rows without a context get zeros, including zero flags."""
    frame = keys[r3.KEYS].merge(context, on=r3.KEYS, how="left", validate="one_to_one")
    if len(frame) != len(keys):
        raise ValueError("joining contexts changed the number of rows")
    parts = [(frame[list(LOG_COLUMNS)] - LOG_CENTRE).fillna(0.0), frame[list(CHANGE_COLUMNS)].clip(-1, 1).fillna(0.0),
             frame[["Horizon"]].fillna(0.0) / r3.HORIZON, frame[list(FLAG_COLUMNS)].notna()]
    return np.hstack([part.to_numpy("float32") for part in parts])


def recent_inputs(table: r7.Table, folder: Path, window: str, net: int) -> np.ndarray:
    origin = pd.Timestamp(window)
    contexts = join_contexts([pd.read_pickle(r9.extra_path(folder, o)) for o in grid_origins(window)], window)
    choices = np.random.default_rng([CONTEXT_SEED, net]).integers(0, BUCKETS, size=len(table.keys))
    options = np.stack([to_inputs(table.keys, contexts[contexts["Bucket"] == b].drop(columns="Bucket"))
                        for b in range(BUCKETS)])
    training = options[choices, np.arange(len(table.keys))]
    forecast = to_inputs(table.keys, pd.read_pickle(r9.extra_path(folder, origin)))
    if not (forecast[table.is_hold, len(LOG_COLUMNS) + len(CHANGE_COLUMNS)] > 0).all():
        raise ValueError(f"{window}: a scored row has no context")
    return np.where(table.is_hold[:, None], forecast, training)


def summer_categories(keys: pd.DataFrame, states: pd.DataFrame, holidays: pd.DataFrame) -> np.ndarray:
    frame = keys[r3.KEYS].assign(Year=keys["Date"].dt.year).merge(states, on="Store", how="left",
                                                                  validate="many_to_one")
    frame = frame.merge(holidays, on=["State", "Year"], how="left", validate="many_to_one")
    if len(frame) != len(keys) or frame[["Start", "End"]].isna().any().any():
        raise ValueError("summer-holiday dates are missing")
    since_start = (frame["Date"] - frame["Start"]).dt.days // 7
    until_end = (frame["End"] - frame["Date"]).dt.days // 7
    weeks = pd.DataFrame({"Start": since_start, "End": until_end}).clip(-WEEKS_BEFORE, WEEKS_AFTER) + WEEKS_BEFORE
    return weeks.to_numpy("int64")


def load_holidays() -> pd.DataFrame:
    return pd.read_csv(r3.ROOT / "external" / "summer_holidays.csv", parse_dates=["Start", "End"])


def run_networks(out: Path, extra: Path, device: str, epochs: int) -> None:
    raw, refs, states, holidays = r7.load_raw(), r7.load_references(), r9.load_states(), load_holidays()
    for window in WINDOWS:
        pending = [(arm, net) for arm in ARMS for net in r10.pending_members(out, window, arm, r7.NETS)]
        if not pending:
            continue
        origin = pd.Timestamp(window)
        table = r7.build_table(raw, refs, origin)
        with_summer = replace(table, cats=np.hstack([table.cats, summer_categories(table.keys, states, holidays)]))
        hold = table.keys[table.is_hold].reset_index(drop=True).assign(Sales=table.sales[table.is_hold])
        hold = hold.assign(Horizon=(hold["Date"] - origin).dt.days)
        if not hold["Horizon"].between(1, r3.HORIZON).all():
            raise ValueError("a scored row falls outside its window")
        for arm, net in pending:
            use_recent, use_summer = ARMS[arm]
            data = with_summer if use_summer else table
            nums = np.hstack([data.nums, recent_inputs(data, extra, window, net)]) if use_recent else data.nums
            with patch.object(r7, "CATEGORIES", CATEGORIES if use_summer else r7.CATEGORIES):
                pred = r7.train_and_predict(data.cats, nums, data.sales, data.is_train, data.is_hold, net, epochs,
                                            device)
            r10.save_predictions(out, window, arm, net, hold, pred)


def load_window(window: str, full_out: Path, nn_out: Path, out: Path, test_like: pd.DataFrame,
                school: pd.DataFrame) -> pd.DataFrame:
    frame = r7.load_window(window, full_out, nn_out, test_like)
    for arm in ARMS:
        for net in r7.NETS:
            part = pd.read_csv(r3.prediction_path(out, window, arm, net)).astype({"Sales": float})
            joined = frame.merge(part.rename(columns={"Prediction": f"{arm}_{net}"}),
                                 on=[*r3.KEYS, "Sales", "Horizon"], how="inner", validate="one_to_one")
            if len(joined) != len(part) or len(joined) != len(frame):
                raise ValueError(f"{window}/{arm}/{net}: scored rows or targets differ")
            frame = joined
    frame = frame.merge(school, on=r3.KEYS, how="left", validate="one_to_one")
    return frame.assign(Clean=frame["TestLike"] & ~r9.special_days(frame["Date"]))


def judge(arm: str, frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    def members(kind: str) -> r10.Members:
        return r8.REFERENCE, tuple(f"{kind}_{n}" for n in r7.NETS)

    def pair(kind: str, member: int) -> r10.Members:
        return (f"full_{member}", f"full_{member + 3}"), tuple(f"{kind}_{n}" for n in r7.PAIRS[member - 1])

    def gains(candidate: r10.Members, reference: r10.Members, parts: dict[str, pd.DataFrame]) -> dict[str, float]:
        return {w: r3.rmspe(f["Sales"].to_numpy(), r10.blend(f, reference))
                - r3.rmspe(f["Sales"].to_numpy(), r10.blend(f, candidate)) for w, f in parts.items()}

    def mean(values: dict[str, float]) -> float:
        return float(np.mean(list(values.values())))

    clean_rows = {w: f[f["Clean"]] for w, f in frames.items()}
    clean = gains(members(arm), members("nn"), clean_rows)
    all_rows = gains(members(arm), members("nn"), frames)
    pairs = [mean(gains(pair(arm, m), pair("nn", m), clean_rows)) for m in r8.MEMBERS]
    latest = float(np.mean([clean[w] for w in r8.LATEST_WINDOWS]))
    checks = {
        "mean_clean_gain": mean(clean) >= GATE,
        "four_windows_improve": sum(g > 0 for g in clean.values()) >= 4,
        "both_summer_windows_improve": all(clean[w] > 0 for w in r6.SUMMER_WINDOWS),
        "latest_windows_mean_gain_positive": latest > 0,
        "every_pair_gains": all(g > 0 for g in pairs),
        "all_rows_mean_not_worse": mean(all_rows) >= 0,
    }
    late = gains(members(arm), members("nn"), {w: f[f["Horizon"] >= LATE_DAY] for w, f in clean_rows.items()})
    school_rows = {w: f[f["SchoolHoliday"] == 1] for w, f in clean_rows.items() if (f["SchoolHoliday"] == 1).any()}
    alone = {kind: float(np.mean([r3.rmspe(f["Sales"].to_numpy(), r3.log_mean(
        [f[f"{kind}_{n}"].to_numpy() for n in r7.NETS])) for f in clean_rows.values()])) for kind in ("nn", arm)}
    return {"clean_gains": clean, "mean_clean_gain": mean(clean), "all_rows_gains": all_rows,
            "mean_all_rows_gain": mean(all_rows), "latest_windows_mean_gain": latest, "pair_mean_gains": pairs,
            "diagnostic_days_20_48_gains": late,
            "diagnostic_school_holiday_gains": gains(members(arm), members("nn"), school_rows),
            "diagnostic_networks_alone_clean_rmspe": alone,
            "checks": {k: bool(v) for k, v in checks.items()}, "PASS": bool(all(checks.values()))}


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
    """Check leaks at past origins, context rules, input alignment, holiday weeks and the arm choice."""
    raw, states = r7.load_raw(), r9.load_states()
    raw = raw[raw["Store"] <= 60].reset_index(drop=True)
    window = "2014-06-13"
    for origin in (grid_origins(window)[6], grid_origins(window)[-1], pd.Timestamp(window)):
        future = raw["Date"] > origin
        poisoned = raw.assign(Sales=raw["Sales"].where(~future, raw["Sales"] * 3 + 17))
        past = raw.assign(Sales=raw["Sales"].where(future | raw["Date"].le(origin - pd.Timedelta(days=28)),
                                                   raw["Sales"] * 2))
        clean, dirty, changed = (build_recent(r, rf.query_rows(r, origin), states, origin)
                                 for r in (raw, poisoned, past))
        if not clean.equals(dirty) or clean.equals(changed):
            raise AssertionError(f"{origin.date()}: the leak test failed")
    tables = [build_recent(raw, rf.query_rows(raw, o), states, o) for o in grid_origins(window)]
    contexts = join_contexts(tables, window)
    for bad in (tables[:-1] + [tables[-1]] * 2, tables[:4] + tables[5:],
                [*tables, build_recent(raw, rf.query_rows(raw, pd.Timestamp("2014-06-05")), states,
                                       pd.Timestamp("2014-06-05"))]):
        try:
            join_contexts(bad, window)
        except ValueError:
            continue
        raise AssertionError("a duplicate, gap or late origin was not rejected")
    near = contexts[contexts["Bucket"] == 0].drop(columns="Bucket")
    keys = near[r3.KEYS].sample(frac=1.0, random_state=1).reset_index(drop=True)
    horizon_column = len(LOG_COLUMNS) + len(CHANGE_COLUMNS)
    expected = keys.merge(near, on=r3.KEYS, how="left")["Horizon"].to_numpy() / r3.HORIZON
    if not np.allclose(to_inputs(keys, near)[:, horizon_column], expected):
        raise AssertionError("network inputs are out of order")
    if np.any(to_inputs(keys.assign(Store=9999).drop_duplicates(r3.KEYS), near)):
        raise AssertionError("rows without a context must be all zeros")

    sample = pd.DataFrame({"Store": 1, "Date": pd.to_datetime(["2015-06-28", "2015-06-29", "2015-07-06", "2015-08-11",
                                                               "2015-08-12", "2015-12-01"])})
    north = pd.DataFrame({"Store": [1], "State": ["NW"]})
    weeks = summer_categories(sample, north, load_holidays()).tolist()
    if weeks != [[3, 10], [4, 10], [5, 9], [10, 4], [10, 3], [14, 0]]:
        raise AssertionError(f"summer-holiday weeks are wrong: {weeks}")
    made_up = {"summer": (True, 0.0020), "recent": (True, 0.0022), "both": (True, 0.0030)}
    results = {arm: {"PASS": passed, "mean_clean_gain": gain} for arm, (passed, gain) in made_up.items()}
    if choose(results) != "both" or choose({**results, "both": {"PASS": False, "mean_clean_gain": 1.0}}) != "summer":
        raise AssertionError("the arm choice rule is wrong")
    print("SELF TEST PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("self-test", "fit", "summarise"))
    parser.add_argument("--out", type=Path, help="output folder; not needed for self-test")
    parser.add_argument("--extra", type=Path, help="fit: folder for the recent-sales tables")
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="1 epoch per network; not a result")
    parser.add_argument("--full", type=Path, help="summarise: round 6 output folder")
    parser.add_argument("--nn", type=Path, help="summarise: round 7 output folder")
    parser.add_argument("--test-csv", type=Path, help="summarise: real test.csv, used only for its list of stores")
    args = parser.parse_args()
    r6.check_design()
    if args.step == "self-test":
        self_test()
        return
    required = {"fit": ("out", "extra"), "summarise": ("out", "full", "nn", "test_csv")}
    missing = [name for name in required[args.step] if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.step} needs: " + ", ".join("--" + name.replace("_", "-") for name in missing))
    if args.step == "fit":
        build_tables(args.extra, args.build_jobs)
        run_networks(args.out, args.extra, args.device, 1 if args.smoke else r7.EPOCHS)
    else:
        summary = summarise(args.out, args.full, args.nn, args.test_csv)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1))
    print(f"ROUND11 {args.step.upper()} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
