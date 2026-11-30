"""Rossmann round 15, the last round: models without the latest month, and the final recipe without weather.

1. `gap` (a pass/fail test). Three LightGBM models use round 12's 135 features, but every sales-based feature stops 28
   days before the forecast origin. They replace `winner` seeds 4-6 in the 0.09983 blend. Training blocks have the same
   28-day gap, so training and forecasting match. Training targets still run up to the window origin. Settings, weights
   and rows are otherwise unchanged. This follows the month-ahead idea in the 2015 winner's write-up. The models are
   meant to rely less on recent sales levels; adding a different kind of information use is the reason for this test.
   The rules are exactly round 13's: mean CLEAN gain >= 0.0015; at least 5 of 6 windows improve, including each summer
   window and each latest window; all three replicate pairs improve; days 20-48, school holidays and the all-rows mean
   do not get worse.
2. `nowx` (a report with no pass or fail). All six LightGBM models and six networks are refitted without the 12 weather
   inputs. The state stays. This shows how much of the validation score depends on REALISED (hindsight) weather.

Rules were written before any round 15 fit. All six windows have been used before. Development data stops at
2015-06-13. This is the last round: do not change a setting and try again. Nothing here is submitted.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
from collections.abc import Iterator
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
import round12 as r12
import round12_features as wf
import round13 as r13

WINDOWS = r6.WINDOWS
GAP_DAYS, BASE_HORIZON = 28, 48
GAP = pd.Timedelta(days=GAP_DAYS)
EXTRAS = r12.ARMS["winner"]
TREE_WEATHER = 12
NET_WEATHER = ("Max_TemperatureC", "Mean_TemperatureC", "Min_TemperatureC", "Humidity", "Wind", "Rainfall", "Cloud")
TEST_STORES = 60


@contextlib.contextmanager
def wide_horizon() -> Iterator[None]:
    """Feature code reads round3.HORIZON. Only feature building may see the longer horizon."""
    r3.HORIZON = BASE_HORIZON + GAP_DAYS
    try:
        yield
    finally:
        r3.HORIZON = BASE_HORIZON


def build_gap_rows(ctx: r3.Context, raw: pd.DataFrame, states: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """The 48 days after `origin`, with features made as of 28 days before it. Horizon counts from that earlier day."""
    info = origin - GAP
    with wide_horizon():
        block = r3.build_block(ctx, info)
        tables = (rf.build_extra(raw, rf.query_rows(raw, info), states, info),
                  wf.build_winner(raw, wf.query_rows(raw, info), info))
    block = block[block["Horizon"] > GAP_DAYS].reset_index(drop=True)
    for table in tables:
        merged = block.merge(table.assign(Matched=True), on=r9.JOIN_KEYS, how="left", validate="one_to_one")
        if len(merged) != len(block) or not merged["Matched"].eq(True).all():
            raise ValueError(f"{origin.date()}: some rows have no extra features")
        block = merged.drop(columns="Matched")
    if not (block["Date"] - origin).dt.days.between(1, BASE_HORIZON).all():
        raise ValueError(f"{origin.date()}: wrong forecast dates")
    return block


_WORKER: tuple[r3.Context, pd.DataFrame, pd.DataFrame] | None = None


def _init_worker() -> None:
    global _WORKER
    _WORKER = (r3.make_context(r3.load_raw()), r7.load_raw(), r9.load_states())


def _build(job: tuple[str, str]) -> str:
    if _WORKER is None:
        raise RuntimeError("worker was not initialised")
    text, path = job
    temporary = Path(path + ".tmp")
    build_gap_rows(*_WORKER, pd.Timestamp(text)).to_pickle(temporary)
    temporary.replace(path)
    return text


def build_tables(folder: Path, jobs: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    origins = {pd.Timestamp(w) for w in WINDOWS}
    origins.update(o for w in WINDOWS for o in r3.training_origins(w, r6.DENSE.offsets))
    todo = [(str(o.date()), str(r3.block_path(folder, o))) for o in sorted(origins)
            if not r3.block_path(folder, o).exists()]
    with concurrent.futures.ProcessPoolExecutor(jobs, initializer=_init_worker) as pool:
        for _ in pool.map(_build, todo):
            pass
    print(f"gap tables ready: {len(origins)} needed, {len(todo)} built", flush=True)


def tree_columns() -> tuple[list[str], list[str]]:
    import build_cache

    features = [*r3.make_context(r3.load_raw()).features, *EXTRAS]
    weather = build_cache.weather_features(r3.ROOT)[2]
    without = [c for c in features if c not in weather]
    if len(set(features)) != 135 or len(without) != 135 - TREE_WEATHER:
        raise ValueError("expected 135 features, 12 of them weather")
    return features, without


def fit_gap(out: Path, tables: Path, windows: list[str], threads: int, trees: int) -> None:
    features, _ = tree_columns()
    for window in windows:
        pending = r10.pending_members(out, window, "gap", r8.MEMBERS)
        if not pending:
            continue
        rows = r4.training_rows(tables, window, r6.DENSE)
        hold = r3.load_blocks(tables, [pd.Timestamp(window)])
        hold = hold[hold["Sales"] > 0].reset_index(drop=True)
        for member in pending:
            pred = r3.fit_predict("base", rows, hold, features, member, threads, trees)
            r10.save_predictions(out, window, "gap", member, hold.assign(Horizon=hold["Horizon"] - GAP_DAYS), pred)


def fit_no_weather(out: Path, cache: Path, extra9: Path, extra12: Path, windows: list[str], threads: int,
                   trees: int) -> None:
    _, columns = tree_columns()
    for window in windows:
        pending = r10.pending_members(out, window, "nowx", r12.MEMBERS)
        if not pending:
            continue
        origin, origins = pd.Timestamp(window), r3.training_origins(window, r6.DENSE.offsets)
        rows = r9.add_extras(r9.add_extras(r4.training_rows(cache, window, r6.DENSE), extra9, origins), extra12, origins)
        hold = r3.load_blocks(cache, [origin])
        hold = hold[hold["Sales"] > 0].reset_index(drop=True)
        hold = r9.add_extras(r9.add_extras(hold, extra9, [origin]), extra12, [origin])
        for member in pending:
            pred = r3.fit_predict("base", rows, hold, columns, member, threads, trees)
            r10.save_predictions(out, window, "nowx", member, hold, pred)


def load_references() -> r7.References:
    """Round 7's inputs with zero Trends; the chosen `nn` networks never use Trends."""
    import build_cache

    names, weather, _ = build_cache.weather_features(r3.ROOT)
    states = r9.load_states()
    index = pd.MultiIndex.from_product([sorted(states["State"].unique()), sorted(weather["Date"].unique())],
                                       names=["State", "Date"])
    trends = pd.DataFrame({"TrendState": 0.0, "TrendDE": 0.0}, index=index).reset_index()
    return r7.References(pd.read_csv(r3.ROOT / "data" / "store.csv"), states, names, weather, trends)


def table_without_weather(raw: pd.DataFrame, refs: r7.References, origin: pd.Timestamp) -> r7.Table:
    original = r7.numeric_columns

    def trimmed(*args: object) -> tuple[pd.DataFrame, pd.DataFrame]:
        numeric, trends = original(*args)
        drop = [c for c in numeric.columns if c in NET_WEATHER or c.startswith("Weather_")]
        if len(drop) != TREE_WEATHER:
            raise ValueError(f"expected 12 weather inputs, found {len(drop)}")
        return numeric.drop(columns=drop), trends

    r7.numeric_columns = trimmed
    try:
        return r7.build_table(raw, refs, origin)
    finally:
        r7.numeric_columns = original


def fit_nets(out: Path, windows: list[str], device: str, epochs: int, members: tuple[int, ...]) -> None:
    raw, refs = r7.load_raw(), load_references()
    for window in windows:
        pending = r10.pending_members(out, window, "nnnowx", members)
        if not pending:
            continue
        origin = pd.Timestamp(window)
        table = table_without_weather(raw, refs, origin)
        hold = table.keys[table.is_hold].reset_index(drop=True).assign(Sales=table.sales[table.is_hold])
        hold = hold.assign(Horizon=(hold["Date"] - origin).dt.days)
        for member in pending:
            pred = r7.train_and_predict(table.cats, table.nums, table.sales, table.is_train, table.is_hold, member,
                                        epochs, device)
            r10.save_predictions(out, window, "nnnowx", member, hold, pred)


def no_weather_report(dirs: dict[str, Path], out: Path, test_csv: Path) -> dict[str, object]:
    test_like = r7.test_like_keys(test_csv)
    school = r7.load_raw()[[*r3.KEYS, "SchoolHoliday"]]
    school = school.assign(Date=school["Date"].dt.strftime("%Y-%m-%d"))
    candidate = (tuple(f"nowx_{m}" for m in r12.MEMBERS), tuple(f"nnnowx_{m}" for m in r12.MEMBERS))
    result: dict[str, dict[str, dict[str, float]]] = {
        rows: {"with_weather": {}, "without_weather": {}} for rows in ("clean", "all")}
    for window in WINDOWS:
        frame = r12.load_window(window, dirs["full"], dirs["nn"], dirs["winner"], test_like, school)
        for kind in ("nowx", "nnnowx"):
            for member in r12.MEMBERS:
                part = pd.read_csv(r3.prediction_path(out, window, kind, member)).astype({"Sales": float})
                joined = frame.merge(part.rename(columns={"Prediction": f"{kind}_{member}"}),
                                     on=[*r3.KEYS, "Sales", "Horizon"], how="inner", validate="one_to_one")
                if len(joined) != len(part) or len(joined) != len(frame):
                    raise ValueError(f"{window}/{kind}/{member}: scored rows or targets differ")
                frame = joined
        for rows, part in (("clean", frame[frame["Clean"]]), ("all", frame)):
            for name, members in (("with_weather", r12.models("winner")), ("without_weather", candidate)):
                result[rows][name][window] = r3.rmspe(part["Sales"].to_numpy(), r10.blend(part, members))
    means = {rows: {name: r12.mean(values) for name, values in names.items()} for rows, names in result.items()}
    return {"rmspe": result, "means": means,
            "clean_cost_of_no_weather": means["clean"]["without_weather"] - means["clean"]["with_weather"]}


def self_test() -> None:
    r13.self_test()
    tree_columns()
    raw = r3.load_raw(list(range(1, TEST_STORES + 1)))
    states = r9.load_states()
    for text in ("2013-07-09", "2014-07-31", "2015-04-26"):
        origin = pd.Timestamp(text)
        info = origin - GAP
        hidden, recent = raw["Date"].gt(info), raw["Date"].le(info) & raw["Date"].gt(info - GAP)
        poisoned = raw.assign(Sales=raw["Sales"].where(~hidden, raw["Sales"] * 3 + 17),
                              Customers=raw["Customers"].where(~hidden, raw["Customers"] * 2 + 5))
        past = raw.assign(Sales=raw["Sales"].where(~recent, raw["Sales"] * 2))
        clean, dirty, changed = (
            build_gap_rows(r3.make_context(r), r.assign(StateHoliday=r["StateHoliday"].astype(str)), states, origin)
            .drop(columns=["Sales", "Customers"]) for r in (raw, poisoned, past))
        if not clean.equals(dirty) or clean.equals(changed):
            raise AssertionError(f"{text}: the leak test failed")
        if r3.HORIZON != BASE_HORIZON or clean["Horizon"].min() <= GAP_DAYS:
            raise AssertionError("the horizon is wrong")
        print(f"{text}: sales after {info.date()} change no input ({len(clean)} rows)", flush=True)
    full = r7.build_table(r7.load_raw(list(range(1, 11))), load_references(), pd.Timestamp("2014-07-31"))
    trimmed = table_without_weather(r7.load_raw(list(range(1, 11))), load_references(), pd.Timestamp("2014-07-31"))
    if full.nums.shape[1] - trimmed.nums.shape[1] != TREE_WEATHER or not np.array_equal(full.cats, trimmed.cats):
        raise AssertionError("the no-weather network table is wrong")
    print("ROUND15 SELF TEST PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("self-test", "tables", "gap", "nowx", "nets", "summarise"))
    parser.add_argument("--windows", nargs="+", choices=WINDOWS, default=list(WINDOWS))
    for name in ("out", "tables", "cache", "extra9", "extra12", "full", "nn", "winner", "test-csv", "root"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="tiny training; not a result")
    args = parser.parse_args()
    if args.root is not None:
        r3.ROOT = args.root
    r6.check_design()
    trees = r6.SMOKE_TREES if args.smoke else r6.LGB_TREES
    if args.step == "self-test":
        self_test()
    elif args.step == "tables":
        build_tables(args.tables, args.jobs)
    elif args.step == "gap":
        fit_gap(args.out, args.tables, args.windows, args.threads, trees)
    elif args.step == "nowx":
        fit_no_weather(args.out, args.cache, args.extra9, args.extra12, args.windows, args.threads, trees)
    elif args.step == "nets":
        fit_nets(args.out, args.windows, args.device, 1 if args.smoke else r7.EPOCHS, (1,) if args.smoke else r12.MEMBERS)
    else:
        dirs = {"full": args.full, "nn": args.nn, "winner": args.winner}
        r13.ARM = "gap"  # reuse round 13's scoring and rules; its diagnostics keep the name "xgbwin_three"
        gap = {k: v for k, v in r13.summarise(dirs, args.out, args.test_csv).items() if k != "rounds"}
        summary = {"gap": gap, "no_weather_report_only": no_weather_report(dirs, args.out, args.test_csv)}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1))
    print(f"ROUND15 {args.step.upper()} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
