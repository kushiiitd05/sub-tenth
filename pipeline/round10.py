"""Rossmann round 10: do month-boundary features improve the submitted 70/30 blend?

An error analysis of the six windows (clean test-like rows without movable-holiday days) showed that both model types
forecast too low around month boundaries. Their blend had a mean log error of -0.081 on the last day of the month and
-0.066 on the first day, against about -0.006 away from the boundary. No model knows how far away the end of the month
is. Every calendar feature here is known in advance. A shopping day is any Monday to Saturday; public holidays are
ignored.

LightGBM features (4), built separately for each forecast origin
  DaysToMonthEnd      calendar days left in the month
  ShopDaysBefore      shopping days earlier in the same month (0 on the first one)
  ShopDaysAfter       shopping days later in the same month (0 on the last one)
  EdgePast            on the first and last three shopping days: the store's mean residual (round 9's definition) at
                      the same position in earlier months, up to the origin, or its state's mean if it has none
Network inputs (2 categories): ShopDaysBefore and ShopDaysAfter, both capped at 7. The networks get no sales-based
input, so their training rows cannot leak their own targets.

Arms, with the same number of models as the reference (six `full`, six `nn`, network weight 0.3 in log space):
  nn    six `full` models and six networks with the new inputs (`edgenn`)
  lgb   `full` 1-3, three LightGBM models with the new features (`edge`) and six `nn` networks
  both  `full` 1-3, `edge` 1-3 and six `edgenn` networks

Judged on round 9's CLEAN rows (test-like rows without Carnival week and 3 October). The idea came from errors on these
same windows, which have all been used before, so any gain may be optimistic. Rules fixed before any round 10 fit. An
arm passes only if:
- its mean CLEAN gain is >= 0.0015, at least 4 of 6 windows improve, and both summer windows improve;
- its mean gain over the two latest windows is positive;
- each of three replicate pairs (two LightGBM models and two networks on each side) has a positive mean CLEAN gain;
- the mean score over all rows (all stores and all dates) does not get worse.
If several arms pass, start with the first in the order nn, lgb, both. Move to a later arm only if its mean CLEAN gain
is at least 0.0005 larger. Scores by month position are diagnostics and can never pass. If rounds 8 or 9 also have a
winner, test the combination before using it.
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
import round4 as r4
import round6 as r6
import round7_nn as r7
import round8 as r8
import round9 as r9
import round9_features as rf

WINDOWS = r6.WINDOWS
MEMBERS = r8.MEMBERS
LGB_COLUMNS = ("DaysToMonthEnd", "ShopDaysBefore", "ShopDaysAfter", "EdgePast")
EDGE_DAYS = 3
SUNDAY = 6
CATEGORY_CAP = 7
CATEGORIES = {**r7.CATEGORIES, "ShopBefore": (CATEGORY_CAP + 1, 4), "ShopAfter": (CATEGORY_CAP + 1, 4)}
ARMS: dict[str, tuple[bool, bool]] = {"nn": (False, True), "lgb": (True, False), "both": (True, True)}
GATE = 0.0015
COMPLEXITY_MARGIN = 0.0005


def month_position(dates: pd.Series) -> pd.DataFrame:
    """Calendar days left, shopping days before and after each date, and its boundary position (missing mid-month)."""
    day, length = dates.dt.day, dates.dt.days_in_month
    first_weekday = (dates.dt.dayofweek - (day - 1)) % 7
    first_sunday = (SUNDAY - first_weekday) % 7

    def sundays_in_first(days: pd.Series) -> pd.Series:
        return ((days - 1 - first_sunday) // 7 + 1).clip(lower=0)

    shopping = dates.dt.dayofweek != SUNDAY
    before = (day - 1) - sundays_in_first(day - 1)
    after = length - sundays_in_first(length) - before - shopping.astype(int)
    edge = np.select([shopping & (after < EDGE_DAYS), shopping & (before < EDGE_DAYS)], [-(after + 1.0), before * 1.0],
                     default=np.nan)
    return pd.DataFrame({"DaysToMonthEnd": length - day, "ShopDaysBefore": before, "ShopDaysAfter": after,
                         "Edge": edge}, index=dates.index)


def build_edge_features(raw: pd.DataFrame, query: pd.DataFrame, states: pd.DataFrame,
                        origin: pd.Timestamp) -> pd.DataFrame:
    if not query["Date"].gt(origin).all() or query.duplicated(r3.KEYS).any():
        raise ValueError("forecast days must be unique and later than the origin")
    history = rf.open_history(raw, states, origin)
    events = history.assign(Edge=month_position(history["Date"])["Edge"])
    events = events[events["Edge"].notna()]
    frame = query[r3.KEYS].reset_index(drop=True).merge(states, on="Store", how="left", validate="many_to_one")
    frame = pd.concat([frame, month_position(frame["Date"])], axis=1)
    result = frame.assign(EdgePast=rf.past_mean(frame, events, ["Edge"]), Horizon=(frame["Date"] - origin).dt.days)
    columns = ["Horizon", *LGB_COLUMNS]
    return result[[*r3.KEYS, *columns]].astype({c: "float32" for c in columns})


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
    build_edge_features(raw, rf.query_rows(raw, origin), states, origin).to_pickle(temporary)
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
    print(f"edge tables ready: {len(origins)} needed, {len(todo)} built", flush=True)


def save_predictions(out: Path, window: str, kind: str, member: int, hold: pd.DataFrame, pred: np.ndarray) -> None:
    if pred.shape != (len(hold),) or not np.isfinite(pred).all():
        raise ValueError(f"{window}/{kind}/{member}: invalid predictions")
    path = r3.prediction_path(out, window, kind, member)
    temporary = path.with_name("tmp_" + path.name)
    hold[[*r3.KEYS, "Sales", "Horizon"]].assign(Prediction=pred).to_csv(temporary, index=False)
    temporary.replace(path)
    score = r3.rmspe(hold["Sales"].to_numpy(float), pred)
    print(f"{window} {kind:6s} member {member} rmspe {score:.5f}", flush=True)


def pending_members(out: Path, window: str, kind: str, members: tuple[int, ...]) -> list[int]:
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    return [m for m in members if not r3.prediction_path(out, window, kind, m).exists()]


def run_lightgbm(out: Path, cache: Path, extra: Path, threads: int, trees: int) -> None:
    features = r3.make_context(r3.load_raw()).features
    for window in WINDOWS:
        pending = pending_members(out, window, "edge", MEMBERS)
        if not pending:
            continue
        origin = pd.Timestamp(window)
        rows = r9.add_extras(r4.training_rows(cache, window, r6.DENSE), extra,
                             r3.training_origins(window, r6.DENSE.offsets))
        hold = r3.load_blocks(cache, [origin])
        hold = r9.add_extras(hold[hold["Sales"] > 0].reset_index(drop=True), extra, [origin])
        for member in pending:
            pred = r3.fit_predict("base", rows, hold, [*features, *LGB_COLUMNS], member, threads, trees)
            save_predictions(out, window, "edge", member, hold, pred)


def network_table(raw: pd.DataFrame, refs: r7.References, origin: pd.Timestamp) -> r7.Table:
    """Round 7's table with the two month-position categories added as the last category columns."""
    table = r7.build_table(raw, refs, origin)
    position = month_position(table.keys["Date"])
    added = position[["ShopDaysBefore", "ShopDaysAfter"]].clip(lower=0, upper=CATEGORY_CAP).to_numpy("int64")
    return replace(table, cats=np.hstack([table.cats, added]))


def run_networks(out: Path, device: str, epochs: int) -> None:
    raw, refs = r7.load_raw(), r7.load_references()
    for window in WINDOWS:
        pending = pending_members(out, window, "edgenn", r7.NETS)
        if not pending:
            continue
        origin = pd.Timestamp(window)
        table = network_table(raw, refs, origin)
        hold = table.keys[table.is_hold].reset_index(drop=True).assign(Sales=table.sales[table.is_hold])
        hold = hold.assign(Horizon=(hold["Date"] - origin).dt.days)
        if not hold["Horizon"].between(1, r3.HORIZON).all():
            raise ValueError("a scored row falls outside its window")
        for net in pending:
            with patch.object(r7, "CATEGORIES", CATEGORIES):
                pred = r7.train_and_predict(table.cats, table.nums, table.sales, table.is_train, table.is_hold, net,
                                            epochs, device)
            save_predictions(out, window, "edgenn", net, hold, pred)


def load_window(window: str, full_out: Path, nn_out: Path, lgb_out: Path, net_out: Path,
                test_like: pd.DataFrame) -> pd.DataFrame:
    frame = r7.load_window(window, full_out, nn_out, test_like)
    parts = [("edge", m, lgb_out) for m in MEMBERS] + [("edgenn", n, net_out) for n in r7.NETS]
    for kind, member, folder in parts:
        part = pd.read_csv(r3.prediction_path(folder, window, kind, member)).astype({"Sales": float})
        joined = frame.merge(part.rename(columns={"Prediction": f"{kind}_{member}"}),
                             on=[*r3.KEYS, "Sales", "Horizon"], how="inner", validate="one_to_one")
        if len(joined) != len(part) or len(joined) != len(frame):
            raise ValueError(f"{window}/{kind}/{member}: scored rows or targets differ")
        frame = joined
    edge = month_position(pd.to_datetime(frame["Date"]))["Edge"].notna()
    return frame.assign(Clean=frame["TestLike"] & ~r9.special_days(frame["Date"]), AtEdge=edge)


Members = tuple[tuple[str, ...], tuple[str, ...]]


def all_members(use_lgb: bool, use_nn: bool) -> Members:
    trees = tuple(f"full_{m}" for m in MEMBERS) + tuple(f"{'edge' if use_lgb else 'full'}_{m if use_lgb else m + 3}"
                                                        for m in MEMBERS)
    return trees, tuple(f"{'edgenn' if use_nn else 'nn'}_{n}" for n in r7.NETS)


def pair_members(use_lgb: bool, use_nn: bool, member: int) -> Members:
    second = f"edge_{member}" if use_lgb else f"full_{member + 3}"
    return (f"full_{member}", second), tuple(f"{'edgenn' if use_nn else 'nn'}_{n}" for n in r7.PAIRS[member - 1])


def blend(frame: pd.DataFrame, members: Members) -> np.ndarray:
    trees, networks = (np.log1p(r3.log_mean([frame[c].to_numpy() for c in columns])) for columns in members)
    return np.expm1((1.0 - r7.NN_WEIGHT) * trees + r7.NN_WEIGHT * networks)


def judge(arm: str, frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    def gains(candidate: Members, reference: Members, mask: str | None) -> dict[str, float]:
        scored = {w: f if mask is None else f[f[mask]] for w, f in frames.items()}
        return {w: r3.rmspe(f["Sales"].to_numpy(), blend(f, reference))
                - r3.rmspe(f["Sales"].to_numpy(), blend(f, candidate)) for w, f in scored.items()}

    def mean(values: dict[str, float]) -> float:
        return float(np.mean(list(values.values())))

    candidate, reference = all_members(*ARMS[arm]), all_members(False, False)
    clean, all_rows = gains(candidate, reference, "Clean"), gains(candidate, reference, None)
    pairs = [mean(gains(pair_members(*ARMS[arm], m), pair_members(False, False, m), "Clean")) for m in MEMBERS]
    latest = float(np.mean([clean[w] for w in r8.LATEST_WINDOWS]))
    checks = {
        "mean_clean_gain": mean(clean) >= GATE,
        "four_windows_improve": sum(g > 0 for g in clean.values()) >= 4,
        "both_summer_windows_improve": all(clean[w] > 0 for w in r6.SUMMER_WINDOWS),
        "latest_windows_mean_gain_positive": latest > 0,
        "every_pair_gains": all(g > 0 for g in pairs),
        "all_rows_mean_not_worse": mean(all_rows) >= 0,
    }
    by_position = {}
    for name, at_edge in (("edge", True), ("mid_month", False)):
        parts = [f[f["Clean"] & f["AtEdge"].eq(at_edge)] for f in frames.values()]
        by_position[name] = {label: float(np.mean([r3.rmspe(p["Sales"].to_numpy(), blend(p, members)) for p in parts]))
                             for label, members in (("reference", reference), ("candidate", candidate))}
    return {"clean_gains": clean, "mean_clean_gain": mean(clean), "all_rows_gains": all_rows,
            "mean_all_rows_gain": mean(all_rows), "latest_windows_mean_gain": latest, "pair_mean_gains": pairs,
            "diagnostic_clean_rmspe_by_month_position": by_position,
            "checks": {k: bool(v) for k, v in checks.items()}, "PASS": bool(all(checks.values()))}


def choose(results: dict[str, dict[str, object]]) -> str | None:
    chosen: str | None = None
    for arm in ARMS:
        if results[arm]["PASS"] and (chosen is None or float(results[arm]["mean_clean_gain"])
                                     >= float(results[chosen]["mean_clean_gain"]) + COMPLEXITY_MARGIN):
            chosen = arm
    return chosen


def summarise(full_out: Path, nn_out: Path, lgb_out: Path, net_out: Path, test_csv: Path) -> dict[str, object]:
    test_like = r7.test_like_keys(test_csv)
    frames = {w: load_window(w, full_out, nn_out, lgb_out, net_out, test_like) for w in WINDOWS}
    results = {arm: judge(arm, frames) for arm in ARMS}
    return {"gate": GATE, "nn_weight": r7.NN_WEIGHT, "results": results, "chosen": choose(results)}


def self_test() -> None:
    """Check month positions against a direct count, model lists, the arm choice and leaks from future sales."""
    dates = pd.Series(pd.date_range("2013-01-01", "2015-09-17"))
    got = month_position(dates)
    months = {month: pd.date_range(month.start_time, month.end_time.normalize())
              for month in dates.dt.to_period("M").unique()}
    shop = {month: days[days.dayofweek != SUNDAY] for month, days in months.items()}
    expected = [(int((shop[d.to_period("M")] < d).sum()), int((shop[d.to_period("M")] > d).sum())) for d in dates]
    if list(zip(got["ShopDaysBefore"], got["ShopDaysAfter"])) != expected:
        raise AssertionError("shopping-day counts are wrong")
    known = month_position(pd.Series(pd.to_datetime(["2015-02-01", "2015-02-02", "2015-08-31", "2015-08-14"])))
    if not np.array_equal(known["Edge"].to_numpy(), [np.nan, 0.0, -1.0, np.nan], equal_nan=True):
        raise AssertionError("boundary positions are wrong")
    if all_members(False, False) != (r8.REFERENCE, tuple(f"nn_{n}" for n in r7.NETS)):
        raise AssertionError("the reference members are wrong")
    if any(len(trees) != 6 or len(set(trees)) != 6 or len(set(nets)) != 6
           for trees, nets in (all_members(*flags) for flags in ARMS.values())):
        raise AssertionError("every arm needs six different LightGBM models and six different networks")
    made_up = {"nn": (True, 0.0020), "lgb": (True, 0.0022), "both": (True, 0.0030)}
    results = {arm: {"PASS": passed, "mean_clean_gain": gain} for arm, (passed, gain) in made_up.items()}
    if choose(results) != "both" or choose({**results, "both": {"PASS": False, "mean_clean_gain": 1.0}}) != "nn":
        raise AssertionError("the arm choice rule is wrong")
    raw, states = r7.load_raw(), r9.load_states()
    for text in ("2014-07-31", "2015-04-26"):
        origin = pd.Timestamp(text)
        future = raw["Date"] > origin
        poisoned = raw.assign(Sales=raw["Sales"].where(~future, raw["Sales"] * 3 + 17))
        past = raw.assign(Sales=raw["Sales"].where(future | raw["Date"].dt.day.ne(1), raw["Sales"] * 2))
        clean, dirty, changed = (build_edge_features(r, rf.query_rows(r, origin), states, origin)
                                 for r in (raw, poisoned, past))
        if not clean.equals(dirty) or clean.equals(changed):
            raise AssertionError(f"{text}: the leak test failed")
        at_edge = month_position(clean["Date"])["Edge"].notna()
        if clean.loc[at_edge, "EdgePast"].isna().mean() > 0.01 or clean.loc[~at_edge, "EdgePast"].notna().any():
            raise AssertionError(f"{text}: EdgePast is filled on the wrong days")
    print("SELF TEST PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("self-test", "lgb", "nn", "summarise"))
    parser.add_argument("--out", type=Path, help="output folder of this step")
    parser.add_argument("--cache", type=Path, help="lgb: existing block cache (read only)")
    parser.add_argument("--extra", type=Path, help="lgb: folder for the new feature tables")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="20 trees or 1 epoch; not a result")
    parser.add_argument("--full", type=Path, help="summarise: round 6 output folder")
    parser.add_argument("--nn", type=Path, help="summarise: round 7 output folder")
    parser.add_argument("--edge-lgb", type=Path, help="summarise: output folder of the lgb step")
    parser.add_argument("--edge-nn", type=Path, help="summarise: output folder of the nn step")
    parser.add_argument("--test-csv", type=Path, help="summarise: real test.csv, used only for its list of stores")
    args = parser.parse_args()
    r6.check_design()
    if args.step == "self-test":
        self_test()
        return
    required = {"lgb": ("out", "cache", "extra"), "nn": ("out",),
                "summarise": ("out", "full", "nn", "edge_lgb", "edge_nn", "test_csv")}
    missing = [name for name in required[args.step] if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.step} needs: " + ", ".join("--" + name.replace("_", "-") for name in missing))
    if args.step == "lgb":
        build_tables(args.extra, args.build_jobs)
        run_lightgbm(args.out, args.cache, args.extra, args.threads, r6.SMOKE_TREES if args.smoke else r6.LGB_TREES)
    elif args.step == "nn":
        run_networks(args.out, args.device, 1 if args.smoke else r7.EPOCHS)
    else:
        summary = summarise(args.full, args.nn, args.edge_lgb, args.edge_nn, args.test_csv)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1))
    print(f"ROUND10 {args.step.upper()} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
