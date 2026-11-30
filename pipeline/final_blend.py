"""Full-data retrain of the round 7 winner: 70% six LightGBM `full` models and 30% six networks, in log space.

This script never submits to Kaggle. It has three steps, which can run on different machines:
  lgb    fits LightGBM seeds 4-6 with the settings, features and cached blocks of the existing final run (seeds 1-3).
         It first refits seed 1, and stops unless the result matches the saved seed 1 predictions.
  nn     trains round 7's six `nn` networks on every open day up to 2015-07-31 and predicts the test period.
  blend  checks that round 7 chose `nn` with weight 0.3, then writes the candidate submission and a manifest.

`round3` must be imported from a bundle that holds the full train.csv, test.csv and weather up to 2015-09-17. Test
rows have no sales, so open ones get a placeholder that only marks them for prediction; the self-test shows it cannot
change any input or training target. Weather is REALISED (hindsight), so this is not a true forecast.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import round3 as r3

ORIGIN = pd.Timestamp("2015-07-31")
TEST_START, TEST_END = pd.Timestamp("2015-08-01"), pd.Timestamp("2015-09-17")
SAVED_SEEDS, NEW_SEEDS = (1, 2, 3), (4, 5, 6)
CHOSEN_ARM, CHOSEN_WEIGHT = "nn", 0.3
REPRODUCTION_TOLERANCE = 1e-6


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict[str, object]) -> None:
    temporary = path.with_name("tmp_" + path.name)
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(r3.ROOT / "data" / "train.csv", parse_dates=["Date"], low_memory=False)
    test = pd.read_csv(r3.ROOT / "data" / "test.csv", parse_dates=["Date"], low_memory=False)
    if train["Date"].max() != ORIGIN or (test["Date"].min(), test["Date"].max()) != (TEST_START, TEST_END):
        raise ValueError("this step needs the full training history and the real test period")
    if train.duplicated(r3.KEYS).any() or test.duplicated(r3.KEYS).any() or not test["Id"].is_unique:
        raise ValueError("input keys must be unique")
    return train, test


def is_open(test: pd.DataFrame) -> pd.Series:
    return test["Open"].fillna(1).eq(1)


def run_lgb(out: Path, saved: Path) -> None:
    import lightgbm as lgb

    import final_retrain

    manifest = json.loads((saved / "final_manifest.json").read_text())
    recipe = manifest["configuration"]["recipe"]
    if not manifest["complete"] or manifest["configuration"]["smoke"] or recipe["name"] != "dense":
        raise ValueError("the saved final run is not the complete dense recipe")
    train_raw, test = load_data()
    cache = saved / f"cache_{manifest['fingerprint'][:12]}"
    origins = r3.training_origins(str(ORIGIN.date()), tuple(recipe["offsets"]))
    train = r3.load_blocks(cache, origins)
    train = train[(train["Sales"] > 0) & (train["Date"] >= r3.TRAIN_START)].reset_index(drop=True)
    if len(train) != manifest["training_rows"] or train["Date"].max() > ORIGIN:
        raise ValueError("training rows differ from the saved final run")
    _, forecast = final_retrain.future_frame(train_raw, test)
    columns = manifest["features"]
    target = train["Sales"].to_numpy(float) / 10000.0
    weight = 1.0 / np.square(target)

    def fit(seed: int) -> np.ndarray:
        model = lgb.LGBMRegressor(random_state=seed, **manifest["params"])
        model.fit(train[columns], target, sample_weight=weight / weight.mean(), categorical_feature=["StateCode"])
        return np.clip(np.asarray(model.predict(forecast[columns])) * 10000.0, 0, None)

    gap = float(np.max(np.abs(fit(1) / np.load(saved / "seed1_pred.npy") - 1.0)))
    print(f"seed 1 refit: largest relative difference from the saved run {gap:.2e}", flush=True)
    if not gap <= REPRODUCTION_TOLERANCE:
        raise ValueError("seed 1 was not reproduced, so new seeds would not match the saved models")
    paths = {}
    for seed in NEW_SEEDS:
        started = time.time()
        pred = fit(seed)
        if pred.shape != (len(test),) or not np.isfinite(pred).all():
            raise ValueError(f"seed {seed}: invalid predictions")
        paths[seed] = out / f"seed{seed}_pred.npy"
        np.save(paths[seed], pred)
        print(f"lgb seed {seed} done in {time.time() - started:.0f}s", flush=True)
    write_json(out / "lgb_manifest.json", {
        "complete": True, "seed1_max_relative_difference": gap, "training_rows": len(train),
        "saved_run_fingerprint": manifest["fingerprint"], "script_sha256": sha(Path(__file__)),
        "predictions": {path.name: sha(path) for path in paths.values()},
        "versions": {"python": sys.version, "numpy": np.__version__, "lightgbm": lgb.__version__}})
    print("FINAL LGB COMPLETE", flush=True)


def combine(train: pd.DataFrame, test: pd.DataFrame, placeholder: float) -> pd.DataFrame:
    opened = is_open(test).astype(int)
    future = test.drop(columns="Id").assign(Open=opened, Sales=opened * placeholder, Customers=opened * placeholder)
    combined = pd.concat([train, future], ignore_index=True)
    return combined.assign(Open=combined["Open"].astype(int), StateHoliday=combined["StateHoliday"].astype(str))


def final_references() -> object:
    """Round 7's references; the Trends columns are zeros because the `nn` arm never uses them."""
    import build_cache

    import round7_nn as r7

    state_names, weather, _ = build_cache.weather_features(r3.ROOT)
    states = pd.read_csv(r3.ROOT / "external" / "store_states.csv")
    days = pd.date_range("2013-01-01", TEST_END)
    unused_trends = pd.MultiIndex.from_product([sorted(states["State"].unique()), days], names=["State", "Date"])
    return r7.References(pd.read_csv(r3.ROOT / "data" / "store.csv"), states, state_names, weather,
                         unused_trends.to_frame(index=False).assign(TrendState=0.0, TrendDE=0.0))


def nn_self_test() -> None:
    import round7_nn as r7

    train, test = load_data()
    small_train, small_test = (frame[frame["Store"] <= 60] for frame in (train, test))
    refs = final_references()
    one, other = (r7.build_table(combine(small_train, small_test, value), refs, ORIGIN) for value in (1.0, 777.0))
    same = (np.array_equal(one.cats, other.cats) and np.array_equal(one.nums, other.nums)
            and np.array_equal(one.is_train, other.is_train) and np.array_equal(one.is_hold, other.is_hold)
            and np.array_equal(one.sales[one.is_train], other.sales[other.is_train]))
    if not same or np.array_equal(one.sales, other.sales):
        raise AssertionError("the placeholder sales changed an input or a training target")
    if one.keys["Date"][one.is_train].max() > ORIGIN or int(one.is_hold.sum()) != int(is_open(small_test).sum()):
        raise AssertionError("training or prediction rows are wrong")
    print("NN SELF TEST PASSED", flush=True)


def run_nn(out: Path, device: str, epochs: int | None) -> None:
    import torch

    import round7_nn as r7

    train, test = load_data()
    table = r7.build_table(combine(train, test, 1.0), final_references(), ORIGIN)
    expected = int((train["Open"].eq(1) & train["Sales"].gt(0)).sum())
    if int(table.is_train.sum()) != expected or int(table.is_hold.sum()) != int(is_open(test).sum()):
        raise ValueError("training or prediction row counts are wrong")
    keys = table.keys[table.is_hold].reset_index(drop=True)
    used_epochs = r7.EPOCHS if epochs is None else epochs
    paths = {}
    for net in r7.NETS:
        started = time.time()
        pred = r7.train_and_predict(table.cats, table.nums, table.sales, table.is_train, table.is_hold, net,
                                    used_epochs, device)
        aligned = test[r3.KEYS].merge(keys.assign(Prediction=pred), on=r3.KEYS, how="left",
                                      validate="one_to_one")["Prediction"].to_numpy(float)
        if not np.array_equal(np.isfinite(aligned), is_open(test).to_numpy()):
            raise ValueError(f"network {net}: predictions do not match the open test rows")
        paths[net] = out / f"nn{net}_pred.npy"
        np.save(paths[net], aligned)
        print(f"network {net} done in {time.time() - started:.0f}s, mean {np.nanmean(aligned):.1f}", flush=True)
    write_json(out / "nn_manifest.json", {
        "complete": True, "epochs": used_epochs, "full_run": used_epochs == r7.EPOCHS, "training_rows": expected,
        "script_sha256": sha(Path(__file__)), "round7_sha256": sha(Path(r7.__file__)),
        "inputs": {name: sha(r3.ROOT / name) for name in (
            "data/train.csv", "data/test.csv", "data/store.csv", "external/store_states.csv",
            "external/state_names.csv", "external/weather.csv")},
        "predictions": {path.name: sha(path) for path in paths.values()},
        "versions": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__}})
    print("FINAL NN COMPLETE", flush=True)


def checked_predictions(folder: Path, manifest_name: str) -> dict[str, np.ndarray]:
    manifest = json.loads((folder / manifest_name).read_text())
    if not manifest["complete"] or manifest.get("full_run") is False:
        raise ValueError(f"{manifest_name}: not a complete full run")
    for name, digest in manifest["predictions"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"{name} changed after it was saved")
    return {name: np.load(folder / name) for name in manifest["predictions"]}


def run_blend(out: Path, saved: Path, lgb_dir: Path, nn_dir: Path, summary_path: Path) -> None:
    import round7_nn as r7

    summary = json.loads(summary_path.read_text())
    if summary["chosen"] != CHOSEN_ARM or not summary["results"][CHOSEN_ARM]["PASS"]:
        raise ValueError("round 7 did not choose the plain network blend")
    if summary["nn_weight"] != CHOSEN_WEIGHT or r7.NN_WEIGHT != CHOSEN_WEIGHT:
        raise ValueError("the blend weight is not the preset one")
    _, test = load_data()
    members_path = saved / "prediction_members.csv.gz"
    saved_manifest = json.loads((saved / "final_manifest.json").read_text())
    if sha(members_path) != saved_manifest["outputs"][members_path.name]:
        raise ValueError("the saved LightGBM predictions changed")
    members = pd.read_csv(members_path)
    if not members["Id"].equals(test["Id"]) or not members["Store"].equals(test["Store"]):
        raise ValueError("the saved LightGBM predictions are in a different order")
    trees, networks = checked_predictions(lgb_dir, "lgb_manifest.json"), checked_predictions(nn_dir, "nn_manifest.json")
    frame = test[["Id", *r3.KEYS]].assign(
        **{f"full_{s}": members[f"Seed{s}"].to_numpy() for s in SAVED_SEEDS},
        **{f"full_{s}": trees[f"seed{s}_pred.npy"] for s in NEW_SEEDS},
        **{f"nn_{n}": networks[f"nn{n}_pred.npy"] for n in r7.NETS})
    opened = is_open(test)
    blended = pd.Series(r7.blend(frame[opened], CHOSEN_ARM, r7.NETS, CHOSEN_WEIGHT), index=frame.index[opened])
    frame = frame.assign(Sales=blended.reindex(frame.index).fillna(0.0))
    candidate = out / "candidate_submission.csv"
    frame[["Id", "Sales"]].to_csv(candidate, index=False)
    frame.to_csv(out / "prediction_members.csv.gz", index=False)

    reread = pd.read_csv(candidate)
    valid = (reread["Id"].equals(test["Id"]) and np.isfinite(reread["Sales"]).all()
             and reread.loc[opened, "Sales"].gt(0).all() and reread.loc[~opened, "Sales"].eq(0).all())
    if not valid:
        raise ValueError("the candidate file failed its checks")
    current = members.loc[opened, "Prediction"].to_numpy()
    network_only = r7.blend(frame[opened], CHOSEN_ARM, r7.NETS, 1.0)
    new = frame.loc[opened, "Sales"].to_numpy()
    comparison = {
        "mean_log_change_vs_current_best": float(np.mean(np.log(new / current))),
        "rms_log_change_vs_current_best": float(np.sqrt(np.mean(np.square(np.log(new / current))))),
        "max_abs_log_change_vs_current_best": float(np.max(np.abs(np.log(new / current)))),
        "mean_log_network_vs_current_best": float(np.mean(np.log(network_only / current))),
        "log_correlation_network_vs_current_best": float(np.corrcoef(np.log(network_only), np.log(current))[0, 1]),
    }
    write_json(out / "blend_manifest.json", {
        "complete": True, "submitted": False, "recipe": "0.7 x six LightGBM `full` + 0.3 x six `nn`, in log space",
        "weather": "Realised (hindsight); not a true forecast", "rows": len(reread), "open_rows": int(opened.sum()),
        "comparison": comparison, "candidate_sha256": sha(candidate), "round7_summary_sha256": sha(summary_path),
        "script_sha256": sha(Path(__file__)), "round7_sha256": sha(Path(r7.__file__))})
    print(json.dumps(comparison, indent=1))
    print("FINAL BLEND COMPLETE (not submitted)", candidate, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("lgb", "nn", "nn-self-test", "blend"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--saved", type=Path, help="folder of the existing final run (LightGBM seeds 1-3)")
    parser.add_argument("--lgb", type=Path, help="output folder of the lgb step")
    parser.add_argument("--nn", type=Path, help="output folder of the nn step")
    parser.add_argument("--summary", type=Path, help="round 7 summary.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, help="nn smoke runs only; blend rejects them")
    args = parser.parse_args()
    if args.step == "nn-self-test":
        nn_self_test()
        return
    required = {"lgb": ("out", "saved"), "nn": ("out",), "blend": ("out", "saved", "lgb", "nn", "summary")}
    missing = [name for name in required[args.step] if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.step} needs: " + ", ".join(f"--{name}" for name in missing))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step == "lgb":
        run_lgb(args.out, args.saved)
    elif args.step == "nn":
        run_nn(args.out, args.device, args.epochs)
    else:
        run_blend(args.out, args.saved, args.lgb, args.nn, args.summary)


if __name__ == "__main__":
    main()
