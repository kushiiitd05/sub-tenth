"""Full retrain of the independently qualified round-12 recipe. Never submits.

Prepare features once, share their immutable compressed matrix between runs,
fit disjoint seed sets, then reuse the unchanged final round-7 neural members.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

import round3 as r3
import round9 as r9
import round9_features as rf
import round12 as r12
import round12_features as wf

ORIGIN = pd.Timestamp("2015-07-31")
_RAW = None


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def qualification(summary_path: Path, certificate_path: Path) -> tuple[str, dict]:
    summary = json.loads(summary_path.read_text())
    certificate = json.loads(certificate_path.read_text())
    arm = r12.choose(summary["results"])
    if (arm is None or arm != summary["chosen"] or arm != certificate["chosen"]
            or sha(summary_path) != certificate["summary_sha256"] or summary["nn_weight"] != 0.3
            or summary["gate"] != 0.002 or not certificate["all_acceptance_rules_recomputed"]
            or not certificate["all_six_blend_scores_reproduced_independently"]):
        raise ValueError("No independently qualified round-12 recipe")
    for name, digest in certificate["source_sha256"].items():
        if sha(Path(r12.__file__).parent / name) != digest:
            raise ValueError(f"Qualified feature/model source changed: {name}")
    return arm, summary


def data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(r3.ROOT / "data/train.csv", parse_dates=["Date"], low_memory=False)
    test = pd.read_csv(r3.ROOT / "data/test.csv", parse_dates=["Date"], low_memory=False)
    if (raw["Date"].max() != ORIGIN or test["Date"].min() != ORIGIN + pd.Timedelta(days=1)
            or test["Date"].max() != pd.Timestamp("2015-09-17") or len(test) != 41088):
        raise ValueError("Need full July-31 training history and official 48-day test schedule")
    if raw.duplicated(r3.KEYS).any() or test.duplicated(r3.KEYS).any() or not test["Id"].is_unique:
        raise ValueError("Duplicate input keys")
    future = test.drop(columns="Id").assign(Open=test["Open"].fillna(1), Sales=np.nan, Customers=np.nan)
    combined = pd.concat([raw, future], ignore_index=True)
    return raw, test, combined


def check_new_features(combined: pd.DataFrame) -> None:
    small = combined[combined["Store"] <= 60].copy()
    states = r9.load_states()
    for origin in (pd.Timestamp("2014-07-31"), ORIGIN):
        query = wf.query_rows(small, origin)
        poisoned = small.copy()
        future = poisoned["Date"] > origin
        poisoned.loc[future, ["Sales", "Customers"]] = [777777.0, 888888.0]
        poisoned.loc[future, "Open"] = 1 - poisoned.loc[future, "Open"]
        for builder in (lambda raw: rf.build_extra(raw, query, states, origin),
                        lambda raw: wf.build_winner(raw, query, origin)):
            pd.testing.assert_frame_equal(builder(small), builder(poisoned))
    print("FINAL EXTRA-FEATURE FUTURE-TARGET POISON CHECK PASSED", flush=True)


def init_extra() -> None:
    global _RAW
    _RAW = data()[2]


def extra_block(job: tuple[str, str]) -> str:
    origin_text, folder = job
    origin = pd.Timestamp(origin_text)
    if _RAW is None:
        raise RuntimeError("Worker missing full input snapshot")
    query = wf.query_rows(_RAW, origin)
    for name, frame in (("extra9", rf.build_extra(_RAW, query, r9.load_states(), origin)),
                        ("extra12", wf.build_winner(_RAW, query, origin))):
        path = Path(folder) / name / f"extra_{origin.date()}.pkl"
        temporary = path.with_suffix(".tmp")
        frame.to_pickle(temporary)
        temporary.replace(path)
    return origin_text


def prepare(args: argparse.Namespace) -> None:
    import final_retrain

    arm, summary = qualification(args.summary, args.certificate)
    raw, test, combined = data()
    saved = json.loads((args.saved / "final_manifest.json").read_text())
    if not saved["complete"] or saved["configuration"]["smoke"]:
        raise ValueError("Cached historical features do not come from a full final retrain")
    recipe = saved["configuration"]["recipe"]
    if recipe != {"name": "dense", "offsets": [0, 16, 32], "trees": 1000, "holiday": False}:
        raise ValueError("Unexpected historical training recipe")
    for group in ("input_sha256", "source_sha256"):
        for relative, digest in saved["configuration"][group].items():
            if sha(r3.ROOT / relative) != digest:
                raise ValueError(f"Original full-data cache provenance mismatch: {relative}")
    check_new_features(combined)
    args.out.mkdir(parents=True, exist_ok=True)
    origins = r3.training_origins(str(ORIGIN.date()), tuple(recipe["offsets"]))
    all_origins = [*origins, ORIGIN]
    for name in ("extra9", "extra12"):
        (args.out / name).mkdir(exist_ok=True)
    todo = [(str(o.date()), str(args.out)) for o in all_origins
            if any(not r9.extra_path(args.out / name, o).exists() for name in ("extra9", "extra12"))]
    with concurrent.futures.ProcessPoolExecutor(8, initializer=init_extra) as pool:
        for origin in pool.map(extra_block, todo):
            print("EXTRA CONTEXT READY", origin, flush=True)
    cache = args.saved / ("cache_" + saved["fingerprint"][:12])
    train = r3.load_blocks(cache, origins)
    train = train[train["Sales"].gt(0) & train["Date"].ge(r3.TRAIN_START)].reset_index(drop=True)
    expected = raw[raw["Open"].eq(1) & raw["Sales"].gt(0) & raw["Date"].ge(r3.TRAIN_START)]
    pd.testing.assert_frame_equal(train[r3.KEYS].drop_duplicates().sort_values(r3.KEYS).reset_index(drop=True),
                                 expected[r3.KEYS].sort_values(r3.KEYS).reset_index(drop=True), check_dtype=False)
    matched = train[[*r3.KEYS, "Sales"]].merge(raw[[*r3.KEYS, "Sales"]], on=r3.KEYS,
                                             validate="many_to_one", suffixes=("", "Raw"))
    if not np.array_equal(matched["Sales"], matched["SalesRaw"]) or len(train) != saved["training_rows"]:
        raise ValueError("Historical training targets differ from the full-data reference")
    context, forecast = final_retrain.future_frame(raw, test)
    for folder in (args.out / "extra9", args.out / "extra12"):
        train = r9.add_extras(train, folder, origins)
        forecast = r9.add_extras(forecast, folder, [ORIGIN])
    columns = [*context.features, *r12.ARMS[arm]]
    if len(set(columns)) != len(columns) or len(context.features) != 102:
        raise ValueError("Unexpected feature inventory")
    params = dict(saved["params"])
    target = train["Sales"].to_numpy(float) / 10000.0
    weights = 1.0 / np.square(target)
    weights /= weights.mean()
    artifact = args.out / "fit_inputs.pkl.gz"
    pd.to_pickle({"train": train[columns], "target": target, "weights": weights,
                  "forecast": forecast[columns], "keys": forecast[["Id", *r3.KEYS, "Open"]],
                  "columns": columns, "params": params}, artifact,
                 compression={"method": "gzip", "compresslevel": 1})
    manifest = {"complete": True, "arm": arm, "nn_weight": 0.3, "origin": str(ORIGIN.date()),
        "training_rows": len(train), "unique_training_targets": len(expected), "test_rows": len(test),
        "feature_count": len(columns), "features": columns, "params": params,
        "summary_sha256": sha(args.summary), "certificate_sha256": sha(args.certificate),
        "input_sha256": saved["configuration"]["input_sha256"],
        "source_sha256": {str(p.relative_to(r3.ROOT)): sha(p) for p in
                          [*sorted(r3.ROOT.glob("*.py")), *sorted((r3.ROOT / "scripts").glob("*.py")),
                           *sorted((r3.ROOT / "codex").glob("*.py"))]},
        "matrix_sha256": sha(artifact), "matrix_bytes": artifact.stat().st_size,
        "future_target_poison_check": True, "weather": "Realised hindsight; not an operational forecast",
        "no_kaggle_score": True, "development_windows_reused": True}
    save(args.out / "prepare_manifest.json", manifest)
    print("FINAL12 FEATURES PREPARED", len(train), len(columns), "matrix bytes", artifact.stat().st_size, flush=True)


def fit(args: argparse.Namespace) -> None:
    import lightgbm as lgb

    manifest = json.loads(args.manifest.read_text())
    if not manifest["complete"] or sha(args.matrix) != manifest["matrix_sha256"]:
        raise ValueError("Prepared feature matrix incomplete or changed")
    if sha(Path(__file__)) != manifest["source_sha256"]["final_round12.py"]:
        raise ValueError("Final retraining code changed after preparing the shared matrix")
    if (np.__version__, pd.__version__, lgb.__version__) != ("2.5.5", "3.1.1", "4.7.0"):
        raise ValueError("Use the same numerical and booster versions as development")
    packed = pd.read_pickle(args.matrix)
    train, target, weights, forecast = (packed[n] for n in ("train", "target", "weights", "forecast"))
    params = dict(packed["params"])
    if args.smoke:
        mask = train["Store"] <= 60
        train, target, weights = train[mask], target[mask], weights[mask]
        params["n_estimators"] = 20
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = args.out / f"seed{seed}_manifest.json"
        if path.exists():
            old = json.loads(path.read_text())
            if (old["matrix_sha256"] != manifest["matrix_sha256"] or old["smoke"] != args.smoke
                    or sha(args.out / f"seed{seed}.txt") != old["model_sha256"]
                    or sha(args.out / f"seed{seed}_pred.npy") != old["prediction_sha256"]):
                raise ValueError("Conflicting seed output")
            continue
        started = time.time()
        model = lgb.LGBMRegressor(random_state=seed, **params)
        model.fit(train, target, sample_weight=weights, categorical_feature=["StateCode"])
        pred = np.clip(model.predict(forecast) * 10000.0, 0, None)
        if pred.shape != (41088,) or not np.isfinite(pred).all():
            raise ValueError("Invalid final predictions")
        model_path, pred_path = args.out / f"seed{seed}.txt", args.out / f"seed{seed}_pred.npy"
        model.booster_.save_model(str(model_path))
        np.save(pred_path, pred)
        save(path, {"complete": True, "seed": seed, "smoke": args.smoke,
            "matrix_sha256": manifest["matrix_sha256"], "prepare_manifest_sha256": sha(args.manifest),
            "script_sha256": sha(Path(__file__)), "model_sha256": sha(model_path),
            "prediction_sha256": sha(pred_path), "seconds": time.time() - started,
            "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgb.__version__})
        print("FINAL12 SEED COMPLETE", seed, "seconds", round(time.time() - started), flush=True)


def blend(args: argparse.Namespace) -> None:
    import final_blend
    import round7_nn as r7

    selected, _ = qualification(args.summary, args.certificate)
    prepared = json.loads(args.manifest.read_text())
    if (prepared["arm"] != selected or prepared["summary_sha256"] != sha(args.summary)
            or prepared["certificate_sha256"] != sha(args.certificate)):
        raise ValueError("Prepared features are not bound to the qualified recipe")
    _, test, _ = data()
    trees = []
    for seed in range(1, 7):
        folder = next((p for p in args.members if (p / f"seed{seed}_manifest.json").exists()), None)
        if folder is None:
            raise ValueError(f"Missing final seed {seed}")
        member = json.loads((folder / f"seed{seed}_manifest.json").read_text())
        if (not member["complete"] or member["smoke"] or member["matrix_sha256"] != prepared["matrix_sha256"]
                or member["prepare_manifest_sha256"] != sha(args.manifest)
                or sha(folder / f"seed{seed}_pred.npy") != member["prediction_sha256"]):
            raise ValueError("Final model provenance mismatch")
        trees.append(np.load(folder / f"seed{seed}_pred.npy"))
    nn_manifest = json.loads((args.nn / "nn_manifest.json").read_text())
    if nn_manifest["round7_sha256"] != sha(Path(r7.__file__)) or not nn_manifest["full_run"]:
        raise ValueError("The unchanged full-data neural member was not verified")
    for name, digest in nn_manifest["inputs"].items():
        if digest != prepared["input_sha256"][name]:
            raise ValueError("Reused neural predictions belong to different inputs")
    nets = final_blend.checked_predictions(args.nn, "nn_manifest.json")
    opened = test["Open"].fillna(1).eq(1).to_numpy()
    if any(not np.array_equal(np.isfinite(a), opened) for a in nets.values()):
        raise ValueError("Neural prediction rows do not match the test schedule")
    network = np.mean([np.log1p(nets[f"nn{n}_pred.npy"][opened]) for n in range(1, 7)], axis=0)
    prediction = np.zeros(len(test))
    prediction[opened] = np.expm1(.7 * np.mean([np.log1p(p[opened]) for p in trees], axis=0) + .3 * network)
    if not np.isfinite(prediction).all() or not (prediction[opened] > 0).all():
        raise ValueError("Invalid blended predictions")
    args.out.mkdir(parents=True, exist_ok=True)
    candidate = args.out / "candidate_submission.csv"
    pd.DataFrame({"Id": test["Id"], "Sales": prediction}).to_csv(candidate, index=False)
    reread = pd.read_csv(candidate)
    if not reread["Id"].equals(test["Id"]) or not reread.loc[~opened, "Sales"].eq(0).all():
        raise ValueError("Serialised candidate IDs or closure zeros are incorrect")
    members = test[["Id", *r3.KEYS, "Open"]].copy()
    for seed, pred in enumerate(trees, 1):
        members[f"Winner{seed}"] = pred
        members[f"NN{seed}"] = nets[f"nn{seed}_pred.npy"]
    members["Prediction"] = prediction
    members.to_csv(args.out / "prediction_members.csv.gz", index=False)
    save(args.out / "candidate_manifest.json", {"complete": True, "submitted": False,
        "recipe": "0.7 six round12 winner LightGBM + 0.3 unchanged six round7 neural members; log1p blend",
        "rows": len(test), "open_rows": int(opened.sum()), "prepare_manifest_sha256": sha(args.manifest),
        "summary_sha256": sha(args.summary), "certificate_sha256": sha(args.certificate),
        "candidate_sha256": sha(candidate), "members_sha256": sha(args.out / "prediction_members.csv.gz"),
        "nn_manifest_sha256": sha(args.nn / "nn_manifest.json"), "script_sha256": sha(Path(__file__)),
        "weather": "Realised hindsight; not an operational forecast", "kaggle_score": None})
    print("FINAL12 CANDIDATE VERIFIED; NOT SUBMITTED", candidate, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("prepare", "fit", "blend"))
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--saved", type=Path)
    p.add_argument("--summary", type=Path)
    p.add_argument("--certificate", type=Path)
    p.add_argument("--matrix", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=range(1, 7))
    p.add_argument("--members", type=Path, nargs="+")
    p.add_argument("--nn", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.root:
        r3.ROOT = args.root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    {"prepare": prepare, "fit": fit, "blend": blend}[args.step](args)


if __name__ == "__main__":
    main()
