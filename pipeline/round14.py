"""Rossmann round 14: does TabM, a modern tabular network that sees all the features, improve the 0.09983 blend?

Model: TabM with piecewise-linear embeddings (Gorishniy et al., ICLR 2025, arXiv:2410.24210), from the official
Apache-2.0 packages tabm 0.0.3 and rtdl_num_embeddings 0.0.12. Architecture defaults (32 members that share most
weights), 48 bins, 16-value embeddings, AdamW (lr 0.002, weight decay 0.0003) and gradient clipping at 1.0 follow the
official README and example. Our choices, fixed in advance, are batch size 2,048, 5% warm-up followed by cosine decay,
and bfloat16.

Data: the same dense rows as round 12's `winner` models, and its 135 features except the store number. Six are treated
as categories. TabM therefore knows each store only through its features, not through its number. The target is log
sales minus `W12_School365` (the store's usual log sales for that weekday, promotion and school-holiday status, up to
the origin). Predictions are multiplied by round 6's fixed 0.985.

Tuning: only the loss (absolute or squared error) and the number of epochs (4, 8 or 16) are chosen. The choice uses
two seeds on 27 April to 13 June 2014, without public holidays. This block was not scored before, and it ends before
every scored window starts. It uses only training rows dated up to 26 April 2014. The lowest mean RMSPE wins; a tie
goes to fewer epochs, then absolute error. The choice is then fixed for all six windows.

Arms, with the same number of models as the reference (0.7 x six `winner` LightGBM + 0.3 x six `nn`, in log space):
  net   `winner` 1-6, with `nn` 1-3 and `tabm` 1-3 in the 0.3 network part
  rich  `winner` 1-3 and `tabm` 1-3 in the 0.7 part, with all six `nn` networks

The rules are exactly round 13's, fixed before any TabM model was trained. They use CLEAN rows: mean gain >= 0.0015;
at least 5 of 6 windows improve, including each summer window and each latest window; all three replicate pairs
improve; days 20-48, school holidays and the all-rows mean do not get worse. If both arms pass, use `net` unless
`rich` has a mean CLEAN gain at least 0.0005 larger. All six windows have been used before, so a pass may be partly
luck. TabM's score alone is a diagnostic and can never pass.
Weather is REALISED (hindsight). Development data stops at 2015-06-13. Nothing here is submitted.

Steps: `prepare` runs in the feature environment and writes plain NumPy files. `tune`, `choose` and `fit` read only
those files, so they can run in the PyTorch environment, which has a different pandas version.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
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
TUNE_WINDOW = "2014-04-26"
MEMBERS = r8.MEMBERS
KIND = "tabm"
TUNE_SEEDS = (101, 102)
LOSSES = ("mae", "mse")
EPOCH_GRID = (4, 8, 16)
BATCH_SIZE = 2048
LEARNING_RATE, WEIGHT_DECAY, CLIP_NORM, WARMUP_SHARE = 2e-3, 3e-4, 1.0, 0.05
N_BINS, D_EMBEDDING = 48, 16
FIT_ROWS, BIN_ROWS = 200_000, 100_000
PREPROCESS_SEED = 0
BASELINE = "W12_School365"
EXCLUDED = ("Store",)
CATEGORICAL = ("DayOfWeek", "StateHolidayCat", "StoreTypeCat", "AssortmentCat", "StateCode", "StoreCluster")
FLAG_SHARE = (0.01, 0.99)
GATE = 0.0015
COMPLEXITY_MARGIN = 0.0005
ARMS = ("net", "rich")


@dataclass(frozen=True)
class Inputs:
    train_num: np.ndarray
    train_cat: np.ndarray
    hold_num: np.ndarray
    hold_cat: np.ndarray
    cardinalities: tuple[int, ...]
    bin_rows: np.ndarray


# ---------------------------------------------------------------------------------------------------------------
# Feature environment: export plain arrays


def prepare(window: str, cache: Path, extra9: Path, extra12: Path, out: Path) -> None:
    origin = pd.Timestamp(window)
    origins = r3.training_origins(window, r6.DENSE.offsets)
    columns = [*r3.make_context(r3.load_raw()).features, *r12.ARMS["winner"]]
    if len(columns) != 135 or len(set(columns)) != len(columns):
        raise ValueError("expected 135 different features")
    rows = r9.add_extras(r9.add_extras(r4.training_rows(cache, window, r6.DENSE), extra9, origins), extra12, origins)
    hold = r3.load_blocks(cache, [origin])
    hold = hold[hold["Sales"] > 0].reset_index(drop=True)
    hold = r9.add_extras(r9.add_extras(hold, extra9, [origin]), extra12, [origin])
    ahead = (hold["Date"] - origin).dt.days
    if rows["Date"].max() > origin or not ahead.between(1, r3.HORIZON).all():
        raise ValueError(f"{window}: training and scored dates are wrong")
    if rows[BASELINE].isna().any() or hold[BASELINE].isna().any():
        raise ValueError(f"{window}: the baseline has gaps")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train_x.npy", rows[columns].to_numpy("float32"))
    np.save(out / "train_log_sales.npy", np.log(rows["Sales"].to_numpy(float)))
    np.save(out / "hold_x.npy", hold[columns].to_numpy("float32"))
    hold[[*r3.KEYS, "Sales", "Horizon"]].to_csv(out / "hold.csv", index=False)
    (out / "meta.json").write_text(json.dumps({
        "window": window, "columns": columns, "train_rows": len(rows), "hold_rows": len(hold),
        "last_training_date": str(rows["Date"].max().date()), "hold_dates": [str(hold["Date"].min().date()),
                                                                              str(hold["Date"].max().date())]}))
    print(f"prepared {window}: {len(rows)} training rows, {len(hold)} scored rows", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# PyTorch environment: preprocessing and training


def encode_categories(train: np.ndarray, hold: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Codes from 1 for values seen in training; 0 means missing or not seen in training."""
    def encode(column: np.ndarray, values: np.ndarray) -> np.ndarray:
        position = np.minimum(np.searchsorted(values, column), len(values) - 1)
        return np.where(~np.isnan(column) & (values[position] == column), position + 1, 0)

    known = [np.unique(column[~np.isnan(column)]) for column in train.T]
    if any(len(values) == 0 for values in known):
        raise ValueError("a category has no values in training")
    encoded = [np.column_stack([encode(c, v) for c, v in zip(part.T, known)]).astype("int64") for part in (train, hold)]
    return encoded[0], encoded[1], tuple(len(values) + 1 for values in known)


def scale_numeric(train: np.ndarray, hold: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantile-normal scaling fitted on training rows; gaps become 0, with a flag where training has enough gaps."""
    from sklearn.preprocessing import QuantileTransformer

    rng = np.random.default_rng(PREPROCESS_SEED)
    chosen = rng.choice(len(train), size=min(FIT_ROWS, len(train)), replace=False)
    sample = train[chosen].astype("float64")
    share = np.isnan(train).mean(axis=0)
    flagged = np.flatnonzero((share >= FLAG_SHARE[0]) & (share <= FLAG_SHARE[1]))
    varied = np.flatnonzero([len(np.unique(column[~np.isnan(column)])) > 1 for column in sample.T])
    noise = rng.normal(0.0, 1e-5, size=(len(sample), len(varied)))
    scaler = QuantileTransformer(n_quantiles=max(min(len(sample) // 30, 1000), 10), output_distribution="normal",
                                 subsample=None, random_state=PREPROCESS_SEED).fit(sample[:, varied] + noise)

    def transform(part: np.ndarray) -> np.ndarray:
        chunks = [np.nan_to_num(scaler.transform(chunk[:, varied].astype("float64")), nan=0.0).astype("float32")
                  for chunk in np.array_split(part, max(1, len(part) // 200_000))]
        return np.hstack([np.vstack(chunks), np.isnan(part[:, flagged]).astype("float32")])

    train_out, hold_out = transform(train), transform(hold)
    bin_rows = chosen[:BIN_ROWS]
    usable = np.ptp(train_out[bin_rows], axis=0) > 0
    return train_out[:, usable], hold_out[:, usable], bin_rows


def make_inputs(train_x: np.ndarray, hold_x: np.ndarray, columns: list[str]) -> Inputs:
    cats = [columns.index(name) for name in CATEGORICAL]
    nums = [i for i, name in enumerate(columns) if name not in (*CATEGORICAL, *EXCLUDED)]
    train_cat, hold_cat, cardinalities = encode_categories(train_x[:, cats], hold_x[:, cats])
    train_num, hold_num, bin_rows = scale_numeric(train_x[:, nums], hold_x[:, nums])
    if not np.isfinite(train_num).all() or not np.isfinite(hold_num).all():
        raise ValueError("scaled inputs are not finite")
    return Inputs(train_num, train_cat, hold_num, hold_cat, cardinalities, bin_rows)


def load_data(folder: Path, smoke: bool) -> tuple[Inputs, np.ndarray, np.ndarray, pd.DataFrame, dict[str, object]]:
    """Model inputs, the training target, the scored rows' baseline, the scored rows and their details."""
    meta = json.loads((folder / "meta.json").read_text())
    columns = list(meta["columns"])
    train_x, hold_x = np.load(folder / "train_x.npy"), np.load(folder / "hold_x.npy")
    log_sales = np.load(folder / "train_log_sales.npy")
    hold = pd.read_csv(folder / "hold.csv")
    if len(train_x) != meta["train_rows"] or len(log_sales) != len(train_x) or len(hold) != len(hold_x):
        raise ValueError("the prepared files do not match")
    if pd.Timestamp(meta["last_training_date"]) > pd.Timestamp(meta["window"]):
        raise ValueError("a training target is later than the origin")
    base = columns.index(BASELINE)
    target = log_sales - train_x[:, base].astype(float)
    holiday = hold_x[:, columns.index("StateHolidayCat")]
    if smoke:
        keep = np.random.default_rng(1).choice(len(train_x), size=min(60_000, len(train_x)), replace=False)
        train_x, target = train_x[keep], target[keep]
    started = time.time()
    inputs = make_inputs(train_x, hold_x, columns)
    print(f"{meta['window']}: inputs ready in {time.time() - started:.0f}s: {inputs.train_num.shape[1]} numeric, "
          f"categories {inputs.cardinalities}", flush=True)
    return inputs, target, hold_x[:, base].astype(float), hold.assign(StateHolidayCat=holiday), meta


def train_and_predict(inputs: Inputs, target: np.ndarray, loss_name: str, epochs: int, seed: int,
                      device: str) -> np.ndarray:
    """Train TabM and return the mean of its members' target predictions for the scored rows."""
    import rtdl_num_embeddings
    import torch
    from tabm import TabM

    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    num = torch.as_tensor(inputs.train_num, device=device)
    cat = torch.as_tensor(inputs.train_cat, device=device)
    mean, spread = float(target.mean()), float(target.std())
    y = torch.as_tensor((target - mean) / spread, dtype=torch.float32, device=device)
    bins = rtdl_num_embeddings.compute_bins(num[torch.as_tensor(inputs.bin_rows, device=device)].cpu(), n_bins=N_BINS)
    model = TabM.make(
        n_num_features=num.shape[1], cat_cardinalities=list(inputs.cardinalities), d_out=1,
        num_embeddings=rtdl_num_embeddings.PiecewiseLinearEmbeddings(bins, d_embedding=D_EMBEDDING, activation=False,
                                                                     version="B")).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total = epochs * math.ceil(len(y) / BATCH_SIZE)
    warmup = max(1, int(total * WARMUP_SHARE))

    def rate(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, rate)
    loss_function = torch.nn.functional.l1_loss if loss_name == "mae" else torch.nn.functional.mse_loss
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(y), device=device).split(BATCH_SIZE):
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                output = model(num[batch], cat[batch])
            # As TabM requires, the loss averages over its members; it does not use their mean prediction.
            members = output.squeeze(-1).float()
            loss = loss_function(members, y[batch].unsqueeze(1).expand_as(members))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimiser.step()
            scheduler.step()
    model.eval()
    hold_num, hold_cat = torch.as_tensor(inputs.hold_num), torch.as_tensor(inputs.hold_cat)
    parts = []
    with torch.inference_mode():
        for a, b in zip(hold_num.split(4096), hold_cat.split(4096)):
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                output = model(a.to(device), b.to(device))
            parts.append(output.squeeze(-1).float().mean(dim=1).cpu())
    return torch.cat(parts).numpy().astype(float) * spread + mean


def to_sales(prediction: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    return np.exp(prediction + baseline) * r6.LOG_SCALE


def tune(data: Path, out: Path, losses: list[str], device: str, smoke: bool) -> None:
    inputs, target, baseline, hold, meta = load_data(data, smoke)
    if meta["window"] != TUNE_WINDOW or pd.Timestamp(meta["hold_dates"][1]) > pd.Timestamp(WINDOWS[0]):
        raise ValueError("tuning must use the unscored block that ends before the first scored window")
    scored = hold["StateHolidayCat"].eq(0).to_numpy()
    sales = hold["Sales"].to_numpy(float)
    results = []
    for loss_name in losses:
        for epochs in ((1,) if smoke else EPOCH_GRID):
            for seed in TUNE_SEEDS:
                started = time.time()
                pred = to_sales(train_and_predict(inputs, target, loss_name, epochs, seed, device), baseline)
                score = r3.rmspe(sales[scored], pred[scored])
                results.append({"loss": loss_name, "epochs": epochs, "seed": seed, "rmspe": score,
                                "seconds": round(time.time() - started)})
                print("TUNE", results[-1], flush=True)
                out.write_text(json.dumps({"smoke": smoke, "scored_rows": int(scored.sum()), "results": results},
                                          indent=2))


def choose_config(results: list[dict[str, object]]) -> dict[str, object]:
    """The lowest mean RMSPE over both seeds; a tie goes to fewer epochs, then to absolute error."""
    expected = {(loss, epochs, seed) for loss in LOSSES for epochs in EPOCH_GRID for seed in TUNE_SEEDS}
    found = [(str(r["loss"]), int(r["epochs"]), int(r["seed"])) for r in results]
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError("the tuning results are incomplete or repeated")
    if not all(math.isfinite(float(r["rmspe"])) for r in results):
        raise ValueError("a tuning score is not finite")
    means = {(loss, epochs): float(np.mean([r["rmspe"] for r in results
                                            if r["loss"] == loss and r["epochs"] == epochs]))
             for loss in LOSSES for epochs in EPOCH_GRID}
    loss, epochs = min(means, key=lambda key: (means[key], key[1], LOSSES.index(key[0])))
    return {"loss": loss, "epochs": epochs, "mean_rmspe": means[(loss, epochs)],
            "all_means": {f"{a}_{b}": value for (a, b), value in means.items()}}


def fit(data: Path, out: Path, config: dict[str, object], device: str, smoke: bool) -> None:
    window = str(json.loads((data / "meta.json").read_text())["window"])
    if window not in WINDOWS:
        raise ValueError("only the six scored windows can be fitted")
    pending = r10.pending_members(out, window, KIND, MEMBERS)
    if not pending:
        return
    inputs, target, baseline, hold, _ = load_data(data, smoke)
    epochs = 1 if smoke else int(config["epochs"])
    for member in pending:
        started = time.time()
        pred = to_sales(train_and_predict(inputs, target, str(config["loss"]), epochs, member, device), baseline)
        r10.save_predictions(out, window, KIND, member, hold, pred)
        print(f"{window} member {member}: {epochs} epochs in {time.time() - started:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Scoring


def arm_members(arm: str | None) -> r10.Members:
    trees, networks = r12.models("winner")
    tabm = tuple(f"{KIND}_{m}" for m in MEMBERS)
    if arm == "net":
        return trees, (*networks[:len(MEMBERS)], *tabm)
    if arm == "rich":
        return (*trees[:len(MEMBERS)], *tabm), networks
    return trees, networks


def arm_pair(arm: str | None, member: int) -> r10.Members:
    trees, networks = r12.pair("winner", member)
    if arm == "net":
        return trees, (networks[0], f"{KIND}_{member}")
    if arm == "rich":
        return (trees[0], f"{KIND}_{member}"), networks
    return trees, networks


def load_window(window: str, dirs: dict[str, Path], out: Path, test_like: pd.DataFrame,
                school: pd.DataFrame) -> pd.DataFrame:
    frame = r12.load_window(window, dirs["full"], dirs["nn"], dirs["winner"], test_like, school)
    for member in MEMBERS:
        part = pd.read_csv(r3.prediction_path(out, window, KIND, member)).astype({"Sales": float})
        joined = frame.merge(part.rename(columns={"Prediction": f"{KIND}_{member}"}),
                             on=[*r3.KEYS, "Sales", "Horizon"], how="inner", validate="one_to_one")
        if len(joined) != len(part) or len(joined) != len(frame):
            raise ValueError(f"{window}/{KIND}/{member}: scored rows or targets differ")
        frame = joined
    return frame


def choose_arm(results: dict[str, dict[str, object]]) -> str | None:
    chosen: str | None = None
    for arm in ARMS:
        if results[arm]["PASS"] and (chosen is None or float(results[arm]["mean_clean_gain"])
                                     >= float(results[chosen]["mean_clean_gain"]) + COMPLEXITY_MARGIN):
            chosen = arm
    return chosen


def summarise(dirs: dict[str, Path], out: Path, test_csv: Path) -> dict[str, object]:
    import round13 as r13

    if r13.GATE != GATE:
        raise ValueError("round 13's gate has changed")
    test_like = r7.test_like_keys(test_csv)
    school = r7.load_raw()[[*r3.KEYS, "SchoolHoliday"]]
    school = school.assign(Date=school["Date"].dt.strftime("%Y-%m-%d"))
    frames = {w: load_window(w, dirs, out, test_like, school) for w in WINDOWS}
    clean_rows = {w: f[f["Clean"]] for w, f in frames.items()}
    late_rows = {w: f[f["Horizon"] >= r12.LATE_DAY] for w, f in clean_rows.items()}
    school_rows = {w: f[f["SchoolHoliday"] == 1] for w, f in clean_rows.items()
                   if int((f["SchoolHoliday"] == 1).sum()) >= r12.MIN_SCHOOL_ROWS}
    results: dict[str, dict[str, object]] = {}
    for arm in ARMS:
        clean, late, by_school, all_rows = (r12.gains(arm_members(arm), arm_members(None), parts)
                                            for parts in (clean_rows, late_rows, school_rows, frames))
        pairs = [r12.mean(r12.gains(arm_pair(arm, m), arm_pair(None, m), clean_rows)) for m in MEMBERS]
        checks = r13.make_checks(clean, pairs, late, by_school, all_rows)
        results[arm] = {"clean_gains": clean, "mean_clean_gain": r12.mean(clean), "days_20_48_gains": late,
                        "school_holiday_gains": by_school, "all_rows_gains": all_rows,
                        "mean_all_rows_gain": r12.mean(all_rows), "pair_mean_gains": pairs, "checks": checks,
                        "PASS": all(checks.values())}
    trees, networks = arm_members(None)
    groups = {"winner_six": trees, "nn_six": networks, "tabm_three": tuple(f"{KIND}_{m}" for m in MEMBERS)}

    def errors(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
        return r3.log_mean([frame[c].to_numpy() for c in columns]) / frame["Sales"].to_numpy() - 1.0

    alone = {name: float(np.mean([np.sqrt(np.mean(np.square(errors(f, columns)))) for f in clean_rows.values()]))
             for name, columns in groups.items()}
    overlap = {f"tabm_three_vs_{name}": float(np.mean(
        [np.corrcoef(errors(f, groups["tabm_three"]), errors(f, groups[name]))[0, 1] for f in clean_rows.values()]))
        for name in ("winner_six", "nn_six")}
    return {"gate": GATE, "nn_weight": r7.NN_WEIGHT, "results": results, "chosen": choose_arm(results),
            "diagnostic_alone_clean_rmspe": alone, "diagnostic_error_correlation": overlap}


def self_test() -> None:
    reference = arm_members(None)
    if reference != r12.models("winner"):
        raise AssertionError("the reference is wrong")
    for arm, tree_count, net_count in (("net", 0, 3), ("rich", 3, 0)):
        trees, networks = arm_members(arm)
        counts = [sum(name.startswith(KIND) for name in part) for part in (trees, networks)]
        if counts != [tree_count, net_count] or len(set(trees)) != 6 or len(set(networks)) != 6:
            raise AssertionError(f"{arm}: the members are wrong")
        for member in MEMBERS:
            ours, theirs = arm_pair(arm, member), arm_pair(None, member)
            changed = sum(a != b for x, y in zip(ours, theirs) for a, b in zip(x, y))
            if changed != 1 or any(len(part) != 2 for part in ours):
                raise AssertionError(f"{arm}: the replicate pairs are not matched")
    made_up = {"net": {"PASS": True, "mean_clean_gain": 0.0020}, "rich": {"PASS": True, "mean_clean_gain": 0.0024}}
    if choose_arm(made_up) != "net" or choose_arm({**made_up, "net": {"PASS": False, "mean_clean_gain": 1}}) != "rich":
        raise AssertionError("the arm choice rule is wrong")

    grid = [{"loss": loss, "epochs": epochs, "seed": seed, "rmspe": 0.1}
            for loss in LOSSES for epochs in EPOCH_GRID for seed in TUNE_SEEDS]
    tie = choose_config(grid)
    better = choose_config([{**r, "rmspe": 0.09} if (r["loss"], r["epochs"]) == ("mse", 16) else r for r in grid])
    if (tie["loss"], tie["epochs"], better["loss"], better["epochs"]) != ("mae", 4, "mse", 16):
        raise AssertionError("the settings choice is wrong")
    for bad in (grid[:-1], [*grid[:-1], grid[0]], [*grid[:-1], {**grid[-1], "rmspe": float("nan")}]):
        try:
            choose_config(bad)
        except ValueError:
            continue
        raise AssertionError("bad tuning results were accepted")

    train_cat, hold_cat, sizes = encode_categories(np.array([[1.0], [3.0], [np.nan]]),
                                                   np.array([[3.0], [2.0], [9.0], [np.nan]]))
    if train_cat[:, 0].tolist() != [1, 2, 0] or hold_cat[:, 0].tolist() != [2, 0, 0, 0] or sizes != (3,):
        raise AssertionError("category codes are wrong")
    rng = np.random.default_rng(3)
    train = rng.normal(size=(5000, 4)).astype("float32")
    train = np.where(np.array([False, False, True, False]) & (rng.random((5000, 1)) < 0.5), np.nan, train)
    train = np.where(np.array([False, True, False, False]), 1.0, train).astype("float32")
    hold = train[:200]
    scaled, hold_scaled, rows = scale_numeric(train, hold)
    if scaled.shape != (5000, 4) or not np.allclose(scaled[:200], hold_scaled) or len(rows) != 5000:
        raise AssertionError("numeric scaling is wrong: one constant column should go, and one gap flag should appear")
    if not np.array_equal(scaled[:, -1], np.isnan(train[:, 2]).astype("float32")):
        raise AssertionError("the missing-value flag is wrong")
    changed, _, _ = scale_numeric(train, hold * 100.0)
    if not np.array_equal(changed, scaled):
        raise AssertionError("scored rows changed the training inputs")
    print("SELF TEST PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("self-test", "prepare", "tune", "choose", "fit", "summarise"))
    parser.add_argument("--window", choices=(TUNE_WINDOW, *WINDOWS), help="prepare: forecast origin")
    parser.add_argument("--cache", type=Path, help="prepare: existing block cache (read only)")
    parser.add_argument("--extra9", type=Path, help="prepare: round 9's feature tables (read only)")
    parser.add_argument("--extra12", type=Path, help="prepare: round 12's feature tables (read only)")
    parser.add_argument("--data", type=Path, help="tune and fit: one prepared window")
    parser.add_argument("--out", type=Path, help="output folder; tune and choose write a JSON file")
    parser.add_argument("--losses", nargs="+", choices=LOSSES, default=list(LOSSES), help="tune: losses to try")
    parser.add_argument("--tuning", type=Path, nargs="+", help="choose: tuning result files")
    parser.add_argument("--config", type=Path, help="fit: the chosen settings")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="one epoch on 60,000 rows; not a result")
    parser.add_argument("--full", type=Path, help="summarise: round 6 output folder")
    parser.add_argument("--nn", type=Path, help="summarise: round 7 output folder")
    parser.add_argument("--winner", type=Path, help="summarise: round 12 output folder")
    parser.add_argument("--test-csv", type=Path, help="summarise: real test.csv, used only for its list of stores")
    args = parser.parse_args()
    r6.check_design()
    if args.step == "self-test":
        self_test()
        return
    required = {"prepare": ("window", "cache", "extra9", "extra12", "out"), "tune": ("data", "out"),
                "choose": ("tuning", "out"), "fit": ("data", "out", "config"),
                "summarise": ("out", "full", "nn", "winner", "test_csv")}
    missing = [name for name in required[args.step] if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.step} needs: " + ", ".join("--" + name.replace("_", "-") for name in missing))
    if args.step == "prepare":
        prepare(args.window, args.cache, args.extra9, args.extra12, args.out)
    elif args.step == "tune":
        tune(args.data, args.out, args.losses, args.device, args.smoke)
    elif args.step == "choose":
        files = [json.loads(path.read_text()) for path in args.tuning]
        if any(content["smoke"] for content in files):
            parser.error("smoke results cannot choose the settings")
        config = choose_config([result for content in files for result in content["results"]])
        args.out.write_text(json.dumps(config, indent=2))
        print("CHOSEN", json.dumps(config), flush=True)
    elif args.step == "fit":
        fit(args.data, args.out, json.loads(args.config.read_text()), args.device, args.smoke)
    else:
        summary = summarise({"full": args.full, "nn": args.nn, "winner": args.winner}, args.out, args.test_csv)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1))
    print(f"ROUND14 {args.step.upper()} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
