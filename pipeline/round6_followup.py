"""Rossmann round 6 follow-up: does round 6's XGBoost winner still help inside the round 7 blend?

Round 6 compared `full3+xgb3` with six `full` LightGBM models and no networks, and it passed. The round 7 blend already
gets variety from its networks, so XGBoost has to prove itself again there:
  candidate  0.7 x (`full` 1-3 and `xgb` 1-3) + 0.3 x six `nn` networks, in log space
  reference  0.7 x `full` 1-6 + 0.3 x the same six networks (the round 7 winner)

No model is trained. The rules are exactly round 8's, applied by `round8.judge`, and were written down before this
comparison was run: mean TEST-LIKE gain >= 0.0015, at least 4 of 6 windows better, both summer windows better, a
positive mean gain over the two latest windows, a positive mean gain for each of three replicate pairs, and a mean
all-store score that does not get worse. The round 6 result was already known, and every window has been used before,
so this is not an independent test. Scores without Carnival week and 3 October are diagnostics and can never pass.
Weather is REALISED (hindsight). Nothing here is submitted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import round3 as r3
import round7_nn as r7
import round8 as r8
import round9 as r9

ARM = "xgb"
CANDIDATE = (*(f"full_{m}" for m in r8.MEMBERS), *(f"{ARM}_{m}" for m in r8.MEMBERS))


def load_window(window: str, round6_out: Path, nn_out: Path, test_like: pd.DataFrame) -> pd.DataFrame:
    frame = r7.load_window(window, round6_out, nn_out, test_like)
    for member in r8.MEMBERS:
        part = pd.read_csv(r3.prediction_path(round6_out, window, ARM, member)).astype({"Sales": float})
        joined = frame.merge(part.rename(columns={"Prediction": f"{ARM}_{member}"}),
                             on=[*r3.KEYS, "Sales", "Horizon"], how="inner", validate="one_to_one")
        if len(joined) != len(part) or len(joined) != len(frame):
            raise ValueError(f"{window}/{ARM}/{member}: scored rows or targets differ")
        frame = joined
    return frame


def clean_gain(frame: pd.DataFrame) -> float:
    rows = frame[frame["TestLike"] & ~r9.special_days(frame["Date"])]
    sales = rows["Sales"].to_numpy()
    return r3.rmspe(sales, r8.blend(rows, r8.REFERENCE)) - r3.rmspe(sales, r8.blend(rows, CANDIDATE))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round6", type=Path, required=True, help="round 6 output folder")
    parser.add_argument("--nn", type=Path, required=True, help="round 7 output folder")
    parser.add_argument("--test-csv", type=Path, required=True, help="real test.csv, used only for its list of stores")
    parser.add_argument("--out", type=Path, required=True, help="JSON file to write")
    args = parser.parse_args()
    round6 = json.loads((args.round6 / "summary.json").read_text())
    if round6["smoke_test"] or not round6["results"]["full3+xgb3"]["PASS"]:
        raise ValueError("full3+xgb3 did not pass round 6")
    test_like = r7.test_like_keys(args.test_csv)
    frames = {w: load_window(w, args.round6, args.nn, test_like) for w in r8.WINDOWS}
    clean = {w: clean_gain(f) for w, f in frames.items()}
    result = {"gate": r8.GATE, "nn_weight": r7.NN_WEIGHT, "result": r8.judge(ARM, frames),
              "diagnostic_clean_gains": clean, "diagnostic_mean_clean_gain": float(np.mean(list(clean.values())))}
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))
    print("ROUND6 FOLLOW-UP COMPLETE", flush=True)


if __name__ == "__main__":
    main()
