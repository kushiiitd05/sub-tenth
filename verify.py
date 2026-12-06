"""Check Sub-Tenth's claims against its saved records, using only the Python standard library.

This can't confirm the records with Kaggle. It checks that the records, README and experiment table agree.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BANNED = ("world record", "state of the art", "sota", "#1", "rank 1", "first place", "official winner")


def submissions() -> list[dict[str, str]]:
    with (RESULTS / "submissions.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def evaluation() -> dict[str, object]:
    return json.loads((RESULTS / "kaggle_evaluation.json").read_text())


def round_results() -> dict[tuple[int, str], tuple[float, bool]]:
    """(round, test name) -> (mean gain, passed), from every saved round summary."""
    found: dict[tuple[int, str], tuple[float, bool]] = {}
    for path in (RESULTS / "rounds").glob("round*.json"):
        number, data = int(path.stem.removeprefix("round")), json.loads(path.read_text())
        if number == 13:
            tests = {"xgbwin": data}
        elif number == 15:
            tests = {"gap": data["gap"]}
        else:
            tests = data["comparisons"] if number == 3 else data["results"]
        for name, test in tests.items():
            key = next(k for k in ("mean_clean_gain", "mean_test_like_gain", "mean_gain") if k in test)
            found[(number, name)] = (float(test[key]), bool(test["PASS"]))
    return found


def table_results() -> dict[tuple[int, str], tuple[float, bool]]:
    """The same values, read from docs/EXPERIMENTS.md."""
    found: dict[tuple[int, str], tuple[float, bool]] = {}
    for line in (ROOT / "docs" / "EXPERIMENTS.md").read_text().splitlines():
        match = re.match(r"\| (\d+) \| .*\(`([^`]+)`\)\**\s*\| ([+-]?[\d.]+)[^|]* \| (.+) \|$", line)
        if match:
            number, name, gain, result = match.groups()
            found[(int(number), name)] = (float(gain), result.replace("*", "").startswith("Pass"))
    return found


def unsupported_claims(text: str) -> list[str]:
    """Banned phrases in the visible text. Link addresses are ignored because heading links can contain '#1'."""
    visible = re.sub(r"\]\([^)]*\)", "]", text).lower()
    return [phrase for phrase in BANNED if phrase in visible]


def check() -> dict[str, float]:
    rows, record, readme = submissions(), evaluation(), (ROOT / "README.md").read_text()
    first, last = rows[0], rows[-1]
    private, winner = float(record["private"]), float(record["historic_private_winner"])
    if last["ref"] != record["ref"] or float(last["private_rmspe"]) != private:
        raise ValueError("the submission history and Kaggle record differ")
    if not private < winner or not private < 0.1 or record["post_deadline_unranked"] is not True:
        raise ValueError("the headline result isn't supported")
    margin = round(winner - private, 5)
    # The November sprint: first entry to the first sub-0.10 entry (December entries have no recorded times yet).
    november = record["november_best"]
    nov_row = next(r for r in rows if r["ref"] == november["ref"])
    if float(nov_row["private_rmspe"]) != float(november["private"]):
        raise ValueError("the November record and submission history differ")
    elapsed = datetime.fromisoformat(nov_row["submitted_utc"]) - datetime.fromisoformat(first["submitted_utc"])
    hours, minutes = divmod(int(elapsed.total_seconds()) // 60, 60)
    claims = (f"{private:.5f}", f"{winner:.5f}", f"{float(first['private_rmspe']):.5f}", f"{margin:.5f}",
              f"{float(november['private']):.5f}",
              f"{100 * margin / winner:.2f}%", f"{hours} hours {minutes} minutes", f"{len(rows)} late entries",
              "late, unranked", "actual weather")
    text = " ".join(readme.replace("*", "").replace(">", " ").split())
    missing = [claim for claim in claims if claim not in text]
    if missing:
        raise ValueError(f"missing from the README: {missing}")
    if unsupported_claims(text):
        raise ValueError(f"the evidence doesn't support these README claims: {unsupported_claims(text)}")
    saved, table = round_results(), table_results()
    if set(saved) != set(table):
        raise ValueError(f"the experiment table and records cover different tests: {sorted(set(saved) ^ set(table))}")
    for key, (gain, passed) in saved.items():
        if passed != table[key][1] or abs(gain - table[key][0]) > 6e-6:
            raise ValueError(f"round {key[0]} {key[1]}: the table doesn't match the record")
    means = json.loads((RESULTS / "rounds" / "round15.json").read_text())["no_weather_report_only"]["means"]["clean"]
    weather_cost = means["without_weather"] - means["with_weather"]
    if f"{weather_cost:.4f}" not in text:
        raise ValueError("the weather cost in the README doesn't match round 15")
    return {"private": private, "winner": winner, "margin": margin, "weather_cost": round(weather_cost, 5),
            "tests": len(saved), "passes": sum(passed for _, passed in saved.values())}


if __name__ == "__main__":
    result = check()
    print(f"Private RMSPE {result['private']:.5f} vs 2015 winning score {result['winner']:.5f} "
          f"({result['margin']:.5f} lower; late, unranked, uses actual weather)")
    print(f"All {result['tests']:.0f} test results match the saved records ({result['passes']:.0f} passed)")
    print(f"Validation RMSPE is {result['weather_cost']:.5f} higher without weather")
    print("ALL CLAIMS MATCH THE SAVED RECORDS")
