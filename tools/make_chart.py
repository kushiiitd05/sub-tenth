"""Draw the three README charts from the saved records (needs matplotlib)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import verify  # noqa: E402

BG, INK, SOFT, GRID = "#0B0F1A", "#F2F5FA", "#8A94A6", "#1E2638"
BLUE, AMBER, GREEN = "#5B7CFA", "#FFB347", "#4ADE9C"
STEPS = {"59083803": "first blend", "59091706": "forecast\norigins", "59092488": "history\n+ weather",
         "59100826": "more\norigins", "59114287": "+ neural\nnetworks", "59122336": "135\nfeatures",
         "59364061": "calendar fix,\nold model", "59364064": "calendar features\n+ school layer",
         "59364309": "calendar\nonly (check)", "59364818": "school\nlayer v2", "59374821": "+ XGBoost"}
USED = {(3, "dense3"), (7, "nn"), (12, "winner"), (17, "calendar"), (18, "xgb")}
WINDOWS = {"2014-06-13": "13 Jun 14", "2014-07-31": "31 Jul 14", "2014-09-17": "17 Sep 14", "2015-01-20": "20 Jan 15",
           "2015-03-09": "9 Mar 15", "2015-04-26": "26 Apr 15"}


def canvas(title: str, note: str, size: tuple[float, float] = (11, 5.2)):
    fig, ax = plt.subplots(figsize=size, facecolor=BG)
    ax.set_facecolor(BG)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, pad=10, colors=SOFT)
    ax.set_title(title, color=INK, fontsize=17, weight="bold", loc="left", pad=18)
    fig.text(0.985, 0.015, note, color=SOFT, fontsize=9.5, ha="right")
    return fig, ax


def save(fig, name: str) -> None:
    fig.tight_layout(rect=(0.01, 0.045, 0.99, 1))
    fig.savefig(ROOT / "assets" / name, dpi=150, facecolor=BG)
    plt.close(fig)


def journey() -> None:
    rows = [r for r in verify.submissions() if r["ref"] in STEPS]
    winner = float(verify.evaluation()["historic_private_winner"])
    scores, x = [float(r["private_rmspe"]) for r in rows], list(range(len(rows)))
    fig, ax = canvas("Below a tenth: private RMSPE after each new submission",
                     "Late, unranked entries. From 'history + weather' on, all use actual weather (hindsight). "
                     "December entries (right of the line) were chosen after seeing earlier scores.", size=(13, 5.6))
    ax.axhline(winner, color=AMBER, lw=1.5, ls="--")
    ax.text(-0.1, winner - 0.0004, f"2015 winning score: {winner:.5f}", color=AMBER, fontsize=11, va="top")
    ax.plot(x, scores, color=BLUE, lw=3, marker="o", ms=9, zorder=3)
    ax.plot(x[-1], scores[-1], "o", color=GREEN, ms=15, zorder=4)
    for i, score in zip(x[:-1], scores):
        ax.text(i + 0.07, score + 0.0005, f"{score:.5f}", color=INK, ha="left", va="bottom", fontsize=12.5)
    ax.text(x[-1], scores[-1] - 0.0009, f"{scores[-1]:.5f}", color=GREEN, ha="center", va="top", fontsize=19,
            weight="bold")
    split = next(i for i, r in enumerate(rows) if r["ref"] == "59122336") + 0.5
    ax.axvline(split, color=GRID, lw=1.5)
    ax.text(split - 0.08, 0.1225, "Nov 2026", color=SOFT, fontsize=11, ha="right")
    ax.text(split + 0.08, 0.1225, "Dec 2026", color=SOFT, fontsize=11, ha="left")
    ax.set_xticks(x, [STEPS[r["ref"]] for r in rows], color=INK, fontsize=10)
    ax.set_xlim(-0.3, len(x) - 0.4)
    ax.set_ylim(0.0925, 0.1238)
    ax.set_yticks([])
    save(fig, "journey.png")


def experiments() -> None:
    results = sorted(verify.round_results().items())
    fig, ax = canvas(f"{len(results)} ideas tested, five are in the final recipe",
                     "Gain = drop in validation RMSPE. Baselines and pass marks changed, so don't rank rounds by height. "
                     "Hollow: failed one preset check, used after a later rule fix.", size=(13, 5.2))
    groups: dict[int, list[tuple[str, float, bool]]] = {}
    for (number, name), (gain, passed) in results:
        groups.setdefault(number, []).append((name, gain, passed))
    position, ticks = 0.0, []
    for number, tests in groups.items():
        start = position
        for name, gain, passed in tests:
            color = GREEN if (number, name) in USED else AMBER if passed else SOFT
            ax.vlines(position, 0, gain * 1000, color=color, lw=3)
            face = BG if (number, name) in USED and not passed else color
            ax.plot(position, gain * 1000, "o", color=color, markerfacecolor=face, markeredgewidth=2.5,
                    ms=12 if (number, name) in USED else 7, zorder=3)
            position += 1
        ticks.append(((start + position - 1) / 2, f"R{number}"))
        position += 0.9
    ax.axhline(0, color=SOFT, lw=1)
    ax.grid(axis="y", color=GRID)
    ax.set_xticks([t for t, _ in ticks], [label for _, label in ticks], color=INK, fontsize=11)
    ax.set_ylabel("validation gain (x 0.001)", color=SOFT, fontsize=11)
    for color, label in ((GREEN, "used"), (AMBER, "passed, not used"), (SOFT, "failed")):
        ax.plot([], [], "o", color=color, label=label)
    ax.legend(frameon=False, labelcolor=INK, fontsize=11, loc="upper right")
    save(fig, "experiments.png")


def weather() -> None:
    scores = json.loads((ROOT / "results" / "rounds" / "round15.json").read_text())["no_weather_report_only"]["rmspe"]["clean"]
    fig, ax = canvas("How much does knowing the weather help?",
                     "Validation RMSPE, lower is better. Each label is the date before a 48-day window starts. Not Kaggle scores.")
    for i, window in enumerate(WINDOWS):
        known, unknown = scores["with_weather"][window], scores["without_weather"][window]
        ax.vlines(i, known, unknown, color=GRID, lw=9)
        ax.plot(i, known, "o", color=GREEN, ms=12, zorder=3, label="with actual weather" if i == 0 else None)
        ax.plot(i, unknown, "o", color=AMBER, ms=12, zorder=3, label="without weather" if i == 0 else None)
        ax.text(i + 0.12, (known + unknown) / 2, f"+{unknown - known:.4f}", color=INK, fontsize=11.5, va="center")
    ax.grid(axis="y", color=GRID)
    ax.set_xticks(range(len(WINDOWS)), list(WINDOWS.values()), color=INK, fontsize=11)
    ax.set_xlim(-0.4, len(WINDOWS) - 0.4)
    ax.set_ylim(0.0915, 0.1062)
    ax.legend(frameon=False, labelcolor=INK, fontsize=11, loc="upper right")
    save(fig, "weather.png")


if __name__ == "__main__":
    journey()
    experiments()
    weather()
