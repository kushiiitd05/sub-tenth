"""Build artifacts/v3/bundle (and bundle.tar.gz) for round3.py, with all dated data cut off at 2015-06-13.

Usage: python make_bundle.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CODEX = PROJECT.parent / "research_continuation_2026-11-29"
BUNDLE = PROJECT / "artifacts" / "v3" / "bundle"
CUTOFF = pd.Timestamp("2015-06-13")

COPIES = {
    **{f"scripts/{n}.py": PROJECT / "scripts" / f"{n}.py"
       for n in ("features", "gap_features", "lag_features", "schedule_features", "store_cluster")},
    "codex/run_study.py": CODEX / "rossmann_origin_study" / "run_study.py",
    "codex/winner_features.py": CODEX / "round2" / "winner_features.py",
    "codex/build_cache.py": CODEX / "round2" / "build_cache.py",
    "data/store.csv": PROJECT / "data" / "store.csv",
    "external/store_states.csv": PROJECT / "external" / "store_states.csv",
    "external/state_names.csv": PROJECT / "external" / "state_names.csv",
    "external/summer_holidays.csv": HERE / "summer_holidays.csv",
    "round3.py": HERE / "round3.py",
    "test_round3.py": HERE / "test_round3.py",
}


def write_until_cutoff(source: Path, target: Path) -> None:
    table = pd.read_csv(source, low_memory=False, dtype={"StateHoliday": str})
    kept = table[pd.to_datetime(table["Date"]) <= CUTOFF]
    target.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(target, index=False)
    print(f"{target.name}: {len(kept)} rows, last date {kept['Date'].max()}")


def main() -> None:
    for relative, source in COPIES.items():
        target = BUNDLE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    write_until_cutoff(PROJECT / "data" / "train.csv", BUNDLE / "data" / "train.csv")
    write_until_cutoff(PROJECT / "external" / "weather.csv", BUNDLE / "external" / "weather.csv")
    files = sorted(p for d in ("scripts", "codex", "data", "external") for p in (BUNDLE / d).glob("*.*"))
    files += [BUNDLE / "round3.py", BUNDLE / "test_round3.py"]
    hashes = {str(p.relative_to(BUNDLE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = BUNDLE / "manifest.json"
    manifest.write_text(json.dumps({"cutoff": str(CUTOFF.date()), "sha256": hashes}, indent=2))
    archive = BUNDLE.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        for path in [*files, manifest]:
            tar.add(path, arcname=str(path.relative_to(BUNDLE)))
    print(f"{archive}: {archive.stat().st_size / 1e6:.1f} MB, {len(files)} files")


if __name__ == "__main__":
    main()
