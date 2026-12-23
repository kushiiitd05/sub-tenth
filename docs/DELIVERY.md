# Delivery status

Checked 30 Nov 2026; updated 6 Dec 2026 for the December entries. Explainer added 23 Dec 2026. The repository is public. Posting the video elsewhere is a
separate decision.

| Deliverable | Status and evidence |
|---|---|
| Project story | README starts with the internship test, without naming a company or disclosing the test |
| Final result | `results/kaggle_evaluation.json`: private RMSPE 0.09571 (Dec 2026; November best 0.09983 kept in `november_best`); late, unranked, actual-weather hindsight |
| Submission trajectory | Twelve entries, eleven different forecast files; `results/submissions.csv` and `assets/journey.png`. December submission times are filled in from the Kaggle CLI |
| Experiment record | All 40 documented arms match their saved summaries; ten passed their stated rules. December rules and results: `docs/r16/` to `docs/r20_cat/` |
| Three charts | `assets/journey.png`, `assets/experiments.png`, `assets/weather.png`; generated from saved records by `tools/make_chart.py` |
| Sources | `docs/REFERENCES.md` credits the winner's write-up, entity embeddings, the network description and external data |
| Explainer | `assets/sub-tenth-explainer.mp4`: 1080 × 1080, H.264/AAC, 30 fps, 79 seconds, AI narration; full-quality 1:1 and 9:16 files stay local in `videos/` |
| Video | `assets/sub-tenth.mp4`: 1920 × 1080, H.264/AAC, 30 fps, 25 seconds, 750 video frames |
| Audio | Decoded mean volume −16.6 dBFS; peak −1.5 dBFS. No sample clipping detected |
| Poster | `assets/video-cover.jpg`; the settled final score and its comparison conditions are also shown in frame zero |
| Share text | `docs/SHARE_COPY.md`; draft only |
| Privacy review | No infrastructure identifiers or private machine paths found in tracked text; licence uses the public account name |
| Local checks | `python verify.py` and all four `unittest` cases pass (6 Dec 2026) |
| Automation | `.github/workflows/verify.yml` runs both checks on pushes and pull requests |

## Reproduction scope

The score, experiment and README checks work without the dataset or third-party packages. The three charts are generated
from the saved records. The training code is a research snapshot: a complete retrain still needs licensed competition data,
external covariates and the preparation/qualification work described in [REPRODUCE.md](REPRODUCE.md). No full retraining was
run during this delivery review, and the saved result was not changed.

## Separate from DSC10

Sub-Tenth is the original Rossmann forecasting project, separate from the DSC10 course submission. It has its own repository,
story, experiment records and media. Its RMSPE scores and forecast dates are not interchangeable with the course's RMSLE results.

No resume files or personal contact details are included in this repository.
