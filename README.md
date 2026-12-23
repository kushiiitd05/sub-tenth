<h1 align="center">Sub-Tenth</h1>

<p align="center"><b>From 0.12178 to 0.09571 on Rossmann Store Sales: below 0.10, and 0.00450 below the 2015 winning score.</b></p>

<p align="center">
  <a href="https://github.com/kushiiitd05/sub-tenth/actions"><img alt="Claim checks" src="https://github.com/kushiiitd05/sub-tenth/actions/workflows/verify.yml/badge.svg"></a>
  <img alt="Private RMSPE 0.09571" src="https://img.shields.io/badge/private%20RMSPE-0.09571-1B36C4">
  <img alt="2015 winning score 0.10021" src="https://img.shields.io/badge/2015%20winning%20score-0.10021-4A515E">
  <img alt="Late and unranked" src="https://img.shields.io/badge/late-unranked-C77800">
</p>

![Private score after each submission, from 0.12178 to 0.09571](assets/journey.png)

| | Private RMSPE (lower is better) |
|---|---|
| My first entry | 0.12178 |
| 2015 winning score | 0.10021 |
| First entry below a tenth (Nov 2026) | 0.09983 |
| **Sub-Tenth now (Dec 2026)** | **0.09571** |

> **Before you compare:** this is a late, unranked entry made in 2026. It uses the **actual weather** on the days it forecasts,
> which nobody could have known six weeks ahead. The 2015 competitors also worked to a deadline without 11 more years of
> published ideas, including the winner's write-up. This isn't an official win or rank, and I don't claim a record.
> I made 12 late entries and saw every private score. In December those scores influenced what I tried next, so part of
> the December gain may be tuned to the leaderboard ([details](#december-down-to-009571)).

<p align="center"><a href="assets/sub-tenth-explainer.mp4"><img src="assets/explainer-cover.jpg" alt="Watch the Sub-Tenth explainer" width="480"></a><br><sub>▶ Watch the explainer (79 s, AI voice) · <a href="assets/sub-tenth.mp4">25-second version</a></sub></p>

## The story

**[Where it began](#how-i-got-here) · [Four breakthroughs](#1-train-the-way-you-forecast-011544) · [When progress stopped](#then-progress-stopped) · [Below a tenth](#below-a-tenth-009983) · [December: 0.09571](#december-down-to-009571) · [What I read](docs/REFERENCES.md)**

### How I got here
It started with an **internship test**, which got me into sales forecasting. Then, in a university course project, my group
worked with a sales dataset that had unfamiliar column names. While checking it, we found that it matched the public **Rossmann
Store Sales** data from Kaggle's 2015 competition: 1,115 stores, with the same 180 missing from the second half of 2014.

That led me to the original competition: predict daily sales for each store up to 48 days ahead, scored by RMSPE. The winning
private score was **0.10021**. I started this project to see how close I could get. Along the way, the winner's interview and
write-up, research papers, forum threads and open-source projects [gave me ideas to test](docs/REFERENCES.md).

**This is a separate project from DSC10.** Sub-Tenth follows the original Rossmann competition: 48-day forecasts for
1 Aug–17 Sep 2015, scored by RMSPE. The course project forecasts 42 days in June–July and uses RMSLE. Their model packages,
evaluation periods and reported scores are separate; the two metrics cannot be compared numerically.

### First try: 0.12178
My first entry blended LightGBM with TabPFN-TS, a pretrained forecasting model. Its private score was **0.12178**, about 22%
higher (worse) than the winning score. Four changes made the difference.

### 1. Train the way you forecast: 0.11544
In training, the first model built a row's features from sales up to the day before. In a real forecast, the last known sale can
be 48 days old. I rebuilt the training data around past **forecast origins**, so each row saw only what would have been known on
the day of that forecast. That version also added each store's state and used RMSPE weights.

### 2. Give it a longer memory: 0.11149
Next came averages for each store by weekday and promotion over 90, 365 and 730 days, plus a small trend model for each store. I
also added weather. It's actual weather, so from here on this is a **hindsight** result.

### 3. Learn from more starting points: 0.10751
The same past day can be a 5-day or a 37-day forecast, depending on where you start. Training on three sets of origins, 16 days
apart, improved all three validation windows.

### 4. Add a different kind of model: 0.10225
Six neural networks learned an embedding for each store and calendar feature. Their mistakes differed from the trees', so giving
them 30% of the blend improved all six validation windows. It was close, but still **0.00204 short of 0.10021**.

### Then progress stopped
Four rounds in a row failed. I tried fresher training rows, separate models for different forecast distances, month-end
features, summer timing and recent sales. **Not one passed the rules set before its run.**

Round 9 was the closest. It needed a gain of 0.0015 and got **0.001498**. I didn't round it up. **It stayed a fail.**

But it left a clue. The new growth and event features made the trees much better on their own, yet that test had replaced only
three of the six tree models. So round 12 was a new test with **stricter rules**: replace all six. A second version also added 19
history and calendar features, based on ideas in the 2015 winner's write-up. That version improved all six validation windows.

![All 40 tested ideas and their validation gains](assets/experiments.png)

### Below a tenth: 0.09983
The final blend was **70% six LightGBM models with 135 features and 30% six neural networks**. It scored **0.09983**, which is
0.00038 (0.38%) below the 2015 winning score. My first and last entries were **16 hours 45 minutes** apart.

### I tried to beat it again
I tested three more ideas: XGBoost, TabM (a newer neural network for tables) and models that ignore the latest month of sales.
**All three failed the same rules.** Then I removed the weather. Validation error rose by **0.0029**, several times the 0.0004
margin over the winning score at that point. I haven't submitted a no-weather version, so **the result still depends partly on
weather hindsight**.

![Validation error with and without weather in six windows](assets/weather.png)

### December: down to 0.09571
A week later I came back to the stuck model with a new question: **where exactly is it wrong?** I rebuilt the November model and
broke its validation errors down by store, date and calendar. Two misses stood out:
- **Back to school.** In the days after a state's summer school holidays end, stores with the widest range (Assortment c) sell
  far above normal: about **+27%** in Schleswig-Holstein, the same in 2013 and 2014. The model predicted almost none of it.
- **Payday.** The last business day of each month was under-forecast in all six validation windows.

What worked:
1. **Calendar features inside the trees** (round 17: summer-holiday timing, payday and closure counters): passed in all six
   windows. Alone it scored **0.09866**.
2. **A back-to-school correction layer** that moves each forecast part of the way towards the 2013–14 pattern, using only
   2013–14 sales and the official holiday dates. With it: **0.09719**, then **0.09656** with a sharper version. This layer was
   chosen from about 15 variants on one validation window, so it isn't pre-registered.
3. **XGBoost as a second tree family** (round 18): its mistakes differ from LightGBM's. Final score **0.09571**, which is
   0.00450 (4.49%) below the 2015 winning score. It failed one of five preset checks, and I revised that check **after** seeing
   the validation scores. The record says so.

What didn't: weather rebuilt from 505 official weather stations, calendar inputs in the networks, a weighting fix, closure
counters on their own, back-to-school learned inside the trees, and CatBoost as a third tree family.

**Read the December scores with care.** Before each new entry, I wrote down the expected range. But I saw every private
score, and the order of my choices used them. For example, a check entry showed that the back-to-school layer mattered, and
that led to the next entry. Details and the full table: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#december-2026-rounds-1620-and-five-more-late-entries).

## How the final model works

```mermaid
flowchart LR
    A[Past sales, up to each forecast origin] --> B[146 features]
    C[Promotions, holidays and store details] --> B
    W[State and actual weather: hindsight] --> B
    K[School-holiday ends, paydays, closures] --> B
    B --> T[6 LightGBM + 6 XGBoost models]
    C --> N[6 embedding networks]
    S[Store averages from past sales] --> N
    W --> N
    T -->|70%| F[Log-space blend]
    N -->|30%| F
    F --> L[Back-to-school correction]
    L --> P[Sales forecast]
```

| Part | Details |
|---|---|
| **Training rows** | About 2 million, made from 678,884 store-days seen from several forecast origins |
| **Trees** | 6 LightGBM models (1,000 trees each, weights that match RMSPE) and 6 XGBoost models (5,000 rounds on log sales), averaged equally |
| **Networks** | 6 residual networks with entity embeddings; their forecasts use a fixed 0.985 multiplier from published work |
| **Blend** | 70/30 in log space, fixed before the first blend was scored and never tuned |
| **Back-to-school layer** | For Assortment-c stores, 7 days before to 14 days after each state's first school day, moves the forecast 75% of the way towards the 2013–14 pattern |

## How I tried to avoid fooling myself
- **The rules came first.** From round 3 on, the pass rules were set before each round's models were trained. Near misses counted
  as fails, and the failed rounds are published here too.
- **The windows covered different seasons.** From round 6 on, every idea was tested on the same six 48-day windows, including two
  summer ones.
- **I tested for leaks.** The tests for the main feature builders change future sales and check that the features stay the same.
- **Those windows aren't untouched.** I reused them many times, so small validation gains may be luck.
- **I saw every Kaggle score.** I made 12 late entries (11 different files). In November, the preset validation rules, not
  those scores, decided what passed. In December the scores also shaped what I tried next, and two parts of the final entry
  (the back-to-school layer and one revised XGBoost check) were settled after looking at validation results.

Every test from round 3 onward is in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.

## Check the numbers
You don't need the data or any extra packages:

```bash
python verify.py
python -m unittest discover -s tests
```

`verify.py` recalculates the headline numbers from the saved score records in `results/`, checks the main README claims and
compares the round results with the experiment table. It can't check the records against Kaggle itself. GitHub runs the same
checks after every push. To retrain the models, see **[docs/REPRODUCE.md](docs/REPRODUCE.md)**.

## What's in the repo

| Path | What's there |
|---|---|
| `pipeline/` | Feature, training, validation and blending code |
| `results/` | Kaggle score records and a summary for each round |
| `docs/` | Experiment log, reading list and retraining guide |
| `docs/r16/` to `docs/r20_cat/` | December rules, written before each round was scored, with results appended |
| `verify.py`, `tests/` | Checks for the claims and records |
| `tools/make_chart.py` | Draws all three charts from the saved records |
| `assets/sub-tenth-explainer.mp4` | The 79-second explainer: data, mistake, fixes, model, limits |
| `assets/sub-tenth.mp4`, `docs/SHARE_COPY.md` | The 25-second video and draft share text |
| `docs/DELIVERY.md` | Completed deliverables, verification results and the reproduction boundary |

Kaggle's data, trained models and forecast files aren't included.

## Credits and reading
**[docs/REFERENCES.md](docs/REFERENCES.md)** lists each source and how I used it. Special thanks to:
- **Gert Jacobusse**, for the 2015 winning solution and write-up. Its ideas inspired several of the features here.
- **Guo and Berkhahn**, for [Entity Embeddings of Categorical Variables](https://arxiv.org/abs/1604.06737).
- **[qclijun](https://github.com/qclijun/rossmann-kaggle-udacity)**, for describing the network approach. I didn't use that
  project's code or predictions.
- **Rossmann and Kaggle** for the competition, and **fast.ai** for sharing the public state and weather files.
- I built this with help from AI coding assistants, **Claude Code and OpenAI Codex**. They wrote much of the code and ran many of
  the experiments.

This is an independent project. It isn't affiliated with or endorsed by Rossmann or Kaggle.
