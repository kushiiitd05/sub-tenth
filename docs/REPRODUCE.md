# Retrain the models

**This isn't a one-command rebuild.** The original runs used many CPU cores, and NVIDIA GPUs for the networks. Retrained results may differ slightly. Some scripts check hashes and saved results from the original run, so they need
changes before you can use them elsewhere. I haven't tested a full rebuild from this repo.

## 1. Get the data
1. Accept the rules and download the data from [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales/data). This
   repo doesn't include it.
2. Download the public state and weather files from [fast.ai](http://files.fast.ai/part2/lesson14/rossmann.tgz). Unpack them in
   their own empty folder. You need `store_states.csv`, `state_names.csv` and `weather.csv`. For the rejected Trends test, you
   also need `googletrend.csv`.
3. Put `train.csv` and `store.csv` in `pipeline/data/`. Put those state and weather files in `pipeline/external/`, along with a
   copy of `pipeline/summer_holidays.csv`.
4. **For validation, keep only sales, weather and Trends rows up to 13 Jun 2015.** The code stops if it finds later sales. Final
   training uses a separate folder with the full data, so keep the two apart.

## 2. Install the packages
Use Python 3.12 and run `pip install -r requirements.txt`. For the networks, install PyTorch with CUDA. XGBoost is used in
rounds 6 and 13. TabM needs `tabm` 0.0.3 and `rtdl_num_embeddings` 0.0.12.

## 3. Run the validation rounds
Run these from `pipeline/`. Each script explains its rules at the top, and `--help` lists its options.

| Script | What it does |
|---|---|
| `round3.py` | Builds features at each origin and tests more training origins |
| `round6.py` | Trains the six baseline tree models |
| `round7_nn.py` | Trains the embedding networks |
| `round9.py`, `round9_features.py` | Adds the growth and event features |
| `round12.py`, `round12_features.py` | Adds the final features and chooses the final trees |
| `round13.py` to `round15.py` | Runs the later tests that failed, plus the no-weather check |

`python round12.py self-test` checks the rules, then changes future sales, customers and opening days to make sure none of the
new features change.

## 4. Train the final model
`final_blend.py nn` trains the final networks. `final_round12.py` has three steps: `prepare`, `fit` and `blend`. They expect the
saved files and audit certificate from the original run. `make_bundle.py` and `prepare_final_inputs.py` show how its inputs were
prepared, and they also need changes for your setup. **None of these scripts submits to Kaggle.**
