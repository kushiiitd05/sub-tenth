# What I read and how I used it

## The competition
| Source | How I used it |
|---|---|
| [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales) (Kaggle, 2015) | The task, data, RMSPE metric and late-entry scores |
| [Winner's write-up](https://storage.googleapis.com/kaggle-forum-message-attachments/102102/3454/Rossmann_nr1_doc.pdf) (Gert Jacobusse) | Inspired the history averages, ridge trends, event counts and several of the final 19 features. It also says that weather helped but Google Trends didn't. The code here isn't his |
| [Winner's interview](https://medium.com/kaggle-blog/rossmann-store-sales-winners-interview-1st-place-gert-jacobusse-a14b271659b) (Kaggle blog) | Background on the winning approach |
| Forum threads on [store locations](https://www.kaggle.com/c/rossmann-store-sales/forums/t/17048/putting-stores-on-the-map) and [weather](https://www.kaggle.com/c/rossmann-store-sales/forums/t/17058/weather-at-berlin-us-airport) | Background on the location and weather data |

## Neural networks
| Source | How I used it |
|---|---|
| [Entity Embeddings of Categorical Variables](https://arxiv.org/abs/1604.06737) (Guo and Berkhahn, 2016), with its [code](https://github.com/entron/entity-embedding-rossmann/tree/kaggle) | The idea of learning an embedding for each store and calendar feature. I used none of its code |
| [rossmann-kaggle-udacity](https://github.com/qclijun/rossmann-kaggle-udacity) (qclijun) | Its description of residual blocks, store averages and absolute-error loss. I used none of its code or forecasts |
| [TabM](https://arxiv.org/abs/2410.24210), with its [official code](https://github.com/yandex-research/tabm) (Gorishniy et al., ICLR 2025) | Tested in round 14; it didn't pass |

## Trees and forecasting models
| Source | How I used it |
|---|---|
| [LightGBM](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree) (Ke et al., 2017) | 70% of the final model |
| [XGBoost](https://arxiv.org/abs/1603.02754) (Chen and Guestrin, 2016) | Tested in rounds 6 and 13, but not used in the final model |
| [TabPFN-TS](https://arxiv.org/abs/2501.02945) (Hoo et al., 2025), with its [code](https://github.com/PriorLabs/tabpfn-time-series) | Part of the first entry, but not the final model |

## Extra data
| Source | How I used it |
|---|---|
| [fast.ai's Rossmann files](http://files.fast.ai/part2/lesson14/rossmann.tgz) | State and actual weather in the final model. Google Trends was only tested |
| [German summer-holiday calendar, 2011-2017](https://www.kmk.org/fileadmin/Dateien/pdf/Ferienkalender/Sommerferienregelung_2011-2017.pdf) (KMK) | Used to check the holiday dates in `summer_holidays.csv`. Those features failed in rounds 3 and 4, so the final model doesn't use them |
