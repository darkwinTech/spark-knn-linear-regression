# Distributed KNN and Linear Regression in PySpark

Two machine learning models trained across Spark partitions: an exact K-nearest-neighbours classifier written from scratch, and a single global linear regression fitted with Spark MLlib.

Built by Aleen Alqarni for ICS 474: Big Data Analytics, King Fahd University of Petroleum and Minerals. The full write-up is in [docs/report.pdf](docs/report.pdf).

| | Part A: KNN | Part B: Linear regression |
| --- | --- | --- |
| Task | Identify 7 dry bean varieties from 16 shape measurements | Predict bike rentals per hour from time and weather |
| Data | [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset), 13,543 beans after cleaning | [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), 17,379 hours |
| Test set | 2,710 beans (stratified 20%) | 3,475 hours (the last 20% in time) |
| Result | **91.8% accuracy, 0.932 macro F1** | **R² 0.621, RMSE 135.7** (baseline RMSE 232.6) |
| Code | [`partA_knn.py`](partA_knn.py) | [`partB_lr.py`](partB_lr.py) |

## Part A: distributed KNN

Spark MLlib has no KNN classifier, so the search is written as a map and reduce over the training partitions:

```mermaid
flowchart LR
    Q["Test beans<br/>(broadcast)"] --> P0 & P1 & P2 & P3
    P0["Partition 0<br/>local top 15"] --> R
    P1["Partition 1<br/>local top 15"] --> R
    P2["Partition 2<br/>local top 15"] --> R
    P3["Partition 3<br/>local top 15"] --> R
    R["reduceByKey<br/>global top 15"] --> V["Majority vote<br/>among the nearest k"]
```

Any bean in the global top 15 must also be in the top 15 of its own partition, so the result is exact and does not depend on the number of partitions. Only about 0.55% of the 29.4 million computed distances are passed to the merge step.

**Choosing k.** Seven values were compared on a validation split taken from the training data. k = 5 had the best macro F1. The scaler is fitted on training rows only, and the test set is used once at the end.

<p align="center">
  <img src="results/partA/k_selection.png" alt="Validation accuracy and macro F1 for k from 1 to 15, both highest at k = 5" width="560">
</p>

**Test results.** BOMBAY, the smallest class, is classified perfectly. The main weakness is SIRA and DERMASON, which are mistaken for each other 108 times out of 223 errors.

<p align="center">
  <img src="results/partA/confusion_matrix.png" alt="Confusion matrix for the seven bean varieties on the test set" width="560">
</p>

| Class | Precision | Recall | F1 | Test beans |
| --- | ---: | ---: | ---: | ---: |
| BARBUNYA | 0.939 | 0.921 | 0.930 | 265 |
| BOMBAY | 1.000 | 1.000 | 1.000 | 105 |
| CALI | 0.941 | 0.936 | 0.939 | 326 |
| DERMASON | 0.897 | 0.917 | 0.907 | 709 |
| HOROZ | 0.961 | 0.938 | 0.950 | 372 |
| SEKER | 0.948 | 0.943 | 0.946 | 406 |
| SIRA | 0.853 | 0.856 | 0.854 | 527 |

The Spark UI shows the search running as four tasks, one per training partition, launched at the same time:

![Spark UI details of the KNN map stage with four parallel tasks](docs/images/spark-ui-knn-tasks.png)

## Part B: distributed linear regression

The training hours are split into four partitions by time. Each partition computes partial sums over its own rows, and Spark combines them into one model with 43 coefficients. `casual` and `registered` are dropped because they add up to the target.

| Test metric | Model | Always predicting the mean |
| --- | ---: | ---: |
| MAE | 100.4 | 175.0 |
| RMSE | 135.7 | 232.6 |
| R² | 0.621 | -0.113 |

<p align="center">
  <img src="results/partB/actual_vs_predicted.png" alt="Predicted against actual rentals per hour on the test set" width="480">
</p>

**Where it fails.** The model has one set of hour coefficients for all days. It finds the commuting peaks on working days, although too low, and wrongly predicts the same peaks on weekends and holidays. The MAE there is 121.2, against 90.4 on working days.

![Average actual and predicted rentals by hour, for working days and for weekends and holidays](results/partB/hourly_profile.png)

**Why not average four local models?** A one-feature example (`cnt` against `temp`) compares the two approaches. Adding up the partition sums gives exactly the line MLlib finds. Averaging the four local lines gives a different line with a higher training error (MSE 22,835 against 22,696).

<p align="center">
  <img src="results/partB/single_feature_lines.png" alt="Four local regression lines, their average, and the global line" width="600">
</p>

## Run it

You need Java 17 and Python 3. The results here come from Spark 4.0.1 in local mode with four threads, on an Ubuntu virtual machine.

```bash
pip install -r requirements.txt
```

Download the two datasets as described in [data/README.md](data/README.md), then run from the repo folder:

```bash
spark-submit partA_knn.py data/Dry_Bean_Dataset.csv 2>/dev/null | tee results/partA_output.txt
```

```bash
spark-submit partB_lr.py data/hour.csv 2>/dev/null | tee results/partB_output.txt
```

Both scripts accept `--partitions N` (default 4, minimum 3) and `--hold`, which keeps the Spark UI open at http://localhost:4040. The splits are deterministic, so the metrics should not change between runs. Timings will.

## Files

| Path | Content |
| --- | --- |
| `partA_knn.py`, `partB_lr.py` | The two experiments |
| [`results/partA/`](results/partA), [`results/partB/`](results/partB) | Figures, metrics, predictions and partition statistics |
| [`results/partA_output.txt`](results/partA_output.txt), [`results/partB_output.txt`](results/partB_output.txt) | Full console logs |
| [`docs/report.pdf`](docs/report.pdf) | Report with the method, analysis and Spark UI evidence |

## Limitations

- Everything ran on one machine in local mode. A real cluster would add network cost.
- Exact KNN compares every test bean with every training bean, so it gets expensive on much larger data.
- The regression can predict negative rentals (10 of 3,475 test hours). Interactions such as hour × working day, or modelling the logarithm of the count, are the natural next steps.
