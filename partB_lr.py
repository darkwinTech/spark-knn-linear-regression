import argparse
import csv
import os
import sys
import time

import numpy as np

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ----------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------
TEST_FRACTION = 0.20                      # last 20% of the hours (chronological split)
TARGET = "cnt"
LEAKAGE_COLS = ["casual", "registered"]   # casual + registered = cnt
CATEGORICAL = ["hr", "mnth", "weathersit"]   # one-hot encoded; the smallest level is the
                                              # reference (hour 0, January, clear weather)
NUMERIC = ["yr", "holiday", "workingday", "temp", "hum", "windspeed"]
SINGLE_FEATURE = "temp"                   # for the y = m x + c example

SEASON_NAME = {1: "winter", 2: "spring", 3: "summer", 4: "fall"}
WEATHER_NAME = {1: "1 clear", 2: "2 mist/cloudy", 3: "3 light rain/snow", 4: "4 heavy rain/snow"}

OUT_DIR = os.path.join("results", "partB")


def log(msg=""):
    print(msg, flush=True)


def to_uri(path):
    """Read local paths from the local disk, not from the default HDFS."""
    if "://" in path:
        return path
    return "file://" + os.path.abspath(path)


def metrics(df, label="cnt", pred="prediction"):
    """MAE, MSE, RMSE, R2 computed with Spark (distributed aggregation)."""
    ev = RegressionEvaluator(labelCol=label, predictionCol=pred)
    return {m: ev.setMetricName(m).evaluate(df) for m in ("mae", "mse", "rmse", "r2")}


def partition_sums(pid, rows):
    """Runs on a worker: sufficient statistics of its partition for y = m x + c."""
    n = sx = sy = sxx = sxy = 0.0
    for x, y in rows:
        n += 1
        sx += x
        sy += y
        sxx += x * x
        sxy += x * y
    yield (pid, n, sx, sy, sxx, sxy)


def line_from_sums(n, sx, sy, sxx, sxy):
    m = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    c = (sy - m * sx) / n
    return m, c


def save_actual_vs_pred(rows, path, r2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = np.array([r[0] for r in rows])
    p = np.array([r[1] for r in rows])
    hi = max(y.max(), p.max()) * 1.05
    lo = min(0, p.min()) * 1.05
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y, p, s=6, alpha=0.35, color="#2b6cb0", edgecolors="none")
    ax.plot([lo, hi], [lo, hi], color="#c0392b", linewidth=1.5, label="perfect prediction (y = x)")
    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual rentals per hour (cnt)")
    ax.set_ylabel("Predicted rentals per hour")
    ax.set_title(f"Global linear regression - test set (R² = {r2:.3f})")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_hourly_profile(rows, path):
    """rows: (workingday, hr, mean_actual, mean_pred)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, wd, title in ((axes[0], 1, "Working days"), (axes[1], 0, "Weekends and holidays")):
        sub = sorted([r for r in rows if r[0] == wd], key=lambda r: r[1])
        hrs = [r[1] for r in sub]
        ax.plot(hrs, [r[2] for r in sub], marker="o", markersize=3, label="actual (mean)")
        ax.plot(hrs, [r[3] for r in sub], marker="s", markersize=3, label="predicted (mean)")
        ax.set_title(title)
        ax.set_xlabel("Hour of day")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Rentals per hour (test set)")
    axes[0].legend()
    fig.suptitle("Average actual vs predicted rentals by hour")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_single_feature(sample, local_lines, global_line, avg_line, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.array([r[0] for r in sample])
    y = np.array([r[1] for r in sample])
    xs = np.linspace(0, 1, 50)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(x, y, s=4, alpha=0.15, color="grey", edgecolors="none", label="training hours (sample)")
    for i, (m, c) in enumerate(local_lines):
        ax.plot(xs, m * xs + c, linewidth=1, linestyle="--", label=f"partition {i} local line")
    ax.plot(xs, avg_line[0] * xs + avg_line[1], color="black", linewidth=2, linestyle=":",
            label=f"average of local lines: ŷ = {avg_line[0]:.1f}x + {avg_line[1]:.1f}")
    ax.plot(xs, global_line[0] * xs + global_line[1], color="#c0392b", linewidth=2.5,
            label=f"global line: ŷ = {global_line[0]:.1f}x + {global_line[1]:.1f}")
    ax.set_xlabel("temp (normalised temperature)")
    ax.set_ylabel("cnt (rentals per hour)")
    ax.set_title("Single-feature example: global line vs local lines")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=os.path.join("data", "hour.csv"))
    ap.add_argument("--partitions", type=int, default=4)
    ap.add_argument("--hold", action="store_true")
    args = ap.parse_args()
    if args.partitions < 3:
        sys.exit("Use at least 3 partitions (assignment requirement).")
    os.makedirs(OUT_DIR, exist_ok=True)
    P = args.partitions

    spark = (SparkSession.builder
             .appName("ICS474-PartB-DistributedLinearRegression")
             .master(os.environ.get("SPARK_MASTER", f"local[{P}]"))
             .config("spark.sql.shuffle.partitions", str(P))
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    sc = spark.sparkContext
    sc.setLogLevel("ERROR")
    t_start = time.time()

    log("=" * 78)
    log("PART B - DISTRIBUTED LINEAR REGRESSION (Bike Sharing, hourly)")
    log("=" * 78)
    log(f"Spark version     : {spark.version}")
    log(f"Master            : {sc.master}   (default parallelism = {sc.defaultParallelism})")
    log(f"Data              : {to_uri(args.data)}")

    # ---------------- 1. Load and clean -----------------------------------------
    raw = spark.read.csv(to_uri(args.data), header=True, inferSchema=True)
    raw = raw.toDF(*[c.replace("\ufeff", "").strip() for c in raw.columns])
    n_raw = raw.count()

    log("\n--- 1. Data cleaning ------------------------------------------------------")
    log(f"Rows read                     : {n_raw}")
    log(f"Columns                       : {', '.join(raw.columns)}")
    nulls = raw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in raw.columns]).first()
    log(f"Missing values (all columns)  : {sum(nulls)}")
    n_dup = n_raw - raw.dropDuplicates(["dteday", "hr"]).count()
    log(f"Duplicate (date, hour) rows   : {n_dup}")
    n_leak = raw.filter(F.col("casual") + F.col("registered") != F.col(TARGET)).count()
    log(f"Rows where casual + registered != cnt : {n_leak}  -> casual and registered are "
        f"removed (target leakage)")
    corr_ta = raw.stat.corr("temp", "atemp")
    log(f"Correlation temp vs atemp     : {corr_ta:.3f}  -> atemp removed (near-duplicate of temp)")

    df = (raw.dropna().dropDuplicates(["dteday", "hr"])
             .drop(*LEAKAGE_COLS).drop("atemp")
             .withColumn(TARGET, F.col(TARGET).cast("double")))
    n_clean = df.count()
    log(f"Rows after cleaning           : {n_clean}")

    desc = df.select(F.min(TARGET), F.max(TARGET), F.mean(TARGET), F.stddev(TARGET),
                     F.expr(f"percentile_approx({TARGET}, 0.5)")).first()
    log(f"Target cnt                    : min {desc[0]:.0f}, max {desc[1]:.0f}, "
        f"mean {desc[2]:.1f}, std {desc[3]:.1f}, median {desc[4]:.0f}")

    # ---------------- 2. Chronological split -------------------------------------
    cutoff = df.approxQuantile("instant", [1 - TEST_FRACTION], 0.0)[0]
    train = df.filter(F.col("instant") <= cutoff)
    test = df.filter(F.col("instant") > cutoff)
    # each worker holds a contiguous block of time (realistic for data arriving over time)
    train = train.repartitionByRange(P, "instant").cache()
    test = test.repartition(P).cache()
    n_tr, n_te = train.count(), test.count()
    tr_span = train.agg(F.min("dteday"), F.max("dteday")).first()
    te_span = test.agg(F.min("dteday"), F.max("dteday")).first()

    log("\n--- 2. Train/test split (chronological, last 20% of hours = test) -----------")
    log(f"Training set : {n_tr} hours   {tr_span[0]} to {tr_span[1]}")
    log(f"Test set     : {n_te} hours   {te_span[0]} to {te_span[1]}")
    log(f"Mean cnt     : train {train.agg(F.mean(TARGET)).first()[0]:.1f}, "
        f"test {test.agg(F.mean(TARGET)).first()[0]:.1f}")

    # ---------------- 3. Feature transformation ----------------------------------
    log("\n--- 3. Feature transformation (fitted on training data only) ----------------")
    # one-hot (dummy) encoding: the levels are learned from the TRAINING data only; the
    # smallest level of each variable is the reference and gets no column, so the model has
    # no redundant columns. A level that never appears in training would be encoded as the
    # reference (all zeros).
    levels = {c: sorted(r[0] for r in train.select(c).distinct().collect()) for c in CATEGORICAL}
    dummy_cols = []
    for c in CATEGORICAL:
        for v in levels[c][1:]:
            dummy_cols.append((f"{c}={v}", (F.col(c) == v).cast("double")))

    def encode(d):
        return d.select("*", *[expr.alias(name) for name, expr in dummy_cols])

    feat_names = NUMERIC + [name for name, _ in dummy_cols]
    asm = VectorAssembler(inputCols=feat_names, outputCol="features")
    keep = ["instant", "features", TARGET, "hr", "workingday", "weathersit", "season", SINGLE_FEATURE]
    train_f = asm.transform(encode(train)).select(*keep).cache()
    test_f = asm.transform(encode(test)).select(*keep).cache()
    n_feat = len(feat_names)
    log(f"Numeric features (as is)  : {', '.join(NUMERIC)}")
    for c in CATEGORICAL:
        log(f"One-hot {c:<10}        : {len(levels[c]) - 1} columns, reference level {c}={levels[c][0]}")
    log(f"Length of feature vector  : {n_feat}")

    # ---------------- 4. Distributed training -------------------------------------
    log("\n--- 4. Distributed training of ONE global model (Spark MLlib) --------------")
    sc.setJobDescription("Train global LinearRegression (normal equation)")
    t0 = time.time()
    lr = LinearRegression(featuresCol="features", labelCol=TARGET, solver="normal", regParam=0.0)
    model = lr.fit(train_f)
    fit_sec = time.time() - t0
    log(f"Solver: normal equation   training time: {fit_sec:.1f} s")
    log(f"Intercept c = {model.intercept:.3f}")
    coef = model.coefficients.toArray()
    rows_coef = list(zip(feat_names, coef))
    write_csv(os.path.join(OUT_DIR, "coefficients.csv"), ["feature", "coefficient"],
              [("intercept", round(model.intercept, 4))] + [(n, round(v, 4)) for n, v in rows_coef])
    log("Coefficients of the numeric features:")
    for n, v in rows_coef[:len(NUMERIC)]:
        log(f"  {n:<12} {v:10.3f}")
    hr_coef = [(n, v) for n, v in rows_coef if n.startswith("hr=")]
    log("Hour-of-day coefficients (relative to hour 0, midnight):")
    log("  " + ", ".join(f"{n.split('=')[1]}h:{v:.0f}" for n, v in hr_coef))
    mn_coef = [(n, v) for n, v in rows_coef if n.startswith("mnth=")]
    log("Month coefficients (relative to January):")
    log("  " + ", ".join(f"{n.split('=')[1]}:{v:.0f}" for n, v in mn_coef))
    ws_coef = [(n, v) for n, v in rows_coef if n.startswith("weathersit=")]
    log("Weather coefficients (relative to 1 = clear):")
    log("  " + ", ".join(f"{n.split('=')[1]}:{v:.1f}" for n, v in ws_coef))
    log("All coefficients saved to results/partB/coefficients.csv")

    # same objective with an iterative distributed optimiser -> same global model
    sc.setJobDescription("Train global LinearRegression (L-BFGS, iterative)")
    t0 = time.time()
    model2 = LinearRegression(featuresCol="features", labelCol=TARGET, solver="l-bfgs",
                              regParam=0.0, maxIter=200).fit(train_f)
    lbfgs_sec = time.time() - t0
    pred_diff = (model.transform(test_f).select(F.col("prediction").alias("p1"), "instant")
                 .join(model2.transform(test_f).select(F.col("prediction").alias("p2"), "instant"),
                       "instant")
                 .agg(F.max(F.abs(F.col("p1") - F.col("p2")))).first()[0])
    log(f"Check with L-BFGS solver ({model2.summary.totalIterations} iterations, {lbfgs_sec:.1f} s): "
        f"largest difference in test predictions = {pred_diff:.4f} rentals")

    # ---------------- 5. Single-feature example: y = m x + c ----------------------
    log("\n--- 5. Single-feature example: cnt = m * temp + c --------------------------")
    sc.setJobDescription("Single-feature example: partition sums for y = m x + c")
    xy = train.select(SINGLE_FEATURE, TARGET).rdd.map(lambda r: (float(r[0]), float(r[1])))
    sums = xy.mapPartitionsWithIndex(partition_sums).collect()
    log(f"  {'partition':>9} {'n':>6} {'Σx':>10} {'Σy':>12} {'Σx²':>10} {'Σxy':>12}   local line")
    local_lines, part_rows = [], []
    for pid, n, sx, sy, sxx, sxy in sums:
        m_l, c_l = line_from_sums(n, sx, sy, sxx, sxy)
        local_lines.append((m_l, c_l))
        part_rows.append((pid, int(n), round(sx, 3), round(sy, 1), round(sxx, 3), round(sxy, 3),
                          round(m_l, 3), round(c_l, 3)))
        log(f"  {pid:>9} {n:>6.0f} {sx:>10.2f} {sy:>12.0f} {sxx:>10.2f} {sxy:>12.1f}   "
            f"ŷ = {m_l:.1f}x + {c_l:.1f}")
    tot = [sum(s[i] for s in sums) for i in range(1, 6)]
    m_g, c_g = line_from_sums(*tot)
    log(f"  {'total':>9} {tot[0]:>6.0f} {tot[1]:>10.2f} {tot[2]:>12.0f} {tot[3]:>10.2f} {tot[4]:>12.1f}")
    log(f"Global line from the summed statistics : ŷ = {m_g:.3f}x + {c_g:.3f}")
    single = LinearRegression(featuresCol="x", labelCol=TARGET, solver="normal").fit(
        VectorAssembler(inputCols=[SINGLE_FEATURE], outputCol="x").transform(train))
    log(f"Spark MLlib on the same feature        : ŷ = {single.coefficients[0]:.3f}x + "
        f"{single.intercept:.3f}")
    m_a = float(np.mean([l[0] for l in local_lines]))
    c_a = float(np.mean([l[1] for l in local_lines]))
    xs = np.array(xy.collect())
    mse_g = float(np.mean((m_g * xs[:, 0] + c_g - xs[:, 1]) ** 2))
    mse_a = float(np.mean((m_a * xs[:, 0] + c_a - xs[:, 1]) ** 2))
    log(f"Average of the local lines             : ŷ = {m_a:.3f}x + {c_a:.3f}")
    log(f"Training MSE: global line {mse_g:,.0f}  vs  averaged local lines {mse_a:,.0f}")
    part_rows.append(("total", int(tot[0]), round(tot[1], 3), round(tot[2], 1), round(tot[3], 3),
                      round(tot[4], 3), round(m_g, 3), round(c_g, 3)))
    write_csv(os.path.join(OUT_DIR, "single_feature_partition_sums.csv"),
              ["partition", "n", "sum_x", "sum_y", "sum_x2", "sum_xy", "local_m", "local_c"], part_rows)
    rng = np.random.default_rng(0)
    sample = xs[rng.choice(len(xs), size=min(4000, len(xs)), replace=False)]
    save_single_feature(sample, local_lines, (m_g, c_g), (m_a, c_a),
                        os.path.join(OUT_DIR, "single_feature_lines.png"))

    # ---------------- 6. Evaluation ----------------------------------------------
    log("\n--- 6. Evaluation on the test set ------------------------------------------")
    sc.setJobDescription("Evaluate global model on test set")
    pred_te = model.transform(test_f).cache()
    pred_tr = model.transform(train_f)
    m_te = metrics(pred_te)
    m_tr = metrics(pred_tr)
    mean_tr = train.agg(F.mean(TARGET)).first()[0]
    base_te = metrics(test_f.withColumn("prediction", F.lit(mean_tr)))
    log(f"  {'metric':<6} {'model (test)':>14} {'model (train)':>14} {'mean baseline (test)':>21}")
    for k in ("mae", "mse", "rmse", "r2"):
        log(f"  {k.upper():<6} {m_te[k]:>14.3f} {m_tr[k]:>14.3f} {base_te[k]:>21.3f}")
    log(f"Mean baseline = always predict the training mean ({mean_tr:.1f} rentals per hour)")
    log(f"RMSE reduction vs baseline: {100 * (1 - m_te['rmse'] / base_te['rmse']):.1f}%   "
        f"MAE reduction: {100 * (1 - m_te['mae'] / base_te['mae']):.1f}%")
    n_neg = pred_te.filter(F.col("prediction") < 0).count()
    log(f"Negative predictions on the test set: {n_neg} of {n_te} hours")
    write_csv(os.path.join(OUT_DIR, "test_metrics.csv"),
              ["metric", "model_test", "model_train", "mean_baseline_test"],
              [(k.upper(), round(m_te[k], 4), round(m_tr[k], 4), round(base_te[k], 4))
               for k in ("mae", "mse", "rmse", "r2")])

    # ---------------- 7. Subgroup errors -------------------------------------------
    log("\n--- 7. Errors by subgroup (test set) --------------------------------------")
    err = pred_te.withColumn("err", F.col("prediction") - F.col(TARGET))
    sub_rows = []
    for col, names in (("workingday", {0: "weekend/holiday", 1: "working day"}),
                       ("weathersit", WEATHER_NAME), ("season", SEASON_NAME)):
        g = (err.groupBy(col)
                .agg(F.count("*").alias("n"), F.mean(TARGET).alias("mean_actual"),
                     F.mean("prediction").alias("mean_pred"), F.mean(F.abs("err")).alias("mae"),
                     F.sqrt(F.mean(F.col("err") ** 2)).alias("rmse"), F.mean("err").alias("bias"))
                .orderBy(col).collect())
        log(f"By {col}:")
        log(f"  {'group':<18} {'n':>6} {'mean actual':>12} {'mean pred':>10} {'MAE':>8} {'RMSE':>8} {'bias':>8}")
        for r in g:
            name = names.get(r[col], str(r[col]))
            log(f"  {name:<18} {r['n']:>6} {r['mean_actual']:>12.1f} {r['mean_pred']:>10.1f} "
                f"{r['mae']:>8.1f} {r['rmse']:>8.1f} {r['bias']:>8.1f}")
            sub_rows.append((col, name, r["n"], round(r["mean_actual"], 2), round(r["mean_pred"], 2),
                             round(r["mae"], 2), round(r["rmse"], 2), round(r["bias"], 2)))
    write_csv(os.path.join(OUT_DIR, "subgroup_errors.csv"),
              ["subgroup", "group", "n", "mean_actual", "mean_predicted", "mae", "rmse", "bias"], sub_rows)

    prof = (pred_te.groupBy("workingday", "hr")
            .agg(F.mean(TARGET).alias("a"), F.mean("prediction").alias("p")).collect())
    prof_rows = [(r["workingday"], r["hr"], r["a"], r["p"]) for r in prof]
    save_hourly_profile(prof_rows, os.path.join(OUT_DIR, "hourly_profile.png"))
    write_csv(os.path.join(OUT_DIR, "hourly_profile.csv"),
              ["workingday", "hr", "mean_actual", "mean_predicted"],
              [(a, b, round(c, 2), round(d, 2)) for a, b, c, d in sorted(prof_rows)])

    pts = pred_te.select(TARGET, "prediction").collect()
    save_actual_vs_pred(pts, os.path.join(OUT_DIR, "actual_vs_predicted.png"), m_te["r2"])
    write_csv(os.path.join(OUT_DIR, "test_predictions.csv"), ["instant", "actual", "predicted"],
              [(r["instant"], r[TARGET], round(r["prediction"], 2))
               for r in pred_te.select("instant", TARGET, "prediction").orderBy("instant").collect()])

    # ---------------- 8. Distributed execution evidence ---------------------------
    log("\n--- 8. Distributed execution evidence -------------------------------------")
    sizes = train.rdd.mapPartitionsWithIndex(
        lambda i, it: [(i, sum(1 for _ in it))]).collect()
    ranges = (train.withColumn("pid", F.spark_partition_id()).groupBy("pid")
              .agg(F.min("dteday").alias("first"), F.max("dteday").alias("last")).collect())
    rng_map = {r["pid"]: (r["first"], r["last"]) for r in ranges}
    log(f"Training partitions : {train.rdd.getNumPartitions()} (range-partitioned by time)")
    log(f"  {'partition':>9} {'rows':>6}   period")
    ev_rows = []
    for pid, n in sizes:
        a, b = rng_map.get(pid, ("-", "-"))
        log(f"  {pid:>9} {n:>6}   {a} to {b}")
        ev_rows.append((pid, n, a, b))
    write_csv(os.path.join(OUT_DIR, "partition_stats.csv"), ["partition", "rows", "first_day", "last_day"], ev_rows)
    log(f"Rows across partitions : {sum(s[1] for s in sizes)} (= training set size {n_tr})")
    log(f"Test partitions        : {test.rdd.getNumPartitions()}")
    log(f"Total run time         : {time.time() - t_start:.1f} s")
    log(f"\nOutputs saved in {OUT_DIR}/")

    if args.hold:
        log(f"\nSpark UI is live at {sc.uiWebUrl} (or http://localhost:4040).")
        try:
            input()
        except EOFError:
            pass
    spark.stop()


if __name__ == "__main__":
    main()
