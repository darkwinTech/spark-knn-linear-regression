import argparse
import csv
import heapq
import os
import sys
import time

import numpy as np

from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

# Settings

SEED = 42
TEST_FRACTION = 0.20          # final test set (20%)
VAL_FRACTION = 0.20           # validation set taken from the training part, for choosing k
K_VALUES = [1, 3, 5, 7, 9, 11, 15]
K_MAX = max(K_VALUES)

FEATURES = ["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRatio",
            "Eccentricity", "ConvexArea", "EquivDiameter", "Extent", "Solidity",
            "Roundness", "Compactness", "ShapeFactor1", "ShapeFactor2",
            "ShapeFactor3", "ShapeFactor4"]
TARGET = "Class"

OUT_DIR = os.path.join("results", "partA")


def log(msg=""):
    print(msg, flush=True)


# Helper functions

def to_uri(path):
    if "://" in path:
        return path
    return "file://" + os.path.abspath(path)


def stratified_split(df, fraction, seed, label_col="label"):
    """Exact stratified split: within every class, a seeded random `fraction` of rows
    goes to the second set. Returns (first, second)."""
    w = Window.partitionBy(label_col).orderBy("_r")
    ranked = (df.withColumn("_r", F.rand(seed))
                .withColumn("_pr", F.percent_rank().over(w)))
    second = ranked.filter(F.col("_pr") < fraction).drop("_r", "_pr")
    first = ranked.filter(F.col("_pr") >= fraction).drop("_r", "_pr")
    return first, second


def fit_scale(train_df, other_df):
    """Fit StandardScaler on train_df ONLY, then transform both sets."""
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw")
    scaler = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True)
    train_raw = assembler.transform(train_df)
    model = scaler.fit(train_raw)                       # statistics from training rows only
    train_s = model.transform(train_raw).select("id", "features", "label")
    other_s = model.transform(assembler.transform(other_df)).select("id", "features", "label")
    return train_s, other_s, model


def partition_topk(pid, rows, bc_q):
    t0 = time.time()
    rows = sorted(rows)                      # sort by train_id -> stable tie-breaking
    q_ids, Q = bc_q.value
    if not rows:
        yield (-1 - pid, ("stats", pid, 0, 0.0))
        return
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    X = np.array([r[1] for r in rows], dtype=np.float64)    # n_p x d
    y = np.array([r[2] for r in rows], dtype=np.int64)
    k = min(K_MAX, len(rows))

    out = []
    for start in range(0, Q.shape[0], 512):                 # queries in chunks
        q = Q[start:start + 512]
        # squared Euclidean distance  ||q||^2 + ||x||^2 - 2 q.x
        d2 = (np.sum(q * q, axis=1)[:, None] + np.sum(X * X, axis=1)[None, :]
              - 2.0 * q @ X.T)
        np.maximum(d2, 0.0, out=d2)
        idx = np.argsort(d2, axis=1, kind="stable")[:, :k]  # local top-k, ties by train_id
        dk = np.sqrt(np.take_along_axis(d2, idx, axis=1))
        for j in range(q.shape[0]):
            out.append((int(q_ids[start + j]),
                        [(float(dk[j, t]), int(ids[idx[j, t]]), int(y[idx[j, t]]))
                         for t in range(k)]))

    elapsed = time.time() - t0
    for rec in out:
        yield rec
    yield (-1 - pid, ("stats", pid, len(rows), elapsed))


def merge_topk(a, b):
    """REDUCE step: merge two candidate lists and keep the global K_MAX nearest,
    ordered by (distance, train_id)."""
    return heapq.nsmallest(K_MAX, a + b)


def vote(neigh, k):
    """Majority vote among the k nearest; ties broken by smallest total distance."""
    votes = {}
    for d, _, lab in neigh[:k]:
        cnt, tot = votes.get(lab, (0, 0.0))
        votes[lab] = (cnt + 1, tot + d)
    return min(votes.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[0]


def distributed_knn(spark, train_s, query_s, n_parts, title):
    """Exact distributed KNN. Returns (neighbours dict, partition stats, seconds)."""
    sc = spark.sparkContext
    q_rows = query_s.select("id", "features").collect()
    q_ids = np.array([r["id"] for r in q_rows], dtype=np.int64)
    Q = np.array([r["features"].toArray() for r in q_rows], dtype=np.float64)
    bc_q = sc.broadcast((q_ids, Q))

    train_rdd = (train_s.rdd
                 .map(lambda r: (int(r["id"]), r["features"].toArray().tolist(), int(r["label"])))
                 .repartition(n_parts)
                 .cache())

    # -> merge global top-k (reduceByKey) -> vote
    t0 = time.time()
    sc.setJobDescription(f"KNN local top-k + global merge ({title})")
    merged = (train_rdd
              .mapPartitionsWithIndex(lambda pid, it: partition_topk(pid, it, bc_q))
              .reduceByKey(merge_topk,
                           numPartitions=n_parts)
              .collect())
    seconds = time.time() - t0

    neighbours, stats = {}, []
    for key, val in merged:
        if key < 0:
            stats.append(val[1:])               # (pid, n_rows, seconds)
        else:
            neighbours[key] = val
    stats.sort()
    train_rdd.unpersist()
    bc_q.unpersist()
    return neighbours, stats, seconds


def evaluate(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(n_classes), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(n_classes), where=cm.sum(axis=1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n_classes), where=(precision + recall) > 0)
    support = cm.sum(axis=1)
    return {
        "cm": cm, "precision": precision, "recall": recall, "f1": f1, "support": support,
        "accuracy": tp.sum() / cm.sum(),
        "macro_p": precision.mean(), "macro_r": recall.mean(), "macro_f1": f1.mean(),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
    }


def predict_all(neighbours, ids, k):
    return [vote(neighbours[i], k) for i in ids]


def save_confusion_png(cm, names, path, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), labels=names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), labels=names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"Distributed KNN (k={k}) - confusion matrix on test set")
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_k_plot(rows, path, best_k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, [r[1] for r in rows], marker="o", label="Accuracy")
    ax.plot(ks, [r[2] for r in rows], marker="s", label="Macro F1")
    ax.axvline(best_k, color="grey", linestyle="--", linewidth=1)
    ax.set_xticks(ks)
    ax.set_xlabel("k (number of neighbours)")
    ax.set_ylabel("Score on validation set")
    ax.set_title("Choosing k (validation split of training data)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=os.path.join("data", "Dry_Bean_Dataset.csv"))
    ap.add_argument("--partitions", type=int, default=4)
    ap.add_argument("--hold", action="store_true")
    args = ap.parse_args()
    if args.partitions < 3:
        sys.exit("Use at least 3 partitions (assignment requirement).")
    os.makedirs(OUT_DIR, exist_ok=True)

    spark = (SparkSession.builder
             .appName("ICS474-PartA-DistributedKNN")
             .master(os.environ.get("SPARK_MASTER", f"local[{args.partitions}]"))
             .config("spark.sql.shuffle.partitions", str(args.partitions))
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    sc = spark.sparkContext
    sc.setLogLevel("ERROR")
    t_start = time.time()

    log("=" * 78)
    log("PART A - DISTRIBUTED KNN CLASSIFICATION (Dry Bean Dataset)")
    log("=" * 78)
    log(f"Spark version     : {spark.version}")
    log(f"Master            : {sc.master}   (default parallelism = {sc.defaultParallelism})")
    log(f"Spark UI          : {sc.uiWebUrl}")
    log(f"Data              : {to_uri(args.data)}")

    #  1. Load and clean 
    raw = spark.read.csv(to_uri(args.data), header=True, inferSchema=True)
    raw = raw.toDF(*[c.replace("﻿", "").strip() for c in raw.columns])
    raw = (raw.withColumnRenamed("AspectRation", "AspectRatio")
              .withColumnRenamed("roundness", "Roundness"))
    n_raw = raw.count()
    df = raw.select(FEATURES + [TARGET]).dropna().dropDuplicates()
    n_clean = df.count()

    class_names = sorted(r[0] for r in df.select(TARGET).distinct().collect())
    label_of = {c: i for i, c in enumerate(class_names)}
    mapping = F.create_map(*[x for c in class_names for x in (F.lit(c), F.lit(label_of[c]))])
    df = df.withColumn("label", mapping[F.col(TARGET)].cast("int"))
    # deterministic id (rows sorted by all columns, so the id does not depend on file order)
    df = df.withColumn("id", F.row_number().over(Window.orderBy(*FEATURES)) - 1).cache()

    log("\n--- 1. Data ---------------------------------------------------------------")
    log(f"Rows read                  : {n_raw}")
    log(f"Rows after removing NA/duplicates: {n_clean}  (removed {n_raw - n_clean})")
    log(f"Features (X)               : {len(FEATURES)} numeric -> {', '.join(FEATURES)}")
    log(f"Target (y)                 : {TARGET}, {len(class_names)} classes")
    log(f"Label mapping              : {label_of}")
    dist = {r[TARGET]: r["count"] for r in df.groupBy(TARGET).count().collect()}
    log("\nClass distribution:")
    with open(os.path.join(OUT_DIR, "class_distribution.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "count", "percent"])
        for c in sorted(dist, key=dist.get, reverse=True):
            pct = 100 * dist[c] / n_clean
            log(f"  {c:<10} {dist[c]:>5}  ({pct:5.1f}%)")
            w.writerow([c, dist[c], round(pct, 2)])
    log(f"Imbalance ratio (largest / smallest class): {max(dist.values()) / min(dist.values()):.2f}")

    #  2. Leakage-free split 
    train_full, test = stratified_split(df, TEST_FRACTION, SEED)
    train_sub, val = stratified_split(train_full, VAL_FRACTION, SEED + 1)
    train_full, test, train_sub, val = [d.cache() for d in (train_full, test, train_sub, val)]
    n_tr, n_te, n_ts, n_va = (d.count() for d in (train_full, test, train_sub, val))

    log("\n--- 2. Stratified split (seed = %d) -------------------------------------" % SEED)
    log(f"Training set : {n_tr}   (of which {n_ts} sub-train + {n_va} validation, used only to choose k)")
    log(f"Test set     : {n_te}   (used once, for the final evaluation)")
    per_class = (train_full.groupBy(TARGET).count().withColumnRenamed("count", "train")
                 .join(test.groupBy(TARGET).count().withColumnRenamed("count", "test"), TARGET)
                 .orderBy(F.desc("train")).collect())
    log(f"  {'class':<10} {'train':>6} {'test':>6}  test share")
    for r in per_class:
        log(f"  {r[TARGET]:<10} {r['train']:>6} {r['test']:>6}  {r['test'] / (r['train'] + r['test']):.3f}")

    #  3. Choose k on validation data 
    log("\n--- 3. Selecting k on the validation split --------------------------------")
    log("Scaler fitted on the sub-training rows only.")
    ts_s, va_s, _ = fit_scale(train_sub, val)
    nb_val, stats_val, sec_val = distributed_knn(spark, ts_s, va_s, args.partitions, "validation")
    val_ids = [r["id"] for r in va_s.select("id").collect()]
    val_true = [r["label"] for r in va_s.select("label").collect()]
    log(f"Distance computations: {n_va} x {n_ts} = {n_va * n_ts:,}  in {sec_val:.1f} s")

    k_rows = []
    log(f"  {'k':>3}  {'accuracy':>8}  {'macro F1':>8}")
    for k in K_VALUES:
        m = evaluate(val_true, predict_all(nb_val, val_ids, k), len(class_names))
        k_rows.append((k, m["accuracy"], m["macro_f1"]))
        log(f"  {k:>3}  {m['accuracy']:8.4f}  {m['macro_f1']:8.4f}")
    # best macro F1; if tied, the smaller k
    best_k = max(k_rows, key=lambda r: (round(r[2], 4), -r[0]))[0]
    log(f"Chosen k = {best_k}  (highest validation macro F1)")
    with open(os.path.join(OUT_DIR, "k_selection.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "val_accuracy", "val_macro_f1"])
        for r in k_rows:
            w.writerow([r[0], round(r[1], 4), round(r[2], 4)])
    save_k_plot(k_rows, os.path.join(OUT_DIR, "k_selection.png"), best_k)

    #  4. Final model: full training set -> test set 
    log("\n--- 4. Final evaluation on the test set -----------------------------------")
    log("Scaler re-fitted on the full training set only; test set transformed with it.")
    tr_s, te_s, scaler_model = fit_scale(train_full, test)
    log("Training means (first 4 features): "
        + ", ".join(f"{FEATURES[i]}={scaler_model.mean[i]:.3f}" for i in range(4)))
    nb_test, stats_test, sec_test = distributed_knn(spark, tr_s, te_s, args.partitions, "test")
    te_rows = te_s.select("id", "label").collect()
    te_ids = [r["id"] for r in te_rows]
    y_true = [r["label"] for r in te_rows]
    y_pred = predict_all(nb_test, te_ids, best_k)
    m = evaluate(y_true, y_pred, len(class_names))
    log(f"Distance computations: {n_te} x {n_tr} = {n_te * n_tr:,}  in {sec_test:.1f} s")

    log(f"\nAccuracy           : {m['accuracy']:.4f}")
    log(f"Macro precision    : {m['macro_p']:.4f}")
    log(f"Macro recall       : {m['macro_r']:.4f}")
    log(f"Macro F1           : {m['macro_f1']:.4f}")
    log(f"Weighted F1        : {m['weighted_f1']:.4f}")
    log(f"\n  {'class':<10} {'precision':>9} {'recall':>7} {'F1':>7} {'support':>8}")
    with open(os.path.join(OUT_DIR, "test_metrics_per_class.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for i, c in enumerate(class_names):
            log(f"  {c:<10} {m['precision'][i]:9.4f} {m['recall'][i]:7.4f} "
                f"{m['f1'][i]:7.4f} {m['support'][i]:8d}")
            w.writerow([c, round(m["precision"][i], 4), round(m["recall"][i], 4),
                        round(m["f1"][i], 4), int(m["support"][i])])
        w.writerow(["macro avg", round(m["macro_p"], 4), round(m["macro_r"], 4),
                    round(m["macro_f1"], 4), int(sum(m["support"]))])
        w.writerow(["accuracy", "", "", round(m["accuracy"], 4), int(sum(m["support"]))])

    log("\nConfusion matrix (rows = actual, columns = predicted):")
    short = [c[:8] for c in class_names]
    log("  " + " " * 10 + "".join(f"{s:>9}" for s in short))
    for i, c in enumerate(class_names):
        log(f"  {c:<10}" + "".join(f"{v:>9}" for v in m["cm"][i]))
    with open(os.path.join(OUT_DIR, "confusion_matrix.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["actual \\ predicted"] + class_names)
        for i, c in enumerate(class_names):
            w.writerow([c] + m["cm"][i].tolist())
    save_confusion_png(m["cm"], class_names, os.path.join(OUT_DIR, "confusion_matrix.png"), best_k)

    # most frequent mistakes
    errs = [(m["cm"][i, j], class_names[i], class_names[j])
            for i in range(len(class_names)) for j in range(len(class_names))
            if i != j and m["cm"][i, j] > 0]
    log("\nMost frequent confusions (actual -> predicted):")
    for cnt, a, p in sorted(errs, reverse=True)[:5]:
        log(f"  {a:<10} -> {p:<10} {cnt}")

    with open(os.path.join(OUT_DIR, "test_predictions.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "actual", "predicted", "nearest_distances", "nearest_labels"])
        for i, t, p in zip(te_ids, y_true, y_pred):
            nb = nb_test[i][:best_k]
            w.writerow([i, class_names[t], class_names[p],
                        " ".join(f"{d:.4f}" for d, _, _ in nb),
                        " ".join(class_names[lab] for _, _, lab in nb)])

    #  5. Distributed execution evidence 
    log("\n--- 5. Distributed execution evidence -------------------------------------")
    log(f"Training partitions : {args.partitions}")
    log(f"  {'partition':>9} {'train rows':>11} {'local top-k time (s)':>21}")
    with open(os.path.join(OUT_DIR, "partition_stats.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "partition", "train_rows", "seconds"])
        for run, st in (("validation", stats_val), ("test", stats_test)):
            for pid, n, s in st:
                w.writerow([run, pid, n, round(s, 3)])
        for pid, n, s in stats_test:
            log(f"  {pid:>9} {n:>11} {s:>21.3f}")
    log(f"Rows across partitions : {sum(s[1] for s in stats_test)} (= training set size {n_tr})")
    log(f"Query beans broadcast  : {n_te}; each partition returned {min(K_MAX, n_tr)} local "
        f"candidates per query, merged with reduceByKey into the global top-{K_MAX}.")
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
