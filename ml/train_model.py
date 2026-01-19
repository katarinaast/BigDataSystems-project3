import os
import json
import argparse
import re
from datetime import datetime

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    col, upper, when, window as win,
    count as fcount, avg as favg, sum as fsum,
    hour, dayofweek, lead, desc, expr
)

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml.regression import GBTRegressor, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder


def parse_args():
    parser = argparse.ArgumentParser(
        description="Spark ML training for crime prediction (with CV validation + hold-out test)"
    )

    parser.add_argument("--input_path", default="/data/crimes_1gb.csv")
    parser.add_argument("--model_out", default="/models/crime_count_model")

    parser.add_argument("--window", default="1 hour")
    parser.add_argument("--slide", default="1 hour")
    parser.add_argument("--horizon_steps", type=int, default=1)

    parser.add_argument("--top_n_types", type=int, default=5)
    parser.add_argument("--algo", choices=["gbt", "rf"], default="gbt")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--cv_folds", type=int, default=3)
    parser.add_argument("--cv_parallelism", type=int, default=2)

    parser.add_argument("--train_fraction", type=float, default=0.8)

    parser.add_argument(
        "--grid",
        choices=["small", "medium", "large"],
        default="small",
        help="Hyperparameter grid size (small recommended for local Docker)."
    )

    return parser.parse_args()


def sanitize_type_name(value: str) -> str:
    value = (value or "").upper().strip()
    value = re.sub(r"[^A-Z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value if value else "UNKNOWN"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def main():
    args = parse_args()

    ensure_dir("/models")

    spark = (
        SparkSession.builder
        .appName("CrimeModelTraining")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.warehouse.dir", "/tmp")
        .config("spark.driver.extraJavaOptions", "-Duser.home=/tmp")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    run_started = datetime.utcnow().isoformat() + "Z"

    raw = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .csv(args.input_path)
    )

    df = raw.select(
        col("Date").alias("event_time_str"),
        col("District").alias("district"),
        col("Arrest").alias("arrest_str"),
        col("Domestic").alias("domestic_str"),
        col("Primary Type").alias("primary_type")
    )

    df = df.withColumn(
        "event_time",
        expr("""
            coalesce(
                try_to_timestamp(event_time_str, 'MM/dd/yyyy hh:mm:ss a'),
                try_to_timestamp(event_time_str, 'M/d/yyyy h:mm:ss a'),
                try_to_timestamp(event_time_str, 'MM/dd/yyyy HH:mm:ss'),
                try_to_timestamp(event_time_str, 'M/d/yyyy H:mm:ss')
            )
        """)
    )

    df = (
        df.withColumn("arrest_i", when(upper(col("arrest_str")) == "TRUE", 1.0).otherwise(0.0))
          .withColumn("domestic_i", when(upper(col("domestic_str")) == "TRUE", 1.0).otherwise(0.0))
    )

    df = (
        df.dropna(subset=["event_time", "district"])
          .withColumn("district_str", col("district").cast("string"))
    )

    top_types_rows = (
        df.groupBy("primary_type")
          .count()
          .orderBy(desc("count"))
          .limit(args.top_n_types)
          .collect()
    )
    top_types = [r["primary_type"] for r in top_types_rows if r["primary_type"]]

    type_feature_map = {t: f"cnt_type_{sanitize_type_name(t)}" for t in top_types}
    type_feature_cols = list(type_feature_map.values())

    print("Top crime types:")
    for t in top_types:
        print(f" - {t}")

    agg_exprs = [
        fcount("*").alias("crime_count"),
        favg("arrest_i").alias("arrest_rate"),
        favg("domestic_i").alias("domestic_rate")
    ]

    for t in top_types:
        agg_exprs.append(
            fsum(when(col("primary_type") == t, 1).otherwise(0))
            .cast("double")
            .alias(type_feature_map[t])
        )

    agg = (
        df.groupBy(
            win(col("event_time"), args.window, args.slide).alias("w"),
            col("district_str")
        )
        .agg(*agg_exprs)
        .withColumn("window_start", col("w.start"))
        .withColumn("window_end", col("w.end"))
        .drop("w")
        .withColumn("hour", hour(col("window_start")).cast("double"))
        .withColumn("day_of_week", dayofweek(col("window_start")).cast("double"))
    )

    window_spec = Window.partitionBy("district_str").orderBy("window_start")
    
    labeled = (
        agg.withColumn("label", lead("crime_count", args.horizon_steps).over(window_spec))
           .dropna(subset=["label"])
    )

    labeled = labeled.cache()
    _ = labeled.count()

    train_df, test_df = labeled.randomSplit(
        [args.train_fraction, 1.0 - args.train_fraction],
        seed=args.seed
    )

    indexer = StringIndexer(
        inputCol="district_str",
        outputCol="district_idx",
        handleInvalid="keep"
    )

    encoder = OneHotEncoder(
        inputCol="district_idx",
        outputCol="district_ohe"
    )

    feature_cols = (
        ["crime_count", "arrest_rate", "domestic_rate", "hour", "day_of_week"]
        + type_feature_cols
        + ["district_ohe"]
    )

    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features"
    )

    evaluator = RegressionEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="rmse"
    )

    if args.algo == "rf":
        regressor = RandomForestRegressor(
            featuresCol="features",
            labelCol="label",
            seed=args.seed
        )

        if args.grid == "small":
            param_grid = (
                ParamGridBuilder()
                .addGrid(regressor.numTrees, [50])
                .addGrid(regressor.maxDepth, [5, 8])
                .build()
            )
        elif args.grid == "medium":
            param_grid = (
                ParamGridBuilder()
                .addGrid(regressor.numTrees, [50, 100])
                .addGrid(regressor.maxDepth, [5, 10])
                .build()
            )
        else:  # large
            param_grid = (
                ParamGridBuilder()
                .addGrid(regressor.numTrees, [50, 100, 150])
                .addGrid(regressor.maxDepth, [5, 10, 15])
                .build()
            )

    else:
        regressor = GBTRegressor(
            featuresCol="features",
            labelCol="label",
            seed=args.seed
        )

        if args.grid == "small":
            param_grid = (
                ParamGridBuilder()
                .addGrid(regressor.maxDepth, [3, 5])
                .addGrid(regressor.maxIter, [30])
                .build()
            )
        elif args.grid == "medium":
            param_grid = (
                ParamGridBuilder()
                .addGrid(regressor.maxDepth, [3, 5])
                .addGrid(regressor.maxIter, [30, 50])
                .addGrid(regressor.stepSize, [0.1])
                .build()
            )
        else:
            param_grid = (
                ParamGridBuilder()
                .addGrid(regressor.maxDepth, [3, 5, 7])
                .addGrid(regressor.maxIter, [30, 50])
                .addGrid(regressor.stepSize, [0.05, 0.1])
                .build()
            )

    pipeline = Pipeline(stages=[indexer, encoder, assembler, regressor])

    print(f"\nStarting CrossValidator: algo={args.algo}, folds={args.cv_folds}, grid={len(param_grid)} combos, parallelism={args.cv_parallelism}")

    cv = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=args.cv_folds,
        parallelism=args.cv_parallelism,
        seed=args.seed
    )

    cv_model = cv.fit(train_df)
    best_model = cv_model.bestModel

    test_predictions = best_model.transform(test_df)
    test_rmse = evaluator.evaluate(test_predictions)
    print(f"\nTEST RMSE: {test_rmse:.4f}")

    best_model.write().overwrite().save(args.model_out)

    run_finished = datetime.utcnow().isoformat() + "Z"

    meta = {
        "run_started_utc": run_started,
        "run_finished_utc": run_finished,
        "input_path": args.input_path,
        "model_out": args.model_out,
        "algo": args.algo,
        "grid": args.grid,
        "window": args.window,
        "slide": args.slide,
        "horizon_steps": args.horizon_steps,
        "top_n_types": args.top_n_types,
        "top_types": top_types,
        "features": feature_cols,
        "train_fraction": args.train_fraction,
        "cv_folds": args.cv_folds,
        "cv_parallelism": args.cv_parallelism,
        "cv_avg_metrics": [float(x) for x in cv_model.avgMetrics],
        "test_rmse": float(test_rmse)
    }

    meta_file = os.path.join(args.model_out, "training_meta.json")
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nBest model + metadata saved to {args.model_out}")
    print(f"Metadata: {meta_file}")

    spark.stop()


if __name__ == "__main__":
    main()
