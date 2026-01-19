import os
import json
import argparse
import re
import traceback
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, expr, window as win,
    when, upper, count as fcount, avg as favg, sum as fsum,
    hour, dayofweek, lit
)
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml import PipelineModel


def parse_args():
    p = argparse.ArgumentParser("Crime Stream Predict (Windows-safe writer)")
    p.add_argument("--kafka_bootstrap", default="kafka:9092")
    p.add_argument("--topic", default="crime-events")

    p.add_argument("--model_path", default="/models/crime_count_model")
    p.add_argument("--meta_path", default="/models/crime_count_model/training_meta.json")

    p.add_argument("--window", default="1 minute")
    p.add_argument("--slide", default="1 minute")
    p.add_argument("--watermark", default="5 minutes")
    p.add_argument("--trigger", default="15 seconds")

    p.add_argument("--out_dir", default="/out")  # host mount
    p.add_argument("--checkpoint_dir", default="/tmp/checkpoints/crime_predict_demo")  # container fs
    p.add_argument("--starting_offsets", choices=["earliest", "latest"], default="earliest")
    p.add_argument("--shuffle_partitions", type=int, default=8)

    return p.parse_args()


def sanitize_type_name(value: str) -> str:
    value = (value or "").upper().strip()
    value = re.sub(r"[^A-Z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value if value else "UNKNOWN"


def load_meta(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def write_ndjson(df, out_file: str):
    rows = df.toJSON().collect()
    ensure_dir(os.path.dirname(out_file))
    with open(out_file, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(r)
            f.write("\n")


def main():
    args = parse_args()

    out_predictions = os.path.join(args.out_dir, "predictions")
    out_features = os.path.join(args.out_dir, "features")

    ensure_dir(out_predictions)
    ensure_dir(out_features)
    ensure_dir("/tmp/checkpoints")

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    checkpoint = f"{args.checkpoint_dir}_{run_id}"
    ensure_dir(checkpoint)

    spark = (
        SparkSession.builder
        .appName("CrimeStreamPredict")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.warehouse.dir", "/tmp")
        .config("spark.driver.extraJavaOptions", "-Duser.home=/tmp")
        .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("INFO")

    print("=== CONFIG ===")
    print("Kafka:", args.kafka_bootstrap, "topic=", args.topic, "startingOffsets=", args.starting_offsets)
    print("Model:", args.model_path)
    print("Meta:", args.meta_path)
    print("Out predictions:", out_predictions)
    print("Out features:", out_features)
    print("Checkpoint:", checkpoint)
    print("==============")

    meta = load_meta(args.meta_path)
    top_types = meta.get("top_types", [])
    if not top_types:
        raise RuntimeError(f"training_meta.json nema 'top_types' ({args.meta_path})")

    type_feature_map = {t: f"cnt_type_{sanitize_type_name(t)}" for t in top_types}
    model = PipelineModel.load(args.model_path)

    schema = StructType([
        StructField("id", StringType(), True),
        StructField("case_number", StringType(), True),
        StructField("date", StringType(), True),
        StructField("primary_type", StringType(), True),
        StructField("arrest", StringType(), True),
        StructField("domestic", StringType(), True),
        StructField("district", StringType(), True),
        StructField("latitude", StringType(), True),
        StructField("longitude", StringType(), True),
        StructField("location", StringType(), True),
    ])

    kafka_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", args.kafka_bootstrap)
        .option("subscribe", args.topic)
        .option("startingOffsets", args.starting_offsets)
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed = (
        kafka_df
        .selectExpr("CAST(value AS STRING) AS json_str")
        .select(from_json(col("json_str"), schema).alias("j"))
        .select("j.*")
        .withColumn(
            "event_time",
            expr("""
                coalesce(
                    try_to_timestamp(date, 'MM/dd/yyyy hh:mm:ss a'),
                    try_to_timestamp(date, 'M/d/yyyy h:mm:ss a'),
                    try_to_timestamp(date, 'MM/dd/yyyy HH:mm:ss'),
                    try_to_timestamp(date, 'M/d/yyyy H:mm:ss')
                )
            """)
        )
        .withColumn("arrest_i", when(upper(col("arrest")) == "TRUE", 1.0).otherwise(0.0))
        .withColumn("domestic_i", when(upper(col("domestic")) == "TRUE", 1.0).otherwise(0.0))
        .withColumn("district_str", col("district").cast("string"))
        .dropna(subset=["event_time", "district_str"])
    )

    agg_exprs = [
        fcount(lit(1)).alias("crime_count"),
        favg("arrest_i").alias("arrest_rate"),
        favg("domestic_i").alias("domestic_rate"),
    ]
    for t in top_types:
        agg_exprs.append(
            fsum(when(col("primary_type") == t, 1).otherwise(0)).cast("double").alias(type_feature_map[t])
        )

    features_stream = (
        parsed
        .groupBy(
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

    def predict_and_write(batch_df, batch_id: int):
        try:
            if batch_df.rdd.isEmpty():
                print(f"[foreachBatch] batch_id={batch_id} empty -> skip")
                return

            features_out = batch_df.select(
                "window_start", "window_end", "district_str",
                "crime_count", "arrest_rate", "domestic_rate",
                "hour", "day_of_week",
                *[type_feature_map[t] for t in top_types]
            )

            pred = model.transform(batch_df)
            if "prediction" in pred.columns:
                pred_out = pred.select(
                    "window_start", "window_end", "district_str",
                    "crime_count", "arrest_rate", "domestic_rate",
                    "hour", "day_of_week",
                    col("prediction").cast("double").alias("prediction")
                )
            else:
                pred_out = features_out.withColumn("prediction", lit(None).cast("double"))

            feat_file = os.path.join(out_features, f"batch_{batch_id}.ndjson")
            pred_file = os.path.join(out_predictions, f"batch_{batch_id}.ndjson")

            write_ndjson(features_out, feat_file)
            write_ndjson(pred_out, pred_file)

            print(f"[foreachBatch] batch_id={batch_id} wrote:")
            print("  features ->", feat_file)
            print("  preds    ->", pred_file)

        except Exception as e:
            print("!!!!! ERROR in foreachBatch !!!!!", batch_id, repr(e))
            print(traceback.format_exc())
            raise

    query = (
        features_stream.writeStream
        .outputMode("update")
        .foreachBatch(predict_and_write)
        .option("checkpointLocation", checkpoint)
        .trigger(processingTime=args.trigger)
        .start()
    )

    query.awaitTermination()


if __name__ == "__main__":
    main()
