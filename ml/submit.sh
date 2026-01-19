#!/bin/bash
set -e

echo "Starting Spark ML training job..."

spark-submit \
  --master ${SPARK_MASTER_URL} \
  /app/train_model.py \
  --input_path ${INPUT_PATH} \
  --model_out ${MODEL_OUT} \
  --window "${WINDOW}" \
  --slide "${SLIDE}" \
  --horizon_steps ${HORIZON_STEPS} \
  --top_n_types ${TOP_N_TYPES} \
  --algo ${ALGO}

echo "Training finished."
