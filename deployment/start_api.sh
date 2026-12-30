#!/usr/bin/env sh
# Hosted/API-only images have no Compose `prepare` service. Train the bundled
# demo model when the artifact is missing so /v1/ready can succeed after restart.
set -eu
cd /app
model_path="${MODEL_PATH:-model.pkl}"
if [ ! -s "$model_path" ]; then
  echo "start_api: training demo model because ${model_path} is missing"
  python -m training.train \
    --format longitudinal \
    --data data/raw/ehr_data.csv \
    --model logreg \
    --split-by-patient
fi
exec uvicorn api.main:app --host 0.0.0.0 --port 8000
