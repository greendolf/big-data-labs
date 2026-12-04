#!/bin/bash
set -euo pipefail
mkdir -p /work/runtime
if [ ! -f /work/runtime/fraud.onnx ]; then python3 /work/app/train.py; fi
exec /opt/spark/bin/spark-submit --master 'local[4]' --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.5 /work/app/stream.py
