# ЛР5 — соответствие пунктам задания

| Пункт | Реализация / проверка | Ограничение |
|---|---|---|
| 1. Архитектура и выбор технологии | README, схема Kafka → Flink → Redis/ONNX; Spark — отдельный опыт | Денежные затраты в реальной среде не измерены |
| 2. Поток, окна, поздние события, state, checkpoint | `flink/src/main/java/lab5/StreamingFraud.java`, 1-минутные окна, watermark 5 с, allowed lateness 5 мин, TTL 24 ч, checkpoint 2 с | Одноузловой стенд; 24-часовой TTL не проверялся в реальном времени |
| 3. Модель и online-признаки | ONNX Runtime, Redis-кэш; `results/model_metrics.json`, `results/onnx_parity.json`; сравнение прочитанного вектора с исходным на каждом событии | Кэш текущего вектора, не исторический feature store |
| 4. Kafka + Spark + ONNX | `app/stream.py`, `app/train.py`, Spark-профиль Compose; сохранённые измерения `results/normal.json`, `results/spark_fresh.json`; PSI `results/drift.json` | Spark не достигает p99 25 мс. Перезапуск Spark ранее проверен, но отдельные визуальные доказательства MLflow не создавались; MLflow в этой части методички указан как опциональный |
| 5. Отказ и ошибки | 2 ошибочных события в DLQ, checkpoint и восстановление после SIGKILL TaskManager; `results/flink_acceptance_failure.json` | Перезапуск Redis проверен отдельно: 6000/6000; потеря диска, брокера или всего хоста не моделировалась; задержка в окно отказа выше SLA |
| 6. Мониторинг и алерты | `monitoring/`, Grafana и Prometheus; PSI 5,51 и наблюдавшийся `Lab5DataDrift` firing в `results/live_drift_alert.json` | [Скриншот Grafana](results/screenshots/grafana-flink.png); lag-max — показатель клиента Kafka, а не мгновенная группа-отставание |
| 7. Задержка и оптимизация | `results/flink_before.json`, `fresh_normal.json`, `fresh_peak.json`, `fresh_cold_start.json`, `flink_latency_spike.json`; buffer timeout 1 мс, Redis pipeline, ONNX-сессия в памяти | Испытания короткие; холодный запуск и один ранний прогон не выполнили SLA; один снимок CPU/памяти под нагрузкой сохранён; пиковые значения не измерены |
| 8. Нагрузка и проверки | `app/check_requirements.py`, normal/peak/recovery результаты, повторы и DLQ | Одновременный отказ нескольких узлов и долговременная стабильность не проверялись |
| Формат поставки | Compose собирает образы, создаёт topic, запускает pipeline/monitoring/generator; автоматическая проверка; README и notebook | Зависит от Docker Hub и Maven при первой сборке; [сохранён скриншот Grafana](results/screenshots/grafana-flink.png) |

Итоговые прогоны: p99 5 и 4 мс; после перезапуска Redis потерь нет (6000/6000), p99 в окно отказа 7194,04 мс. Полная таблица и ограничения — в [README](README.md#итоговая-проверка-4-декабря-2026-года).
