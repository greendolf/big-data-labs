# Лабораторная 7 — мультимодальные данные

## Что сделано

Реализован полный цикл лабораторной на **варианте 0** (`ashraq/fashion-product-images-small`):

1. декодирование изображений и единый препроцессинг;
2. CLIP-эмбеддинги + проверка качества (PCA, t-SNE, top-5 соседей, текстовые запросы);
3. join таблицы и эмбеддингов по `id` без утечки;
4. три конфигурации LightGBM: только таблица, только изображение, обе модальности;
5. LanceDB top-k поиск с табличным фильтром и оценкой precision/recall/latency;
6. воспроизводимый ноутбук, скрипты и `requirements.txt`.

## Данные

- **Датасет:** `ashraq/fashion-product-images-small`.
- **Источник:** <https://huggingface.co/datasets/ashraq/fashion-product-images-small>.
- **Полный размер:** 44 072 строки, 10 табличных колонок + изображение.
- **В лаборатории:** стратифицированная подвыборка **20%** — ровно **8 815 строк** (по категориям сохранены пропорции полного набора). Преподаватель разрешил скачивать часть датасета; полный Parquet-архив (44 072 строки, 271 МБ) скачан, но в ноутбуке используется 20% подвыборка.
- **Сеть:** CDN Hugging Face (Xet/CAS) на этой машине блокировался, поэтому полные Parquet-шарды взяты из публичного зеркала Gitee того же датасета; скрипт может использовать локальные файлы, если они уже лежат в `lab7/data/gitee/`.
- **Лицензия:** в карточке Hugging Face лицензия не указана. Это ограничение зафиксировано здесь; для production нужно уточнять права на изображения и таблицы.
- **В Git не коммитятся:** `lab7/data/`, `lab7/.venv/`, Hugging Face cache, Parquet с изображениями и эмбеддингами.

## Файлы

```
lab7/
├── lab7_multimodal.ipynb      # основной ноутбук, все 6 частей
├── download_data.py           # полный Parquet + стратифицированная 20% подвыборка
├── download_clip.py           # локальный CLIP ViT-B/32 checkpoint
├── prepare_embeddings.py      # кэш 512-мерных эмбеддингов
├── requirements.txt           # версии зависимостей
├── README.md
└── results/                   # графики, JSON-метрики (создаётся ноутбуком)
```

## Запуск

Нужен Python 3.11–3.13. Здесь использован Python 3.12.

```powershell
# из корня репозитория
uv venv lab7\.venv --python 3.12
uv pip install --python lab7\.venv\Scripts\python.exe -r lab7\requirements.txt

lab7\.venv\Scripts\python.exe lab7\download_data.py
lab7\.venv\Scripts\python.exe lab7\download_clip.py
lab7\.venv\Scripts\python.exe lab7\prepare_embeddings.py

lab7\.venv\Scripts\python.exe -m ipykernel install --user --name lab7 --display-name lab7
lab7\.venv\Scripts\python.exe -m nbconvert --execute --to notebook --inplace --ExecutePreprocessor.kernel_name=lab7 lab7\lab7_multimodal.ipynb
```

Если `pip` доступен, вместо `uv pip` можно использовать `pip install -r lab7/requirements.txt`.

## Методика

### 1. Препроцессинг

- изображения декодируются из JPEG-байтов в RGB;
- используется один и тот же CLIP-transform для обучения и инференса: resize 224, center crop, CLIP normalization;
- эмбеддинги считаются батчами, L2-нормируются и кэшируются в `data/embeddings.npy`.

### 2. Качество эмбеддингов

- PCA и t-SNE с окраской по `masterCategory`;
- top-5 соседей по косинусу для нескольких товаров;
- текстовые запросы (`a photo of a shoe`, `a photo of a handbag`, ...) и precision@10 по ожидаемой категории.

### 3. Join и отсутствие утечки

- ключ `id`; `validate="one_to_one"`; проверка, что число строк после join равно числу строк таблицы;
- train/test split делается **до** fit `OneHotEncoder`; энкодер фитится только на train;
- целевая метка `is_footwear` не входит в признаки; `masterCategory` исключён из табличных признаков.

### 4. Три конфигурации

- таблица: one-hot категорий + `year`;
- изображение: 512-мерный CLIP-вектор;
- обе модальности: конкатенация;
- LightGBM, одинаковый split, метрики ROC-AUC / accuracy / F1;
- устойчивость: 5 разных `random_state` для модели.

### 5. LanceDB

- таблица `products` с `item_id`, `articleType`, `baseColour`, `season`, `masterCategory`, `encoder_name`, `vector` (fixed-size 512, float32);
- поиск cosine с фильтром `baseColour` и без фильтра;
- precision@10, recall@10 против честного перебора и медианная latency.

### 6. Воспроизводимость

- фиксированные версии ключевых библиотек в `requirements.txt`;
- фиксированный `SEED=42`;
- все проверки — assertions в ноутбуке;
- данные и эмбеддинги не коммитятся, но скрипты полностью восстанавливают их.

## Результаты

Ноутбук выполнен на 8 815 строках, split 80/20, `SEED=42`.

**LightGBM, ROC-AUC / accuracy / F1:**

| Конфигурация | ROC-AUC | Accuracy | F1 |
|---|---:|---:|---:|
| только таблица | 1.0000 | 1.0000 | 1.0000 |
| только изображение | 0.999994 | 0.997731 | 0.994536 |
| обе модальности | 1.0000 | 1.0000 | 1.0000 |

Все пять `random_state` (42–46) дают те же значения: таблица и обе модальности — 1.0, изображение — 0.999994 ROC-AUC. Это не утечка целевой переменной: `masterCategory` не входит в признаки, а `articleType` (например, `Shoes`) почти детерминированно связан с `Footwear`, поэтому задача для табличной модели тривиальна. Это ограничение предметной области, а не ошибка join.

**Текстовые запросы CLIP:** precision@10 = 1.0 для всех четырёх запросов (`shoe`, `handbag`, `t-shirt`, `sunglasses`); в top-10 только ожидаемая категория.

**LanceDB, 60 запросов, top-10:**

| Режим | Precision@10 | Recall@10 | Median latency |
|---|---:|---:|---:|
| фильтр по `baseColour` | 0.6267 | 1.0000 | 24.05 ms |
| без фильтра | 0.7567 | 1.0000 | 20.61 ms |

Recall@10 равен 1.0, потому что LanceDB возвращает те же `item_id`, что и точный перебор по косинусу. Precision ниже для фильтра: фильтр уменьшает набор кандидатов, и среди них не всегда 10 товаров того же `articleType`.

Артефакты:

- `results/metrics.json` — три конфигурации;
- `results/seed_stability.json` — пять seed;
- `results/search_metrics.json` — precision/recall/latency;
- `results/text_query.json` — текстовые запросы;
- `results/embeddings_pca.png`, `results/embeddings_tsne.png`;
- `results/nearest_neighbors.png`;
- `results/search_examples.png`.

## Ограничения

- бинарная метка `Footwear` — упрощение; табличная модель получает ROC-AUC 1.0 из-за сильной связи `articleType` с целевой категорией, это не multiclass-категоризация;
- подвыборка 20% (8 815 строк), а не полный датасет; полный набор скачан, но не используется целиком;
- лицензия датасета не указана;
- latency LanceDB измерена локально, без production-нагрузки;
- CPU-путь; локальная RTX 3050 не использовалась, чтобы не отклоняться от рекомендаций задания. CLIP-эмбеддинги для 8 815 изображений считались на CPU примерно за 284 секунды.
