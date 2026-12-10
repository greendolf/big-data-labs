# Лабораторная работа 8 — приватность и синтетические данные

**Вариант 0**: мок-схема BI КемГУ из пяти таблиц (`students`, `enrollments`, `debts`, `teachers`, `finance`).  
**Сценарий**: публикация датасета для сообщества.  
**Данные**: только синтетические, `Faker("ru_RU")`, seed 42. Реальные ПДн не использовались.

## Полный прогон выполнен

Полный пайплайн прошёл в `lab8/.venv`: PII, k-anonymity, признаки, baseline, SDV-синтез, fidelity/TSTR/DCR/NNDR, Anonymeter/membership inference и DP-сравнение. Ноутбук выполнен целиком, без ошибок: 21 клетка, 11 code-клеток.

### Ключевые результаты

| Проверка | Результат |
|---|---|
| PII: students_raw | precision 1.0, recall 1.0, residual 0 |
| PII: teachers_raw | precision 1.0, recall 1.0, residual 0 |
| k-anonymity до обобщения | k=1, 3419 singletons, 4125 комбинаций |
| k-anonymity после обобщения | k=8, 108 комбинаций, потеря информации 97.38% |
| Baseline ROC-AUC / accuracy / F1 | 0.867885 / 0.789 / 0.634315 |
| TSTR ROC-AUC / accuracy / F1 | 0.793975 / 0.771 / 0.485393 |
| TSTR ROC-AUC vs baseline | 0.91484 — гейт ≥90% пройден |
| TSTR accuracy vs baseline | 0.97719 |
| TSTR F1 vs baseline | 0.76522 — ниже 90% |
| Fidelity students / multi-table | 0.94845 / 0.90375 |
| DCR median / NNDR median | 2.3795 / 0.9474 |
| Singling-out risk vs baseline | 0.01249 vs 0.01771 |
| Linkability risk vs baseline | 0.0 vs 0.00381 |
| Inference risk vs baseline | 0.03820 vs 0.04549 |
| Membership advantage | 0.02 (2 п.п.) |
| DP ε=1 | ROC-AUC 0.875685, accuracy 0.795, final ε 0.99016 |
| DP ε=5 | ROC-AUC 0.881625, accuracy 0.797, final ε 4.99034 |

Синтез: обучено на 4000 студентов, 1000 control; синтетика — 4000 студентов, 15959 enrollments, 2380 debts, 4000 finance, 160 teachers. Доля `at_risk` — 20.425% против 20.275% в train.

## Что важно в интерпретации

- **PII precision/recall = 1.0** — потому что PII внедрены контролируемо и regex настроен на эти форматы. Это не доказывает идеальный детектор на произвольных текстах.
- **k после обобщения = 8** — гейт k ≥ 5 пройден, но потеря информации 97.38%: различимость квазиидентификаторов почти уничтожена. Это честная цена анонимизации, а не бесплатная защита.
- **TSTR ROC-AUC** проходит гейт 90% baseline, но **F1 ниже** baseline (0.485 против 0.634). Если преподаватель считает TSTR по F1, гейт не пройден. По ROC-AUC/accuracy — пройден.
- **Membership advantage 2 п.п.** — небольшой, но выше контроля. Это учебный distance-based proxy, не промышленная атака.
- **DP-модель обучалась на исходных мок-данных**, а не на синтетике. Это сравнение utility/бюджета, не замена SDV-синтезу. Secure RNG в Opacus был отключён для эксперимента.
- **Fidelity посчитана и для `students`, и для всей многотабличной схемы** (multi-table 0.90375), но часть свойств SDMetrics (Column Pair Trends, Intertable Trends) возвращает `nan`, поэтому итог — среднее по доступным свойствам.

## Запуск

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# лёгкие зависимости
pip install -r requirements-light.txt

# тяжёлые: SDV, SDMetrics, Anonymeter, Opacus, torch
pip install -r requirements.txt
```

`requirements.txt` не содержит `pycanon`, потому что `pycanon` конфликтует с `numpy<2`, нужным для SDV/Anonymeter. Если ставить только `requirements-light.txt`, `pycanon` есть. Если `pycanon` нет, `k_anonymity.py` использует собственный расчёт k.

Полный запуск:

```powershell
python -m nbconvert --to notebook --execute --inplace lab8_privacy.ipynb
```

Или по шагам:

```powershell
python generate_data.py
python pii.py
python k_anonymity.py
python features.py
python model.py
python synthesize.py
python evaluate.py
python privacy.py
python dp_compare.py
```

## Вердикт публикации

Для **учебного mock-релиза** датасет готов: PII residual = 0, k ≥ 5, TSTR ROC-AUC ≥ 90% baseline, privacy-атаки не выше контроля, доля `at_risk` сохранена, membership advantage 2 п.п.  
Оговорки для отчёта: F1 ниже baseline, часть SDMetrics-свойств даёт `nan`, membership inference — учебный proxy. Dataset card: [dataset_card.yaml](dataset_card.yaml).

## Файлы

- [generate_data.py](generate_data.py)
- [pii.py](pii.py)
- [k_anonymity.py](k_anonymity.py)
- [features.py](features.py)
- [model.py](model.py)
- [synthesize.py](synthesize.py)
- [evaluate.py](evaluate.py)
- [privacy.py](privacy.py)
- [dp_compare.py](dp_compare.py)
- [lab8_privacy.ipynb](lab8_privacy.ipynb)
- [dataset_card.yaml](dataset_card.yaml)
- [requirements-light.txt](requirements-light.txt), [requirements.txt](requirements.txt)
- [results/](results/) — JSON и график k-anonymity.
