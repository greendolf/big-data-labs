"""Regex-first PII detection and masking for Lab8.

Presidio is optional: the pipeline works with deterministic regex rules even
when Presidio is not installed. This is intentional for a light local run.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mock"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

PII_COLUMNS = {
    "students_raw": ["full_name", "phone", "email", "address", "snils", "passport"],
    "teachers_raw": ["full_name", "phone", "email"],
}

COLUMN_ENTITY = {
    "full_name": "RU_FULL_NAME",
    "phone": "RU_PHONE",
    "email": "EMAIL",
    "address": "RU_ADDRESS",
    "snils": "RU_SNILS",
    "passport": "RU_PASSPORT",
}

PATTERNS = OrderedDict({
    "RU_PHONE": re.compile(r"\+7\s?\(\d{3}\)\s?\d{3}-\d{2}-\d{2}"),
    "EMAIL": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "RU_SNILS": re.compile(r"\b\d{3}-\d{3}-\d{3}\s+\d{2}\b"),
    "RU_PASSPORT": re.compile(r"\b\d{2}\s+\d{2}\s+\d{6}\b"),
    "RU_ADDRESS": re.compile(r"(?:ул\.|улица|пр\.|проспект|г\.|город)\s+.+?,\s*д\.\s*\d+(?:,\s*[^,]+)?"),
    "RU_FULL_NAME": re.compile(r"(?:[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?\s+){2,3}[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?"),
})

TOKEN = {
    "RU_PHONE": "[ТЕЛЕФОН]",
    "EMAIL": "[EMAIL]",
    "RU_SNILS": "[СНИЛС]",
    "RU_PASSPORT": "[ПАСПОРТ]",
    "RU_ADDRESS": "[АДРЕС]",
    "RU_FULL_NAME": "[ФИО]",
    "RU_INN": "[ИНН]",
    "RU_OGRN": "[ОГРН]",
}


def _presidio_engine():
    try:
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    except Exception:
        return None
    try:
        engine = AnalyzerEngine()
        for entity, regex, score in [
            ("RU_SNILS", r"\d{3}-\d{3}-\d{3}\s+\d{2}", 0.85),
            ("RU_PASSPORT", r"\d{2}\s+\d{2}\s+\d{6}", 0.75),
        ]:
            engine.registry.add_recognizer(
                PatternRecognizer(
                    supported_entity=entity,
                    patterns=[Pattern(name=entity.lower(), regex=regex, score=score)],
                )
            )
        return engine
    except Exception:
        return None


_ENGINE = _presidio_engine()


def detect(text: str, use_presidio: bool = False) -> list[dict]:
    """Return non-overlapping regex hits. Presidio annotations are optional."""
    if not isinstance(text, str) or not text:
        return []
    hits = []
    for entity, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            hits.append({"entity": entity, "start": match.start(), "end": match.end()})
    if use_presidio and _ENGINE is not None:
        try:
            for result in _ENGINE.analyze(text=text, language="ru"):
                hits.append({
                    "entity": result.entity_type,
                    "start": result.start,
                    "end": result.end,
                })
        except Exception:
            pass
    # Prefer longer spans and remove overlaps.
    hits.sort(key=lambda h: (h["start"], -(h["end"] - h["start"])))
    clean = []
    last_end = -1
    for h in hits:
        if h["start"] >= last_end:
            clean.append(h)
            last_end = h["end"]
    return clean


def mask_text(text: str, entities: list[dict]) -> str:
    if not entities:
        return text
    chars = list(text)
    for entity in sorted(entities, key=lambda e: e["start"], reverse=True):
        token = TOKEN.get(entity["entity"], "[PII]")
        chars[entity["start"]:entity["end"]] = token
    return "".join(chars)


def evaluate_table(df: pd.DataFrame, pii_cols: list[str], use_presidio: bool = False) -> dict:
    tp = fp = fn = 0
    residual = 0
    for _, row in df.iterrows():
        expected = {COLUMN_ENTITY[col] for col in pii_cols}
        detected = set()
        for col in pii_cols:
            value = str(row[col])
            entities = detect(value, use_presidio=use_presidio)
            detected.update(e["entity"] for e in entities)
            masked = mask_text(value, entities)
            if value and value in masked:
                residual += 1
        tp += len(expected & detected)
        fp += len(detected - expected)
        fn += len(expected - detected)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "residual_pii_values": residual,
    }


def process() -> dict:
    raw_students = pd.read_csv(DATA / "students_raw.csv")
    raw_teachers = pd.read_csv(DATA / "teachers_raw.csv")
    metrics = {}
    masked_tables = {}
    for name, df in [("students_raw", raw_students), ("teachers_raw", raw_teachers)]:
        cols = PII_COLUMNS[name]
        metrics[name] = evaluate_table(df, cols)
        masked = df.copy()
        for col in cols:
            masked[col] = masked[col].map(lambda value: mask_text(str(value), detect(str(value))))
        masked_tables[name] = masked
        masked.to_csv(DATA / f"{name}_masked.csv", index=False)

    out = {
        "tables": metrics,
        "note": "Regex-first detector; Presidio is optional and may add RU entities when installed.",
    }
    (RESULTS / "pii_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    process()
