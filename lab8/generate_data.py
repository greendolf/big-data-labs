"""Generate the Lab8 mock BI dataset for the KemSU schema.

Variant 0, business scenario "publication for the community".
Only synthetic data are used; no real personal data are accessed.

The raw tables contain deliberately injected PII. The anonymized tables
are produced with deterministic HMAC pseudonyms and no direct identifiers.
"""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path

import pandas as pd
from faker import Faker

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mock"
DATA.mkdir(parents=True, exist_ok=True)
SEED = 42
N_STUDENTS = 5000
N_TEACHERS = 200
SECRET_SALT = b"lab8-demo-salt-change-me"

PROGRAMS = ["ПИ", "ИВТ", "ПМИ", "Экономика", "История", "Биология"]
STATUSES = ["учится", "учится", "учится", "в зоне риска", "отчислен"]
COURSES = [f"C{i:03d}" for i in range(1, 41)]
GRADES = ["отлично", "хорошо", "удовлетворительно", "не сдано", "зачёт"]
DEBT_TYPES = ["академический", "финансовый", "оба"]
SCHOLARSHIPS = ["нет", "академическая", "социальная"]
DEBT_RANGES = ["0", "до 10 тыс.", "10–50 тыс.", "более 50 тыс."]
DEPARTMENTS = ["ИМИТ", "ФМФ", "ИЭиУ", "ИФИЯМ", "Биологический"]
DEGREES = ["к.ф.-м.н.", "д.ф.-м.н.", "к.п.н.", "без степени"]


def pseudonym(raw_id: str) -> str:
    digest = hmac.new(SECRET_SALT, raw_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"S-{digest[:10]}"


def make_phone(fake: Faker) -> str:
    return fake.numerify("+7 (###) ###-##-##")


def make_address(fake: Faker) -> str:
    return f"ул. {fake.street_name()}, д. {fake.building_number()}, {fake.city()}"


def main() -> None:
    fake = Faker("ru_RU")
    Faker.seed(SEED)

    students_raw = []
    students = []
    for i in range(N_STUDENTS):
        raw_id = f"STU-{i:06d}"
        p = pseudonym(raw_id)
        birth_year = fake.random_int(1998, 2005)
        region = fake.region()
        program = fake.random_element(PROGRAMS)
        enroll_year = fake.random_int(2019, 2024)
        status = fake.random_element(STATUSES)
        full_name = fake.name()
        phone = make_phone(fake)
        email = fake.email()
        address = make_address(fake)
        snils = fake.numerify("###-###-### ##")
        passport = fake.numerify("## ## ######")

        students_raw.append({
            "raw_id": raw_id,
            "full_name": full_name,
            "birth_year": birth_year,
            "region": region,
            "program": program,
            "enroll_year": enroll_year,
            "status": status,
            "phone": phone,
            "email": email,
            "address": address,
            "snils": snils,
            "passport": passport,
        })
        students.append({
            "pseudonym": p,
            "birth_year": birth_year,
            "region": region,
            "program": program,
            "enroll_year": enroll_year,
            "status": status,
        })

    teachers_raw = []
    teachers = []
    for i in range(N_TEACHERS):
        raw_id = f"TCH-{i:06d}"
        department = fake.random_element(DEPARTMENTS)
        degree = fake.random_element(DEGREES)
        teachers_raw.append({
            "raw_id": raw_id,
            "full_name": fake.name(),
            "department": department,
            "degree": degree,
            "phone": make_phone(fake),
            "email": fake.email(),
        })
        teachers.append({
            "pseudonym": pseudonym(raw_id),
            "department": department,
            "degree": degree,
        })

    enrollments = []
    for s in students:
        for semester in range(1, fake.random_int(3, 7)):
            enrollments.append({
                "pseudonym": s["pseudonym"],
                "course_id": fake.random_element(COURSES),
                "semester": semester,
                "grade": fake.random_element(GRADES),
                "attempt": fake.random_int(1, 2),
            })

    debts = []
    for s in students:
        if s["status"] in {"в зоне риска", "отчислен"}:
            for _ in range(fake.random_int(1, 2)):
                debts.append({
                    "pseudonym": s["pseudonym"],
                    "course_id": fake.random_element(COURSES),
                    "debt_type": fake.random_element(DEBT_TYPES),
                    "since_semester": fake.random_int(1, 6),
                })

    finance = [
        {
            "pseudonym": s["pseudonym"],
            "scholarship": fake.random_element(SCHOLARSHIPS),
            "paid": fake.random_element([True, True, True, False]),
            "debt_range": fake.random_element(DEBT_RANGES),
        }
        for s in students
    ]

    tables = {
        "students_raw": students_raw,
        "teachers_raw": teachers_raw,
        "students": students,
        "teachers": teachers,
        "enrollments": enrollments,
        "debts": debts,
        "finance": finance,
    }
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(DATA / f"{name}.csv", index=False)
        print(f"{name}: {len(rows)} rows")

    print("written to", DATA)


if __name__ == "__main__":
    main()
