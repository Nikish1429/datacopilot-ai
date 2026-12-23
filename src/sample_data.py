"""Synthetic enterprise benchmark datasets with ground-truth labels.

Generates reproducible datasets representing finance, HR/payroll, and retail
workloads with controlled PII columns, missing values, duplicates, and
injected statistical anomalies for evaluation & interactive demos.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_FIRST_NAMES = [
    "Aarav",
    "Priya",
    "Karthik",
    "Ananya",
    "Rohan",
    "Meera",
    "Vikram",
    "Sneha",
    "Arjun",
    "Divya",
    "Alice",
    "Bob",
    "Charlie",
    "Diana",
    "Ethan",
    "Fiona",
    "Grace",
    "Hannah",
    "Isaac",
    "Julia",
    "Liam",
    "Noah",
    "Olivia",
    "Sophia",
    "Lucas",
    "Maya",
    "Nikhil",
    "Kavya",
    "Siddharth",
    "Neha",
]

_LAST_NAMES = [
    "Sharma",
    "Patel",
    "Nair",
    "Reddy",
    "Iyer",
    "Menon",
    "Verma",
    "Gupta",
    "Kumar",
    "Jinkala",
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Miller",
    "Davis",
    "Wilson",
    "Anderson",
    "Taylor",
]


def _make_luhn_card(rng: np.random.Generator, prefix: str = "4532") -> str:
    """Generate a synthetic Luhn-valid Visa-style card number."""
    body = [int(d) for d in prefix] + [
        int(x) for x in rng.integers(0, 10, size=15 - len(prefix))
    ]
    total = 0
    for idx, val in enumerate(reversed(body)):
        if idx % 2 == 0:
            dbl = val * 2
            total += dbl - 9 if dbl > 9 else dbl
        else:
            total += val
    check = (10 - (total % 10)) % 10
    digits = "".join(str(x) for x in body + [check])
    return f"{digits[:4]}-{digits[4:8]}-{digits[8:12]}-{digits[12:]}"


def _make_ssn(rng: np.random.Generator) -> str:
    """Generate a synthetic non-placeholder US SSN."""
    area = int(rng.integers(100, 660))
    group = int(rng.integers(10, 99))
    serial = int(rng.integers(1000, 9999))
    return f"{area:03d}-{group:02d}-{serial:04d}"


def _make_phone(rng: np.random.Generator) -> str:
    """Generate a synthetic US phone number."""
    npa = int(rng.integers(201, 899))
    nxx = int(rng.integers(200, 899))
    line = int(rng.integers(1000, 9999))
    return f"({npa:03d}) {nxx:03d}-{line:04d}"


def _make_iban(rng: np.random.Generator) -> str:
    """Generate a synthetic GB-format IBAN."""
    digits = "".join(str(int(x)) for x in rng.integers(0, 10, size=14))
    return f"GB82WEST{digits}"


def generate_hr_payroll_dataset(
    n_rows: int = 500,
    anomaly_rate: float = 0.05,
    seed: int = 42,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Create a synthetic Enterprise HR & Payroll benchmark dataset."""
    rng = np.random.default_rng(seed)
    n_anom = max(1, int(round(n_rows * anomaly_rate)))
    anom_indices = set(rng.choice(n_rows, size=n_anom, replace=False).tolist())

    depts = ["Engineering", "Finance", "Sales", "Operations", "HR", "Legal"]
    regions = ["Chennai", "Bengaluru", "Mumbai", "Hyderabad", "Pune"]
    base_date = datetime.date(2020, 1, 1)

    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        first = _FIRST_NAMES[int(rng.integers(0, len(_FIRST_NAMES)))]
        last = _LAST_NAMES[int(rng.integers(0, len(_LAST_NAMES)))]
        full_name = f"{first} {last}"
        email = f"{first.lower()}.{last.lower()}{i}@enterprise.local"
        phone = _make_phone(rng)
        ssn = _make_ssn(rng)
        dept = depts[int(rng.integers(0, len(depts)))]
        region = regions[int(rng.integers(0, len(regions)))]

        tenure = round(float(np.clip(rng.normal(4.5, 2.2), 0.2, 18.0)), 1)
        salary = round(
            float(np.clip(rng.normal(68000, 14000) + tenure * 2400, 32000, 160000)),
            2,
        )
        bonus = round(float(np.clip(salary * rng.uniform(0.05, 0.18), 1000, 35000)), 2)
        overtime_hrs = round(float(np.clip(rng.normal(12, 6), 0, 40)), 1)
        perf_score = round(float(np.clip(rng.normal(3.6, 0.6), 1.0, 5.0)), 2)

        if i in anom_indices:
            kind = i % 3
            if kind == 0:
                salary = round(float(salary * rng.uniform(5.5, 10.5)), 2)
                bonus = round(float(bonus * rng.uniform(4.0, 8.0)), 2)
            elif kind == 1:
                overtime_hrs = round(float(rng.uniform(130.0, 220.0)), 1)
                bonus = round(float(rng.uniform(95000.0, 180000.0)), 2)
            else:
                salary = round(float(rng.uniform(1500.0, 4500.0)), 2)
                perf_score = 5.0
                tenure = round(float(rng.uniform(28.0, 42.0)), 1)

        hire_date = base_date + datetime.timedelta(days=int(rng.integers(0, 1900)))

        # Inject sparse realistic nulls
        if i % 57 == 0 and i not in anom_indices:
            overtime_hrs_val: float | None = None
        else:
            overtime_hrs_val = overtime_hrs

        rows.append(
            {
                "employee_id": f"EMP-{1000 + i}",
                "employee_name": full_name,
                "email": email,
                "phone": phone,
                "ssn": ssn,
                "department": dept,
                "region": region,
                "hire_date": hire_date,
                "tenure_years": tenure,
                "salary": salary,
                "bonus": bonus,
                "overtime_hours": overtime_hrs_val,
                "performance_score": perf_score,
            }
        )

    df = pl.DataFrame(rows)
    ground_truth = {
        "dataset": "hr_payroll_benchmark",
        "rows": n_rows,
        "anomaly_indices": sorted(anom_indices),
        "anomaly_labels": [1 if i in anom_indices else 0 for i in range(n_rows)],
        "pii_columns": {
            "employee_name": "PERSON",
            "email": "EMAIL_ADDRESS",
            "phone": "PHONE_NUMBER",
            "ssn": "US_SSN",
        },
        "expected_pii_counts": {
            "employee_name": n_rows,
            "email": n_rows,
            "phone": n_rows,
            "ssn": n_rows,
        },
    }
    return df, ground_truth


def generate_retail_sales_dataset(
    n_rows: int = 800,
    anomaly_rate: float = 0.05,
    seed: int = 123,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Create a synthetic Retail Sales Transactions benchmark dataset."""
    rng = np.random.default_rng(seed)
    n_anom = max(1, int(round(n_rows * anomaly_rate)))
    anom_indices = set(rng.choice(n_rows, size=n_anom, replace=False).tolist())

    categories = ["Electronics", "Furniture", "Office Supplies", "Apparel"]
    regions = ["North", "South", "East", "West"]
    channels = ["Online", "Retail Store", "Enterprise B2B"]
    base_date = datetime.date(2024, 1, 1)

    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        first = _FIRST_NAMES[int(rng.integers(0, len(_FIRST_NAMES)))]
        last = _LAST_NAMES[int(rng.integers(0, len(_LAST_NAMES)))]
        customer = f"{first} {last}"
        email = f"{first.lower()}.{last.lower()}{i}@shopper.org"
        phone = _make_phone(rng)
        card = _make_luhn_card(rng)
        category = categories[int(rng.integers(0, len(categories)))]
        region = regions[int(rng.integers(0, len(regions)))]
        channel = channels[int(rng.integers(0, len(channels)))]

        order_date = base_date + datetime.timedelta(days=int(rng.integers(0, 700)))
        quantity = int(np.clip(rng.poisson(4) + 1, 1, 20))
        unit_price = round(float(np.clip(rng.normal(120, 45), 15, 380)), 2)
        discount_pct = round(float(np.clip(rng.normal(8, 5), 0, 28)), 2)
        shipping_cost = round(float(np.clip(rng.normal(18, 7), 0, 50)), 2)

        if i in anom_indices:
            if i % 2 == 0:
                quantity = int(rng.integers(95, 260))
                discount_pct = round(float(rng.uniform(72.0, 96.0)), 2)
            else:
                unit_price = round(float(rng.uniform(1800.0, 5400.0)), 2)
                shipping_cost = round(float(rng.uniform(350.0, 920.0)), 2)

        gross = quantity * unit_price
        revenue = round(gross * (1.0 - discount_pct / 100.0), 2)

        rows.append(
            {
                "order_id": f"ORD-{50000 + i}",
                "order_date": order_date,
                "customer_name": customer,
                "customer_email": email,
                "phone": phone,
                "payment_card": card,
                "category": category,
                "region": region,
                "sales_channel": channel,
                "quantity": quantity,
                "unit_price": unit_price,
                "discount_pct": discount_pct,
                "shipping_cost": shipping_cost,
                "revenue": revenue,
            }
        )

    df = pl.DataFrame(rows)
    ground_truth = {
        "dataset": "retail_sales_benchmark",
        "rows": n_rows,
        "anomaly_indices": sorted(anom_indices),
        "anomaly_labels": [1 if i in anom_indices else 0 for i in range(n_rows)],
        "pii_columns": {
            "customer_name": "PERSON",
            "customer_email": "EMAIL_ADDRESS",
            "phone": "PHONE_NUMBER",
            "payment_card": "CREDIT_CARD",
        },
        "expected_pii_counts": {
            "customer_name": n_rows,
            "customer_email": n_rows,
            "phone": n_rows,
            "payment_card": n_rows,
        },
    }
    return df, ground_truth


def generate_banking_dataset(
    n_rows: int = 600,
    anomaly_rate: float = 0.05,
    seed: int = 99,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Create a synthetic Banking & Wire Transactions benchmark dataset."""
    rng = np.random.default_rng(seed)
    n_anom = max(1, int(round(n_rows * anomaly_rate)))
    anom_indices = set(rng.choice(n_rows, size=n_anom, replace=False).tolist())

    merchants = ["Grocery", "Utilities", "Travel", "Payroll", "Software", "Fuel"]
    countries = ["IN", "US", "UK", "SG", "DE"]
    base_dt = datetime.datetime(2025, 1, 1, 8, 0, 0)

    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        first = _FIRST_NAMES[int(rng.integers(0, len(_FIRST_NAMES)))]
        last = _LAST_NAMES[int(rng.integers(0, len(_LAST_NAMES)))]
        holder = f"{first} {last}"
        card = _make_luhn_card(rng, prefix="5425")
        iban = _make_iban(rng)
        email = f"{first.lower()}{i}@bankmail.net"
        ip_addr = (
            f"10.{int(rng.integers(0, 255))}."
            f"{int(rng.integers(0, 255))}.{int(rng.integers(1, 254))}"
        )
        merchant = merchants[int(rng.integers(0, len(merchants)))]
        country = countries[int(rng.integers(0, len(countries)))]
        tx_time = base_dt + datetime.timedelta(minutes=int(rng.integers(0, 500_000)))

        amount = round(float(np.clip(rng.normal(420, 190), 10, 1600)), 2)
        daily_tx_count = int(np.clip(rng.poisson(3) + 1, 1, 12))
        account_age_days = int(np.clip(rng.normal(950, 320), 30, 3000))
        velocity_score = round(float(np.clip(rng.normal(0.22, 0.08), 0.02, 0.55)), 3)

        if i in anom_indices:
            amount = round(float(rng.uniform(14000.0, 48000.0)), 2)
            daily_tx_count = int(rng.integers(32, 95))
            velocity_score = round(float(rng.uniform(0.84, 0.99)), 3)

        rows.append(
            {
                "tx_id": f"TXN-{900000 + i}",
                "timestamp": tx_time,
                "account_holder": holder,
                "email": email,
                "card_number": card,
                "iban": iban,
                "source_ip": ip_addr,
                "merchant_category": merchant,
                "country": country,
                "amount": amount,
                "daily_tx_count": daily_tx_count,
                "account_age_days": account_age_days,
                "velocity_score": velocity_score,
            }
        )

    df = pl.DataFrame(rows)
    ground_truth = {
        "dataset": "banking_transactions_benchmark",
        "rows": n_rows,
        "anomaly_indices": sorted(anom_indices),
        "anomaly_labels": [1 if i in anom_indices else 0 for i in range(n_rows)],
        "pii_columns": {
            "account_holder": "PERSON",
            "email": "EMAIL_ADDRESS",
            "card_number": "CREDIT_CARD",
            "iban": "IBAN",
            "source_ip": "IP_ADDRESS",
        },
        "expected_pii_counts": {
            "account_holder": n_rows,
            "email": n_rows,
            "card_number": n_rows,
            "iban": n_rows,
            "source_ip": n_rows,
        },
    }
    return df, ground_truth


def get_sample_datasets() -> dict[str, tuple[pl.DataFrame, dict[str, Any]]]:
    """Return all built-in benchmark datasets mapped by friendly label."""
    return {
        "Enterprise HR & Payroll (500 rows)": generate_hr_payroll_dataset(),
        "Retail Sales Transactions (800 rows)": generate_retail_sales_dataset(),
        "Banking & Wire Transactions (600 rows)": generate_banking_dataset(),
    }


def save_benchmark_datasets(output_dir: str | Path = "data") -> list[Path]:
    """Persist synthetic benchmark CSVs and ground truth metadata to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    generators = (
        ("hr_payroll_benchmark", generate_hr_payroll_dataset),
        ("retail_sales_benchmark", generate_retail_sales_dataset),
        ("banking_transactions_benchmark", generate_banking_dataset),
    )
    for stem, fn in generators:
        df, truth = fn()
        csv_path = out / f"{stem}.csv"
        gt_path = out / f"{stem}_ground_truth.json"
        df.write_csv(csv_path)
        gt_path.write_text(json.dumps(truth, indent=2), encoding="utf-8")
        saved.extend([csv_path, gt_path])
    return saved
