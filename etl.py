"""
ETL Pipeline for Customer Order Data
=====================================
Usage:
    python etl.py load data/orders.csv
    python etl.py show-stats
"""

import sys
import sqlite3
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────────
DB_PATH = Path("orders.db")
TABLE_NAME = "orders"

EUR_TO_USD = 1.1  # fixed exchange rate: 1 EUR = 1.1 USD

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ── Date normalisation ─────────────────────────────────────────────────────────
_DATE_FORMATS = [
    "%Y-%m-%d",   # ISO 8601         2024-09-07
    "%Y/%m/%d",   # slash ISO         2024/05/25
    "%m/%d/%Y",   # US               01/15/2024   (not in sample but spec'd)
    "%d-%m-%Y",   # day-first dash   02-06-2024
    "%d/%m/%Y",   # day-first slash  02/06/2024
]


def _parse_date(raw: str) -> Optional[str]:
    """Try multiple formats and return ISO 8601 string, or None on failure."""
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


# ── Extract ────────────────────────────────────────────────────────────────────

def extract(csv_path: str) -> pd.DataFrame:
    log.info("Extracting from %s", csv_path)
    df = pd.read_csv(csv_path, dtype=str)
    log.info("Loaded %d raw rows", len(df))
    return df


# ── Transform ──────────────────────────────────────────────────────────────────

def transform(df: pd.DataFrame) -> pd.DataFrame:
    original_count = len(df)

    # 1. Drop rows missing order_id or customer_id
    df = df.dropna(subset=["order_id", "customer_id"])
    df = df[df["order_id"].str.strip() != ""]
    df = df[df["customer_id"].str.strip() != ""]
    log.info("After dropping missing IDs: %d rows (dropped %d)",
             len(df), original_count - len(df))

    # 2. Normalise dates
    df["order_date"] = df["order_date"].apply(_parse_date)
    bad_dates = df["order_date"].isna().sum()
    if bad_dates:
        log.warning("Dropped %d rows with unparseable dates", bad_dates)
        df = df.dropna(subset=["order_date"])

    # 3. Clean amounts
    #    - Replace N/A strings / empty strings with NaN, then coerce to float
    df["amount"] = (
        df["amount"]
        .replace({"N/A": None, "": None})
        .pipe(pd.to_numeric, errors="coerce")
    )
    df["amount"] = df["amount"].fillna(0.0)

    # 4. Clean currency — default missing to USD
    df["currency"] = df["currency"].fillna("USD").str.strip().str.upper()
    df.loc[df["currency"] == "", "currency"] = "USD"

    # 5. Convert amounts to USD
    df["amount_usd"] = df.apply(
        lambda row: row["amount"] * EUR_TO_USD if row["currency"] == "EUR" else row["amount"],
        axis=1,
    )
    df["amount_usd"] = df["amount_usd"].round(4)

    # 6. Strip whitespace from IDs
    df["order_id"] = df["order_id"].str.strip()
    df["customer_id"] = df["customer_id"].str.strip()

    log.info("Transform complete: %d clean rows", len(df))
    return df[["order_id", "customer_id", "order_date", "amount", "currency", "amount_usd"]]


# ── Load ───────────────────────────────────────────────────────────────────────

def load(df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    log.info("Loading %d rows into %s (table: %s)", len(df), db_path, TABLE_NAME)
    with sqlite3.connect(db_path) as conn:
        # Recreate table so ETL is idempotent
        conn.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
        df.to_sql(TABLE_NAME, conn, index=False, if_exists="replace")
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_customer_id ON {TABLE_NAME}(customer_id)"
        )
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_order_date ON {TABLE_NAME}(order_date)"
        )
        conn.commit()
    log.info("Load complete.")


# ── Stats ──────────────────────────────────────────────────────────────────────

def show_stats(db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(f"SELECT COUNT(*), SUM(amount_usd), AVG(amount_usd) FROM {TABLE_NAME}")
        count, total, avg = cur.fetchone()
    print(f"Total orders : {count}")
    print(f"Total revenue: ${total:,.2f} USD")
    print(f"Avg order    : ${avg:,.2f} USD")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1].lower()

    if cmd == "load":
        if len(sys.argv) < 3:
            print("Usage: python etl.py load <csv_path>")
            sys.exit(1)
        csv_path = sys.argv[2]
        df_raw = extract(csv_path)
        df_clean = transform(df_raw)
        load(df_clean)

    elif cmd == "show-stats":
        show_stats()

    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
