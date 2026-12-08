"""Load the cleaned dataset (and optionally the risk report) into MySQL.

Connection settings come from environment variables (see .env.example):
    MYSQL_HOST MYSQL_PORT MYSQL_USER MYSQL_PASSWORD MYSQL_DB

    python -m churn.db            # creates the database/tables and loads data
"""
import os

import pandas as pd

from . import config as C


def _url(with_db: bool = True) -> str:
    user = os.getenv("MYSQL_USER", "root")
    pwd = os.getenv("MYSQL_PASSWORD", "")
    host = os.getenv("MYSQL_HOST", "localhost")
    port = os.getenv("MYSQL_PORT", "3306")
    db = os.getenv("MYSQL_DB", "fintech_churn")
    return f"mysql+pymysql://{user}:{pwd}@{host}:{port}/" + (db if with_db else "")


def load_to_mysql(chunksize: int = 10_000) -> bool:
    from sqlalchemy import create_engine, text

    db = os.getenv("MYSQL_DB", "fintech_churn")
    try:
        with create_engine(_url(False)).begin() as conn:
            conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{db}`"))
        engine = create_engine(_url())
        schema = (C.ROOT / "sql" / "schema.sql").read_text()
        with engine.begin() as conn:
            for stmt in [s.strip() for s in schema.split(";") if s.strip()]:
                conn.execute(text(stmt))
        clean = pd.read_csv(C.CLEAN_PATH)
        clean.to_sql("customers_clean", engine, if_exists="append", index=False,
                     chunksize=chunksize, method="multi")
        if C.RISK_REPORT_PATH.exists():
            risk = pd.read_csv(C.RISK_REPORT_PATH)
            cols = [r[0] for r in engine.connect().execute(text("SHOW COLUMNS FROM churn_risk_report"))]
            risk[[c for c in cols if c in risk.columns]].to_sql(
                "churn_risk_report", engine, if_exists="append", index=False,
                chunksize=chunksize, method="multi")
        print(f"Loaded {len(clean):,} rows into MySQL database '{db}'.")
        return True
    except Exception as exc:  # keep the pipeline running without a MySQL server
        print(f"[warn] MySQL load skipped: {exc.__class__.__name__}: {str(exc)[:200]}")
        print("       Set MYSQL_* environment variables and run `python -m churn.db` later.")
        return False


if __name__ == "__main__":
    load_to_mysql()
