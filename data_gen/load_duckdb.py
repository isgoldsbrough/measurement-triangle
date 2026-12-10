"""Load the generated CSVs into a local DuckDB file as raw tables.

Everything is loaded as text on purpose: casting types is the job of the dbt
staging models.

Run:  uv run python data_gen/load_duckdb.py
"""

from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
TABLES = ["touchpoints", "conversions", "app_installs", "daily_spend", "geo_test"]


def main() -> None:
    con = duckdb.connect(str(ROOT / "warehouse.duckdb"))
    con.execute("create schema if not exists raw")
    for table in TABLES:
        csv = ROOT / "data" / "raw" / f"{table}.csv"
        con.execute(
            f"create or replace table raw.{table} as select * from read_csv('{csv}', all_varchar = true, header = true)"
        )
        rows = con.execute(f"select count(*) from raw.{table}").fetchone()[0]
        print(f"raw.{table}: {rows:,} rows")
    con.close()


if __name__ == "__main__":
    main()
