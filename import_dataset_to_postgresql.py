import os
import pandas as pd
import psycopg
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = "data/cleaned/credit_score_cleaned.csv"
TABLE_NAME = "credit_score_records"

load_dotenv(override=True)

# Read PostgreSQL configuration using the existing .env names
DB_HOST = os.getenv("POSTGRES_HOST")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB")
DB_USER = os.getenv("POSTGRES_USER")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")

if not all([DB_HOST, DB_NAME, DB_USER, DB_PASSWORD]):
    raise ValueError(
        "PostgreSQL configuration is incomplete. "
        "Check the POSTGRES_HOST, POSTGRES_DB, "
        "POSTGRES_USER, and POSTGRES_PASSWORD variables "
        "in your existing .env file."
    )

if not DB_PASSWORD:
    raise ValueError(
        "Database password not found. "
        "Check your existing .env configuration."
    )

# --------------------------------------------------
# 2. Load the cleaned dataset
# --------------------------------------------------

print("Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset shape:", df.shape)

# --------------------------------------------------
# 3. Prepare column names and data
# --------------------------------------------------

# Convert column names to lowercase PostgreSQL-friendly names
df.columns = [column.lower() for column in df.columns]

# Exclude personal identifiers if they are ever added
# to the source dataset.
sensitive_columns = ["name", "ssn", "id", "customer_id"]
df = df.drop(
    columns=[c for c in sensitive_columns if c in df.columns]
)

# Replace pandas missing values with Python None for SQL NULL.
# PostgreSQL will store missing values as NULL.
df = df.astype(object).where(pd.notna(df), None)

# --------------------------------------------------
# 4. Define the PostgreSQL table
# --------------------------------------------------

create_table_sql = """
CREATE TABLE IF NOT EXISTS credit_score_records (
    record_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    month VARCHAR(20),
    age DOUBLE PRECISION,
    occupation VARCHAR(100),
    annual_income DOUBLE PRECISION,
    monthly_inhand_salary DOUBLE PRECISION,
    num_bank_accounts DOUBLE PRECISION,
    num_credit_card DOUBLE PRECISION,
    interest_rate DOUBLE PRECISION,
    num_of_loan DOUBLE PRECISION,
    type_of_loan TEXT,
    delay_from_due_date INTEGER,
    num_of_delayed_payment DOUBLE PRECISION,
    changed_credit_limit DOUBLE PRECISION,
    num_credit_inquiries DOUBLE PRECISION,
    credit_mix VARCHAR(50),
    outstanding_debt DOUBLE PRECISION,
    credit_utilization_ratio DOUBLE PRECISION,
    credit_history_age VARCHAR(100),
    payment_of_min_amount VARCHAR(50),
    total_emi_per_month DOUBLE PRECISION,
    amount_invested_monthly DOUBLE PRECISION,
    payment_behaviour VARCHAR(100),
    monthly_balance DOUBLE PRECISION,
    credit_score VARCHAR(50)
);
"""

# --------------------------------------------------
# 5. Insert data into PostgreSQL
# --------------------------------------------------

columns = list(df.columns)

column_sql = ", ".join(f'"{column}"' for column in columns)
placeholders = ", ".join(["%s"] * len(columns))

insert_sql = f"""
INSERT INTO {TABLE_NAME} ({column_sql})
VALUES ({placeholders})
"""

# Build tuples in the exact same order as the SQL columns
records = [
    tuple(row)
    for row in df.itertuples(index=False, name=None)
]

print("Connecting to PostgreSQL...")

connection_string = (
    f"host={DB_HOST} "
    f"port={DB_PORT} "
    f"dbname={DB_NAME} "
    f"user={DB_USER} "
    f"password={DB_PASSWORD}"
)

with psycopg.connect(connection_string) as conn:
    with conn.cursor() as cur:

        # Create the table if it does not already exist.
        cur.execute(create_table_sql)

        # Avoid accidentally importing the same dataset twice.
        cur.execute(
            "SELECT COUNT(*) FROM credit_score_records"
        )
        existing_count = cur.fetchone()[0]

        if existing_count > 0:
            print(
                f"\nImport cancelled: the table already contains "
                f"{existing_count:,} records."
            )
            print(
                "No rows were inserted. Inspect the existing table "
                "before deciding how to proceed."
            )

        else:
            print("Importing records...")

            batch_size = 2000

            for start in range(0, len(records), batch_size):
                batch = records[start:start + batch_size]

                cur.executemany(insert_sql, batch)

                completed = min(
                    start + batch_size,
                    len(records)
                )

                print(
                    f"Inserted {completed:,} "
                    f"of {len(records):,} records"
                )

            cur.execute(
                "SELECT COUNT(*) FROM credit_score_records"
            )
            imported_count = cur.fetchone()[0]

            print("\nImport completed.")
            print("Expected records:", len(df))
            print("Imported records:", imported_count)

            if imported_count == len(df):
                print("SUCCESS: Record counts match!")
            else:
                print("WARNING: Record counts do not match.")

print("\nPostgreSQL import script finished.")