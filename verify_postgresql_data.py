import os
import psycopg
from dotenv import load_dotenv

load_dotenv(override=True)

conn = psycopg.connect(
    host=os.getenv("POSTGRES_HOST"),
    port=os.getenv("POSTGRES_PORT", "5432"),
    dbname=os.getenv("POSTGRES_DB"),
    user=os.getenv("POSTGRES_USER"),
    password=os.getenv("POSTGRES_PASSWORD"),
    connect_timeout=10
)

try:
    with conn.cursor() as cur:

        # 1. Total records
        cur.execute("""
            SELECT COUNT(*)
            FROM credit_score_records;
        """)

        total_records = cur.fetchone()[0]

        print("Total records:", total_records)

        # 2. Credit score distribution
        cur.execute("""
            SELECT credit_score, COUNT(*)
            FROM credit_score_records
            GROUP BY credit_score
            ORDER BY COUNT(*) DESC;
        """)

        print("\nCredit Score Distribution:")

        for score, count in cur.fetchall():
            print(f"{score}: {count:,}")

        # 3. Average annual income
        cur.execute("""
            SELECT ROUND(AVG(annual_income)::numeric, 2)
            FROM credit_score_records;
        """)

        print("\nAverage Annual Income:", cur.fetchone()[0])

        # 4. Missing values in important columns
        cur.execute("""
            SELECT
                COUNT(*) FILTER (WHERE age IS NULL),
                COUNT(*) FILTER (WHERE annual_income IS NULL),
                COUNT(*) FILTER (WHERE credit_mix IS NULL),
                COUNT(*) FILTER (WHERE monthly_inhand_salary IS NULL)
            FROM credit_score_records;
        """)

        missing = cur.fetchone()

        print("\nMissing Value Counts:")
        print("Age:", missing[0])
        print("Annual Income:", missing[1])
        print("Credit Mix:", missing[2])
        print("Monthly Inhand Salary:", missing[3])

finally:
    conn.close()