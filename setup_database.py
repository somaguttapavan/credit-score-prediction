import os
import psycopg
from dotenv import load_dotenv

load_dotenv(override=True)

try:
    conn = psycopg.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD")
    )

    with conn.cursor() as cur:

        # Table 1: Customer credit information
        cur.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                customer_id VARCHAR(100) PRIMARY KEY,
                age INTEGER,
                annual_income NUMERIC(15, 2),
                monthly_inhand_salary NUMERIC(15, 2),
                num_bank_accounts INTEGER,
                num_credit_cards INTEGER,
                interest_rate NUMERIC(10, 2),
                num_of_loans INTEGER,
                outstanding_debt NUMERIC(15, 2),
                credit_utilization_ratio NUMERIC(10, 2),
                credit_history_age VARCHAR(100),
                payment_of_min_amount VARCHAR(50),
                credit_mix VARCHAR(50),
                payment_behaviour VARCHAR(100),
                monthly_balance NUMERIC(15, 2),
                credit_score VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # Table 2: Credit score prediction history
        cur.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                customer_id VARCHAR(100),
                predicted_credit_score VARCHAR(50),
                actual_credit_score VARCHAR(50),
                model_name VARCHAR(100),
                prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # Table 3: Model performance metrics
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_metrics (
                metric_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                model_name VARCHAR(100) NOT NULL,
                accuracy NUMERIC(8, 5),
                precision_score NUMERIC(8, 5),
                recall_score NUMERIC(8, 5),
                f1_score NUMERIC(8, 5),
                recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

    conn.commit()
    print("SUCCESS: PostgreSQL tables created!")

    with conn.cursor() as cur:
        cur.execute("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_type = 'BASE TABLE'
            ORDER BY table_name;
        """)

        print("\nTables in ai_ml_analytics:")
        for row in cur.fetchall():
            print("-", row[0])

    conn.close()

except Exception as e:
    print("Database setup failed:", e)