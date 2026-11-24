import os
import psycopg
from dotenv import load_dotenv

# Load settings from the .env file
load_dotenv()

try:
    with psycopg.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    ) as conn:

        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS connection_test (
                    id SERIAL PRIMARY KEY,
                    message VARCHAR(100),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            cur.execute(
                """
                INSERT INTO connection_test (message)
                VALUES (%s)
                RETURNING id, message, created_at;
                """,
                ("PostgreSQL connected successfully",),
            )

            print("Inserted record:", cur.fetchone())

    print("SUCCESS: Connected to PostgreSQL!")

except Exception as error:
    print("Connection failed:", error)