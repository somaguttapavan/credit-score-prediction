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
        password=os.getenv("POSTGRES_PASSWORD"),
        connect_timeout=10
    )

    print("SUCCESS: Connected to PostgreSQL!")

    with conn.cursor() as cur:
        cur.execute("SELECT current_database(), current_user;")
        result = cur.fetchone()

        print("Database:", result[0])
        print("User:", result[1])

    conn.close()

except Exception as e:
    print("PostgreSQL connection failed:", e)