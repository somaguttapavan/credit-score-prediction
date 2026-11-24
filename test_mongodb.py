import os
from urllib.parse import quote_plus

from pymongo import MongoClient
from dotenv import load_dotenv

# Load .env from the current project directory
load_dotenv(override=True)

username = os.getenv("MONGODB_USERNAME")
password = os.getenv("MONGODB_PASSWORD")
cluster = os.getenv("MONGODB_CLUSTER")
database_name = os.getenv("MONGODB_DATABASE")

if not all([username, password, cluster, database_name]):
    raise ValueError(
        "Missing MongoDB settings. Check your .env file."
    )

# Encode credentials so special characters are handled safely
username = quote_plus(username)
password = quote_plus(password)

uri = (
    f"mongodb+srv://{username}:{password}@{cluster}/"
    "?retryWrites=true&w=majority"
)

client = None

try:
    client = MongoClient(uri, serverSelectionTimeoutMS=15000)

    # Verify the connection
    client.admin.command("ping")
    print("SUCCESS: Connected to MongoDB Atlas!")

    db = client[database_name]

    print(f"\nDatabase: {database_name}")
    print("Collections:")

    collections = db.list_collection_names()

    if collections:
        for collection in collections:
            print("-", collection)
    else:
        print("No collections found in this database.")

except Exception as error:
    print("MongoDB connection failed:", error)

finally:
    if client is not None:
        client.close()