import os
from urllib.parse import quote_plus

from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

username = os.getenv("MONGODB_USERNAME")
password = os.getenv("MONGODB_PASSWORD")
cluster = os.getenv("MONGODB_CLUSTER")
database_name = os.getenv("MONGODB_DATABASE")

if not all([username, password, cluster, database_name]):
    raise ValueError(
        "Check MONGODB_USERNAME, MONGODB_PASSWORD, "
        "MONGODB_CLUSTER, and MONGODB_DATABASE in .env"
    )

# Encode username and password safely for the URI.
encoded_username = quote_plus(username)
encoded_password = quote_plus(password)

uri = (
    f"mongodb+srv://{encoded_username}:{encoded_password}"
    f"@{cluster}/?retryWrites=true&w=majority"
)

client = None

try:
    client = MongoClient(uri, serverSelectionTimeoutMS=10000)

    # Test the connection.
    client.admin.command("ping")
    print("SUCCESS: Connected to MongoDB Atlas!")

    db = client[database_name]

    print("\nCollections in database:")
    collections = db.list_collection_names()

    if collections:
        for name in collections:
            print("-", name)
    else:
        print("No collections found in this database.")

except Exception as error:
    print("MongoDB connection failed:", error)

finally:
    if client is not None:
        client.close()