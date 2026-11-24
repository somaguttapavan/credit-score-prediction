import os
from pprint import pprint

from pymongo import MongoClient
from dotenv import load_dotenv
from bson import ObjectId

load_dotenv(override=True)

username = os.getenv("MONGODB_USERNAME")
password = os.getenv("MONGODB_PASSWORD")
cluster = os.getenv("MONGODB_CLUSTER")
database_name = os.getenv("MONGODB_DATABASE")

if not all([username, password, cluster, database_name]):
    raise ValueError("Missing MongoDB settings in .env")

from urllib.parse import quote_plus

uri = (
    f"mongodb+srv://{quote_plus(username)}:{quote_plus(password)}"
    f"@{cluster}/?retryWrites=true&w=majority"
)

client = MongoClient(uri, serverSelectionTimeoutMS=15000)
db = client[database_name]

try:
    for collection_name in [
        "customers",
        "prediction_history",
        "app_metadata",
    ]:
        collection = db[collection_name]

        print("\n" + "=" * 60)
        print(f"COLLECTION: {collection_name}")
        print("Total documents:", collection.count_documents({}))

        document = collection.find_one()

        if document:
            # Make ObjectId readable in the inspection output.
            document["_id"] = str(document["_id"])
            print("Sample document:")
            pprint(document, sort_dicts=False)
        else:
            print("No documents found.")

finally:
    client.close()