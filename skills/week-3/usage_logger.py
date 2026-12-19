import os
import time
from datetime import datetime, timezone

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError

# Automatically load .env from the script's directory
base_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(base_dir, ".env"), override=True)


class UsageLogger:

    def __init__(self):
        self.client = None
        self.collection = None

        mongo_uri = os.getenv("MONGODB_URI")
        if not mongo_uri:
            print("Warning: MONGODB_URI not found in .env; continuing without MongoDB logging.")
            return

        client = MongoClient(
            mongo_uri,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            socketTimeoutMS=10000,
            retryWrites=True
        )

        try:
            # Check that MongoDB is reachable; degrade gracefully if local server is offline
            client.admin.command("ping")
        except PyMongoError as error:
            client.close()
            print(f"Warning: MongoDB unavailable ({error}); continuing without DB logging.")
            return

        self.client = client
        db = self.client["llm_monitoring"]
        self.collection = db["api_usage"]

    def log_call(self, record):
        if self.collection is None:
            return False

        # Work on a copy so the caller's dictionary is not changed
        document = dict(record)
        document["timestamp"] = datetime.now(timezone.utc)

        for attempt in range(3):
            try:
                self.collection.insert_one(document)
                print("Usage details saved to MongoDB.")
                return True

            except PyMongoError as error:
                print(f"MongoDB write attempt {attempt + 1} failed: {error}")
                if attempt < 2:
                    time.sleep(2 ** attempt)

        print("Warning: usage record could not be saved.")
        return False

    def close(self):
        if self.client is not None:
            self.client.close()
