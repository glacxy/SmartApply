import os
from typing import Any

from pymongo import AsyncMongoClient
from pymongo.errors import PyMongoError


class MongoConnectionError(RuntimeError):
    pass


def get_mongo_uri() -> str:
    # MONGODB_URI is canonical; MONGO_URI is retained for backward compatibility.
    if "MONGODB_URI" in os.environ:
        return os.getenv("MONGODB_URI", "").strip()
    return os.getenv("MONGO_URI", "").strip()


def get_mongo_database_name() -> str:
    return os.getenv("MONGODB_DATABASE", "smartapply").strip() or "smartapply"


def create_mongo_client(
    mongo_uri: str | None = None,
) -> AsyncMongoClient:
    uri = mongo_uri if mongo_uri is not None else get_mongo_uri()
    if not uri:
        raise MongoConnectionError(
            "MongoDB is not configured. Set MONGODB_URI."
        )
    if not uri.startswith(("mongodb://", "mongodb+srv://")):
        raise MongoConnectionError(
            "MONGODB_URI must use the mongodb:// or mongodb+srv:// scheme."
        )
    return AsyncMongoClient(uri, serverSelectionTimeoutMS=5000)


async def validate_mongo_connection(client: Any) -> None:
    try:
        await client.admin.command("ping")
    except (PyMongoError, OSError, TimeoutError) as exc:
        raise MongoConnectionError(
            "MongoDB is unavailable. Check MONGODB_URI and network access."
        ) from exc
