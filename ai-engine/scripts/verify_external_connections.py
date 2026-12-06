import asyncio
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR.parent))
load_dotenv(APP_DIR / ".env")

from app.providers.adzuna_provider import AdzunaJobProvider
from app.services.llm_provider import (
    LLMConfigurationError,
    get_llm_configuration,
)
from app.services.mongo_connection import (
    MongoConnectionError,
    create_mongo_client,
    get_mongo_uri,
    validate_mongo_connection,
)


async def verify_mongodb() -> str:
    if not get_mongo_uri():
        return "MongoDB: unconfigured"
    client = None
    try:
        client = create_mongo_client()
        await validate_mongo_connection(client)
        return "MongoDB: connected"
    except MongoConnectionError as exc:
        return "MongoDB: failed ({})".format(exc)
    finally:
        if client is not None:
            await client.close()


async def verify_llm() -> str:
    if not os.getenv("LLM_API_KEY", "").strip():
        return "LLM: unconfigured"
    try:
        configuration = get_llm_configuration()
    except LLMConfigurationError as exc:
        return "LLM: configuration error ({})".format(exc)

    url = "{}/models".format(configuration.base_url)
    try:
        async with httpx.AsyncClient(timeout=configuration.timeout_seconds) as client:
            response = await client.get(
                url,
                headers={
                    "Authorization": "Bearer {}".format(configuration.api_key),
                    "Accept": "application/json",
                },
            )
        if 200 <= response.status_code < 300:
            return "LLM: connected"
        return "LLM: failed (HTTP {})".format(response.status_code)
    except httpx.TimeoutException:
        return "LLM: failed (timeout)"
    except httpx.RequestError:
        return "LLM: failed (connection error)"


async def verify_adzuna() -> str:
    if (
        not os.getenv("ADZUNA_APP_ID", "").strip()
        or not os.getenv("ADZUNA_APP_KEY", "").strip()
    ):
        return "Adzuna: unconfigured"
    try:
        await AdzunaJobProvider().search_jobs(query="software")
        return "Adzuna: connected"
    except Exception as exc:
        return "Adzuna: failed ({})".format(
            exc.__class__.__name__,
        )


async def main() -> int:
    print(await verify_mongodb())
    print(await verify_llm())
    print(await verify_adzuna())
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
