from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import embeddings, jobs, matching, rag, resume
from app.services.mongo_connection import get_mongo_uri
from app.services.mongo_persistence_service import PersistenceError
from app.services.runtime_resources import (
    close_runtime_resources,
    get_persistence_service,
)

load_dotenv(Path(__file__).resolve().parent / ".env")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    if get_mongo_uri():
        try:
            await get_persistence_service().validate_connection()
            logger.info("MongoDB connection validated.")
        except PersistenceError as exc:
            logger.warning("MongoDB startup validation failed: %s", exc)
    try:
        yield
    finally:
        await close_runtime_resources()

app = FastAPI(
    title="SmartApply AI",
    description="AI-powered Job Application Platform",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "SMARTAPPLY_CORS_ORIGINS",
        "http://localhost:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    resume.router,
    prefix="/api/resume",
    tags=["Resume"]
)

app.include_router(
    jobs.router,
    prefix="/api/jobs",
    tags=["Jobs"]
)

app.include_router(
    embeddings.router,
    prefix="/api/embeddings",
    tags=["Embeddings"]
)

app.include_router(
    rag.router,
    prefix="/api/rag",
    tags=["RAG"]
)

app.include_router(
    matching.router,
    prefix="/api/matching",
    tags=["Matching"]
)

@app.get("/")
def home():
    return {
        "message": "Welcome to SmartApply AI"
    }

@app.get("/health")
def health():
    return {
        "status": "running"
    }