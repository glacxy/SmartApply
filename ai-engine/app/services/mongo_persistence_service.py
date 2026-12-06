import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

from pymongo.errors import PyMongoError

from app.models.job import Job
from app.models.matching import MatchAnalysisResponse
from app.models.persistence import (
    JobRecordResponse,
    MatchAnalysisHistoryItem,
    RAGIndexStatus,
    ResumeRecordResponse,
    SavedJobResponse,
)
from app.models.resume import ResumeData
from app.services.mongo_connection import (
    create_mongo_client,
    get_mongo_database_name,
    get_mongo_uri,
)


class PersistenceError(RuntimeError):
    pass


class PersistenceConfigurationError(PersistenceError):
    pass


class PersistenceUnavailableError(PersistenceError):
    pass


class PersistenceRecordNotFound(PersistenceError):
    pass


class PersistenceIntegrityError(PersistenceError):
    pass


class MongoPersistenceService:
    """Mongo-backed persistence boundary; no in-memory fallback is used."""

    def __init__(
        self,
        mongo_uri: str | None = None,
        database_name: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.mongo_uri = (
            mongo_uri
            if mongo_uri is not None
            else get_mongo_uri()
        )
        self.database_name = (
            database_name
            if database_name is not None
            else get_mongo_database_name()
        )
        self._client = client
        self._database: Any | None = (
            client[self.database_name] if client is not None else None
        )
        self._indexes_ready = False

    async def validate_connection(self) -> None:
        try:
            await self._get_database()
            if self._client is None:
                raise PersistenceUnavailableError(
                    "MongoDB connection is unavailable."
                )
            await self._client.admin.command("ping")
        except PersistenceError:
            raise
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "MongoDB is unavailable. Check its URI and connectivity."
            ) from exc

    async def _get_database(self) -> Any:
        if self._client is None:
            if not self.mongo_uri:
                raise PersistenceConfigurationError(
                    "MongoDB persistence is not configured. Set MONGODB_URI."
                )
            self._client = create_mongo_client(self.mongo_uri)
        if self._database is None:
            self._database = self._client[self.database_name]
        if not self._indexes_ready:
            try:
                await self._database["resumes"].create_index(
                    "candidate_id",
                    unique=True,
                )
                await self._database["jobs"].create_index("job_id", unique=True)
                await self._database["saved_jobs"].create_index(
                    [("candidate_id", 1), ("saved_at", -1)]
                )
                await self._database["match_analyses"].create_index(
                    [("candidate_id", 1), ("analyzed_at", -1)]
                )
            except (PyMongoError, OSError, TimeoutError) as exc:
                raise PersistenceUnavailableError(
                    "MongoDB is unavailable. Check its URI and connectivity."
                ) from exc
            self._indexes_ready = True
        return self._database

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    async def _find_one(
        self,
        collection_name: str,
        query: dict[str, Any],
    ) -> dict[str, Any] | None:
        database = await self._get_database()
        try:
            return await database[collection_name].find_one(query)
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "MongoDB is unavailable. Check its URI and connectivity."
            ) from exc

    async def save_resume(
        self,
        candidate_id: str,
        filename: str,
        resume: ResumeData,
        extracted_text: str = "",
    ) -> ResumeRecordResponse:
        database = await self._get_database()
        now = self._now()
        document = {
            "_id": candidate_id,
            "candidate_id": candidate_id,
            "filename": filename,
            "extracted_text": extracted_text,
            "resume": resume.model_dump(mode="json"),
            "uploaded_at": now,
            "rag_status": "pending",
        }
        try:
            await database["resumes"].replace_one(
                {"_id": candidate_id},
                document,
                upsert=True,
            )
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "The resume could not be saved to MongoDB."
            ) from exc
        return ResumeRecordResponse.model_validate(document)

    async def find_resume(self, candidate_id: str) -> ResumeRecordResponse | None:
        document = await self._find_one("resumes", {"candidate_id": candidate_id})
        if document is None:
            return None
        return ResumeRecordResponse.model_validate(document)

    async def find_resume_data(self, candidate_id: str) -> ResumeData | None:
        record = await self.find_resume(candidate_id)
        return record.resume if record is not None else None

    async def upsert_job(self, job: Job) -> JobRecordResponse:
        database = await self._get_database()
        now = self._now()
        values = job.model_dump(mode="json")
        try:
            await database["jobs"].update_one(
                {"_id": job.job_id},
                {
                    "$set": {
                        "job_id": job.job_id,
                        "job": values,
                        "updated_at": now,
                        "rag_status": "pending",
                        "indexed_chunks": 0,
                    },
                    "$setOnInsert": {"created_at": now},
                },
                upsert=True,
            )
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "The job could not be saved to MongoDB."
            ) from exc
        record = await self.get_job(job.job_id)
        if record is None:
            raise PersistenceIntegrityError(
                "The saved job could not be read back from MongoDB."
            )
        return record

    async def get_job(self, job_id: str) -> JobRecordResponse | None:
        document = await self._find_one("jobs", {"job_id": job_id})
        if document is None:
            return None
        return JobRecordResponse.model_validate(document)

    async def find_job_data(self, job_id: str) -> Job | None:
        record = await self.get_job(job_id)
        return record.job if record is not None else None

    async def set_job_rag_status(
        self,
        job_id: str,
        status: RAGIndexStatus,
        indexed_chunks: int = 0,
    ) -> None:
        database = await self._get_database()
        try:
            result = await database["jobs"].update_one(
                {"job_id": job_id},
                {
                    "$set": {
                        "rag_status": status,
                        "indexed_chunks": indexed_chunks,
                        "updated_at": self._now(),
                    }
                },
            )
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "The job indexing status could not be saved."
            ) from exc
        if not result.matched_count:
            raise PersistenceRecordNotFound("Job was not found.")

    async def _set_rag_status(
        self,
        collection_name: str,
        identifier_field: str,
        identifier: str,
        status: RAGIndexStatus,
    ) -> None:
        database = await self._get_database()
        try:
            result = await database[collection_name].update_one(
                {identifier_field: identifier},
                {"$set": {"rag_status": status}},
            )
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "The document indexing status could not be saved."
            ) from exc
        if not result.matched_count:
            raise PersistenceRecordNotFound("Document record was not found.")

    async def set_resume_rag_status(
        self,
        candidate_id: str,
        status: RAGIndexStatus,
    ) -> None:
        await self._set_rag_status(
            "resumes",
            "candidate_id",
            candidate_id,
            status,
        )

    async def save_job_for_candidate(
        self,
        candidate_id: str,
        job_id: str,
    ) -> SavedJobResponse:
        if await self.find_resume(candidate_id) is None:
            raise PersistenceRecordNotFound("Candidate was not found.")
        job_record = await self.get_job(job_id)
        if job_record is None:
            raise PersistenceRecordNotFound("Job was not found.")
        database = await self._get_database()
        now = self._now()
        saved_id = hashlib.sha256(
            "{}\0{}".format(candidate_id, job_id).encode("utf-8")
        ).hexdigest()
        try:
            await database["saved_jobs"].update_one(
                {"_id": saved_id},
                {
                    "$set": {"candidate_id": candidate_id, "job_id": job_id},
                    "$setOnInsert": {"saved_at": now},
                },
                upsert=True,
            )
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "The job could not be added to saved jobs."
            ) from exc
        return SavedJobResponse(
            candidate_id=candidate_id,
            job_id=job_id,
            saved_at=now,
            job=job_record.job,
            rag_status=job_record.rag_status,
        )

    async def list_saved_jobs(self, candidate_id: str) -> list[SavedJobResponse]:
        database = await self._get_database()
        try:
            cursor = database["saved_jobs"].find(
                {"candidate_id": candidate_id}
            ).sort("saved_at", -1)
            saved_documents = [document async for document in cursor]
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "Saved jobs could not be loaded from MongoDB."
            ) from exc
        saved_jobs: list[SavedJobResponse] = []
        for saved in saved_documents:
            job_record = await self.get_job(saved["job_id"])
            if job_record is None:
                raise PersistenceIntegrityError(
                    "A saved job references a job record that no longer exists."
                )
            saved_jobs.append(
                SavedJobResponse(
                    candidate_id=candidate_id,
                    job_id=saved["job_id"],
                    saved_at=saved["saved_at"],
                    job=job_record.job,
                    rag_status=job_record.rag_status,
                )
            )
        return saved_jobs

    async def remove_saved_job(self, candidate_id: str, job_id: str) -> bool:
        database = await self._get_database()
        saved_id = hashlib.sha256(
            "{}\0{}".format(candidate_id, job_id).encode("utf-8")
        ).hexdigest()
        try:
            result = await database["saved_jobs"].delete_one({"_id": saved_id})
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "The saved job could not be removed."
            ) from exc
        return bool(result.deleted_count)

    async def save_analysis(
        self,
        analysis: MatchAnalysisResponse,
    ) -> MatchAnalysisHistoryItem:
        database = await self._get_database()
        analysis_id = uuid.uuid4().hex
        analyzed_at = self._now()
        document = {
            "_id": analysis_id,
            "analysis_id": analysis_id,
            "candidate_id": analysis.candidate_id,
            "analyzed_at": analyzed_at,
            "analysis": analysis.model_dump(mode="json"),
        }
        try:
            await database["match_analyses"].insert_one(document)
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "The match analysis could not be saved."
            ) from exc
        return MatchAnalysisHistoryItem.model_validate(document)

    async def list_analysis_history(
        self,
        candidate_id: str,
        limit: int = 50,
    ) -> list[MatchAnalysisHistoryItem]:
        database = await self._get_database()
        try:
            cursor = (
                database["match_analyses"]
                .find({"candidate_id": candidate_id})
                .sort("analyzed_at", -1)
                .limit(limit)
            )
            documents = [document async for document in cursor]
        except (PyMongoError, OSError, TimeoutError) as exc:
            raise PersistenceUnavailableError(
                "Match history could not be loaded from MongoDB."
            ) from exc
        return [
            MatchAnalysisHistoryItem.model_validate(document)
            for document in documents
        ]

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
            self._database = None
            self._indexes_ready = False
