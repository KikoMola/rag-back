from datetime import datetime

from pydantic import BaseModel


class TranscriptionListResponse(BaseModel):
    id: int
    filename: str
    size_bytes: int
    duration_seconds: float | None
    language: str | None
    status: str
    progress: int
    error_message: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class TranscriptionResponse(TranscriptionListResponse):
    markdown_content: str | None
