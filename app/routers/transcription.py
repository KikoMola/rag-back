import logging
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.config import settings
from app.database import get_session
from app.models.transcription import Transcription
from app.schemas.transcription import TranscriptionListResponse, TranscriptionResponse
from app.services.transcription_service import ALLOWED_EXTENSIONS, run_job

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("", response_model=TranscriptionListResponse, status_code=201)
async def create_transcription(
    request: Request,
    background_tasks: BackgroundTasks,
    filename: str = Query(min_length=1, max_length=500),
    session: AsyncSession = Depends(get_session),
):
    """Sube un vídeo o audio y lanza la transcripción en background.

    El archivo va tal cual en el cuerpo de la petición, no como multipart: así se
    escribe una sola vez en disco, algo que se nota con vídeos de varios GB.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Formato no soportado. Permitidos: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    settings.transcription_uploads_dir.mkdir(parents=True, exist_ok=True)
    expected = request.headers.get("content-length", "")
    if expected.isdigit() and int(expected) > shutil.disk_usage(settings.transcription_uploads_dir).free:
        raise HTTPException(status_code=507, detail="No hay espacio suficiente en disco.")

    dest = settings.transcription_uploads_dir / f"{uuid.uuid4().hex}{suffix}"
    try:
        size = 0
        with dest.open("wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
                size += len(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="El archivo está vacío.")

        item = Transcription(filename=filename, filepath=str(dest), size_bytes=size, status="pending", progress=0)
        session.add(item)
        await session.commit()
        await session.refresh(item)
    except BaseException:  # incluye la cancelación de la subida
        dest.unlink(missing_ok=True)
        raise

    background_tasks.add_task(run_job, item.id, filename, dest)
    return item


@router.get("", response_model=list[TranscriptionListResponse])
async def list_transcriptions(session: AsyncSession = Depends(get_session)):
    """Lista las transcripciones, de la más reciente a la más antigua."""
    result = await session.execute(
        select(Transcription)
        .options(defer(Transcription.markdown_content))
        .order_by(Transcription.created_at.desc(), Transcription.id.desc())
    )
    return result.scalars().all()


@router.get("/{transcription_id}", response_model=TranscriptionResponse)
async def get_transcription(transcription_id: int, session: AsyncSession = Depends(get_session)):
    """Devuelve la transcripción con su Markdown (cuando status=done)."""
    item = await session.get(Transcription, transcription_id)
    if not item:
        raise HTTPException(status_code=404, detail="Transcripción no encontrada")
    return item


@router.delete("/{transcription_id}", status_code=204)
async def delete_transcription(transcription_id: int, session: AsyncSession = Depends(get_session)):
    """Elimina la transcripción. Si está en marcha, se cancela al acabar el tramo actual."""
    item = await session.get(Transcription, transcription_id)
    if not item:
        raise HTTPException(status_code=404, detail="Transcripción no encontrada")
    # La copia subida la borra siempre el propio trabajo
    await session.delete(item)
    await session.commit()
