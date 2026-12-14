"""Transcripción de vídeo y audio a Markdown con faster-whisper, en CPU.

El audio se decodifica y transcribe por tramos: la memoria usada no depende de
la duración del archivo, así que admite vídeos de varios GB.
"""

import asyncio
import logging
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from sqlalchemy import update

from app.config import settings
from app.database import async_session
from app.models.transcription import Transcription

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".ts",
    ".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac",
}

SAMPLE_RATE = 16_000
_CHUNK_SECONDS = 300
_CUT_SEARCH_SECONDS = 20  # el corte se busca en el silencio más claro del final del tramo
_BATCH_SIZE = 4
_PARAGRAPH_GAP = 2.0
_PARAGRAPH_CHARS = 600


@dataclass
class Segment:
    start: float
    end: float
    text: str


_model = None
_model_lock = threading.Lock()
_job_lock = asyncio.Lock()


def _get_model():
    """Carga el modelo la primera vez (se descarga de Hugging Face si falta)."""
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import BatchedInferencePipeline, WhisperModel

            _model = BatchedInferencePipeline(
                WhisperModel(
                    settings.transcription_model,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=settings.transcription_threads,
                    download_root=str(settings.transcription_models_dir),
                )
            )
        return _model


def probe_duration(path: Path) -> float | None:
    """Duración en segundos. Lanza ValueError si el archivo no tiene audio."""
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("El archivo no tiene pista de audio.")
        return container.duration / av.time_base if container.duration else None


def _quietest_cut(audio: np.ndarray) -> int:
    """Muestra en la que cortar: la ventana de 0,3 s con menos energía del final."""
    window = int(0.3 * SAMPLE_RATE)
    tail_start = max(0, len(audio) - _CUT_SEARCH_SECONDS * SAMPLE_RATE)
    count = (len(audio) - tail_start) // window
    if count == 0:
        return len(audio)
    energy = np.square(audio[tail_start : tail_start + count * window].reshape(count, window)).mean(axis=1)
    return tail_start + int(energy.argmin()) * window + window // 2


def iter_audio(path: Path, chunk_seconds: int = _CHUNK_SECONDS) -> Iterator[tuple[float, np.ndarray]]:
    """Devuelve tramos (segundo de inicio, audio mono a 16 kHz) leyendo en streaming."""
    limit = chunk_seconds * SAMPLE_RATE
    parts: list[np.ndarray] = []
    buffered = 0
    consumed = 0

    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)

        def decoded():
            stream = container.streams.audio[0]
            for packet in container.demux(stream):
                try:
                    yield from packet.decode()
                except av.error.InvalidDataError:
                    logger.warning("Paquete de audio dañado, se omite")
            yield None  # vacía el resampler

        for frame in decoded():
            if frame is not None:
                frame.pts = None
            for out in resampler.resample(frame):
                samples = out.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
                parts.append(samples)
                buffered += len(samples)
            while buffered >= limit:
                audio = np.concatenate(parts)
                cut = _quietest_cut(audio[:limit])
                yield consumed / SAMPLE_RATE, audio[:cut]
                consumed += cut
                parts = [audio[cut:].copy()]
                buffered = len(parts[0])

    if buffered:
        yield consumed / SAMPLE_RATE, np.concatenate(parts)


def _transcribe_chunk(audio: np.ndarray, offset: float, language: str | None) -> tuple[list[Segment], str]:
    segments, info = _get_model().transcribe(
        audio,
        language=language,
        batch_size=_BATCH_SIZE,
        vad_filter=True,
        without_timestamps=False,
    )
    result = [Segment(offset + s.start, offset + s.end, s.text.strip()) for s in segments if s.text.strip()]
    return result, info.language


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def build_markdown(filename: str, segments: list[Segment], duration: float, language: str | None) -> str:
    """Agrupa los segmentos en párrafos, cada uno con su marca de tiempo."""
    paragraphs: list[list[Segment]] = []
    for segment in segments:
        current = paragraphs[-1] if paragraphs else None
        if current:
            length = sum(len(s.text) + 1 for s in current)
            ends_sentence = current[-1].text.endswith((".", "?", "!", "…"))
            gap = segment.start - current[-1].end
            full = (length >= _PARAGRAPH_CHARS and ends_sentence) or length >= 2 * _PARAGRAPH_CHARS
            if gap < _PARAGRAPH_GAP and not full:
                current.append(segment)
                continue
        paragraphs.append([segment])

    header = f"# {Path(filename).stem}\n\n- **Archivo:** {filename}\n- **Duración:** {format_timestamp(duration)}\n"
    if language:
        header += f"- **Idioma:** {language}\n"
    body = "\n\n".join(
        f"**[{format_timestamp(p[0].start)}]** {' '.join(s.text for s in p)}" for p in paragraphs
    )
    return f"{header}\n{body}\n"


async def _save(transcription_id: int, **values) -> bool:
    """Actualiza el registro. Devuelve False si el usuario lo ha borrado."""
    async with async_session() as session:
        result = await session.execute(
            update(Transcription).where(Transcription.id == transcription_id).values(**values)
        )
        await session.commit()
        return result.rowcount > 0


async def run_job(transcription_id: int, filename: str, path: Path) -> None:
    """Transcribe un archivo en background. Los trabajos se ejecutan de uno en uno."""
    chunks = None
    try:
        async with _job_lock:
            if not await _save(transcription_id, status="processing"):
                return
            duration = await asyncio.to_thread(probe_duration, path)
            if not await _save(transcription_id, duration_seconds=duration):
                return

            language = settings.transcription_language or None
            segments: list[Segment] = []
            end = 0.0
            chunks = iter_audio(path)
            while (chunk := await asyncio.to_thread(next, chunks, None)) is not None:
                offset, audio = chunk
                found, detected = await asyncio.to_thread(_transcribe_chunk, audio, offset, language)
                segments.extend(found)
                if found and language is None:
                    language = detected
                end = offset + len(audio) / SAMPLE_RATE
                progress = min(99, int(end * 100 / duration)) if duration else 0
                if not await _save(transcription_id, progress=progress):
                    return

            if not segments:
                raise ValueError("No se ha detectado voz en el archivo.")
            await _save(
                transcription_id,
                markdown_content=build_markdown(filename, segments, duration or end, language),
                duration_seconds=duration or end,
                language=language,
                progress=100,
                status="done",
            )
    except Exception as exc:
        logger.exception("Falló la transcripción %d", transcription_id)
        await _save(transcription_id, status="error", error_message=str(exc) or exc.__class__.__name__)
    finally:
        if chunks is not None:
            chunks.close()  # libera el archivo: Windows no deja borrarlo abierto
        path.unlink(missing_ok=True)
