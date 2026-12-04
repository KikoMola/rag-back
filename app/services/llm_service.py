"""Cliente LLM local vía API compatible con OpenAI (LM Studio por defecto).

Sirve también para cualquier servidor OpenAI-compatible (llama.cpp server, vLLM...).
"""

import json
import logging
from collections.abc import AsyncGenerator

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# Gemma 4 activa el razonamiento con este token al inicio del system prompt.
GEMMA_THINK_TOKEN = "<|think|>"

# Marcadores de razonamiento que algunos modelos emiten dentro de `content`
# cuando el servidor no lo separa en un campo propio.
_THINK_MARKERS = [
    ("<|channel>thought\n", "<channel|>"),  # Gemma 4
    ("<think>", "</think>"),  # Qwen3 / DeepSeek y similares
]

_CHAT_TIMEOUT = httpx.Timeout(600.0, connect=10.0)
_EMBED_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
_EMBED_BATCH_SIZE = 16


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"
    return headers


def _url(path: str) -> str:
    return f"{settings.llm_base_url.rstrip('/')}{path}"


def _apply_think(messages: list[dict], model: str, think: bool) -> list[dict]:
    """Activa el modo razonamiento en los modelos Gemma 4 añadiendo <|think|> al system prompt."""
    if not think or "gemma-4" not in model.lower():
        return messages
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
        msgs[0]["content"] = f"{GEMMA_THINK_TOKEN}{msgs[0]['content']}"
    else:
        msgs.insert(0, {"role": "system", "content": GEMMA_THINK_TOKEN})
    return msgs


def build_user_content(text: str, images: list[tuple[str, str]] | None = None) -> str | list[dict]:
    """Construye el contenido de un mensaje de usuario, con imágenes (content_type, base64) opcionales."""
    if not images:
        return text
    parts: list[dict] = [{"type": "text", "text": text}]
    for content_type, b64 in images:
        parts.append({"type": "image_url", "image_url": {"url": f"data:{content_type};base64,{b64}"}})
    return parts


class _ThinkSplitter:
    """Separa el razonamiento embebido en `content` (p. ej. <think>...</think>) del texto final."""

    def __init__(self) -> None:
        self._buffer = ""
        self._in_think = False
        self._end_marker = ""
        self._decided = False  # ya sabemos si la respuesta empieza con un bloque de razonamiento

    def feed(self, token: str) -> list[tuple[str, str]]:
        self._buffer += token
        out: list[tuple[str, str]] = []

        if not self._decided:
            stripped = self._buffer.lstrip()
            for start, end in _THINK_MARKERS:
                if stripped.startswith(start):
                    self._in_think = True
                    self._end_marker = end
                    self._buffer = stripped[len(start):]
                    self._decided = True
                    break
                if start.startswith(stripped):
                    return out  # aún puede ser un marcador: esperar más texto
            else:
                self._decided = True

        if self._in_think:
            idx = self._buffer.find(self._end_marker)
            if idx == -1:
                # Emitir todo salvo una cola que podría ser el inicio del marcador de cierre
                keep = len(self._end_marker) - 1
                if len(self._buffer) > keep:
                    out.append(("thinking", self._buffer[:-keep] if keep else self._buffer))
                    self._buffer = self._buffer[-keep:] if keep else ""
                return out
            if idx:
                out.append(("thinking", self._buffer[:idx]))
            self._buffer = self._buffer[idx + len(self._end_marker):].lstrip("\n")
            self._in_think = False

        if self._buffer:
            out.append(("content", self._buffer))
            self._buffer = ""
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self._buffer:
            return []
        kind = "thinking" if self._in_think else "content"
        text, self._buffer = self._buffer, ""
        return [(kind, text)]


async def chat_stream(
    messages: list[dict],
    model: str | None = None,
    think: bool = False,
) -> AsyncGenerator[dict[str, str], None]:
    """Streaming de chat. Emite dicts {"type": "thinking"|"content", "token": str}."""
    model = model or settings.llm_chat_model
    payload = {
        "model": model,
        "messages": _apply_think(messages, model, think),
        "stream": True,
    }
    splitter = _ThinkSplitter()
    async with httpx.AsyncClient(timeout=_CHAT_TIMEOUT) as client:
        async with client.stream(
            "POST", _url("/chat/completions"), json=payload, headers=_headers()
        ) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode(errors="ignore")
                raise RuntimeError(f"LLM error {response.status_code}: {body[:500]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if reasoning:
                    yield {"type": "thinking", "token": reasoning}
                content = delta.get("content") or ""
                if content:
                    for kind, text in splitter.feed(content):
                        yield {"type": kind, "token": text}
    for kind, text in splitter.flush():
        yield {"type": kind, "token": text}


async def chat_complete(
    messages: list[dict],
    model: str | None = None,
    think: bool = False,
) -> dict[str, str]:
    """Chat sin streaming. Devuelve {"content": str, "thinking": str}."""
    content = ""
    thinking = ""
    async for chunk in chat_stream(messages, model=model, think=think):
        if chunk["type"] == "thinking":
            thinking += chunk["token"]
        else:
            content += chunk["token"]
    return {"content": content.strip(), "thinking": thinking}


def _format_query(text: str) -> str:
    """Formato de consulta de Qwen3-Embedding: los documentos van sin instrucción."""
    instruction = settings.embed_query_instruction
    if not instruction:
        return text
    return f"Instruct: {instruction}\nQuery:{text}"


async def generate_embeddings(
    texts: list[str],
    model: str | None = None,
    is_query: bool = False,
) -> list[list[float]]:
    """Genera embeddings en lotes. `is_query=True` añade la instrucción de búsqueda."""
    model = model or settings.embed_model
    inputs = [_format_query(t) for t in texts] if is_query else texts
    embeddings: list[list[float]] = []
    async with httpx.AsyncClient(timeout=_EMBED_TIMEOUT) as client:
        for start in range(0, len(inputs), _EMBED_BATCH_SIZE):
            batch = inputs[start:start + _EMBED_BATCH_SIZE]
            response = await client.post(
                _url("/embeddings"),
                json={"model": model, "input": batch},
                headers=_headers(),
            )
            if response.status_code != 200:
                logger.error(
                    "Embedding failed batch %d-%d/%d (status %d): %s",
                    start + 1, start + len(batch), len(inputs), response.status_code, response.text[:500],
                )
                response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda d: d["index"])
            embeddings.extend(d["embedding"] for d in data)
    return embeddings


async def check_status() -> dict:
    """Comprueba si el servidor LLM responde y lista los modelos disponibles."""
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
            response = await client.get(_url("/models"), headers=_headers())
            response.raise_for_status()
            data = response.json()
            return {"status": "ok", "models": [m["id"] for m in data.get("data", [])]}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def generate_title(first_user_message: str) -> str:
    """Genera un título corto (≤6 palabras) para una conversación."""
    messages = [
        {
            "role": "system",
            "content": (
                "Genera un título muy corto (máximo 6 palabras) para una conversación "
                "que empieza con el siguiente mensaje del usuario. "
                "Responde SOLO con el título, sin comillas ni explicaciones adicionales."
            ),
        },
        {"role": "user", "content": first_user_message[:500]},
    ]
    try:
        result = await chat_complete(messages)
        title = result["content"].strip().split("\n")[0].strip("\"'«» ")[:100]
        return title or "Nueva conversación"
    except Exception:
        return "Nueva conversación"


OCR_PROMPT = (
    "Extract all text from this image and return it formatted as clean Markdown. "
    "Preserve the document structure: headings, lists, tables, paragraphs. "
    "Do not add any commentary, preamble or explanation — output ONLY the Markdown text."
)


async def ocr_image(image_b64: str, content_type: str = "image/png", model: str | None = None) -> str:
    """OCR de una imagen (base64) con un modelo con visión (Gemma 4 por defecto)."""
    messages = [
        {"role": "user", "content": build_user_content(OCR_PROMPT, [(content_type, image_b64)])},
    ]
    result = await chat_complete(messages, model=model or settings.ocr_vision_model)
    return _strip_ocr_preamble(result["content"])


def _strip_ocr_preamble(text: str) -> str:
    """Elimina líneas de autopresentación que algunos modelos añaden al inicio.

    Si el strip vaciaría el resultado por completo, devuelve el texto original.
    """
    skip_prefixes = (
        "you are", "i am", "as an ocr", "as a helpful", "sure,", "sure!", "here is",
        "here's", "the following", "below is", "certainly,", "certainly!", "of course",
        "aquí tienes", "claro", "por supuesto",
    )
    lines = text.splitlines()
    while lines and lines[0].strip().lower().startswith(skip_prefixes):
        lines.pop(0)
    while lines and not lines[0].strip():
        lines.pop(0)
    result = "\n".join(lines)
    return result if result.strip() else text.strip()
