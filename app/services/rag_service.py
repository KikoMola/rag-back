import asyncio
import json
import logging
import re
from collections.abc import AsyncGenerator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import async_session
from app.models.document import Document
from app.services import llm_service, rerank_service
from app.services.document_processor import chunk_text, extract_text
from app.vectorstore import chroma_client

logger = logging.getLogger(__name__)

COLLECTION_BASE_PREFIX = "knowledge_"

# Tokens del stream: {"type": "thinking" | "content" | "sources", "token": str}
StreamToken = dict[str, str]

# Ingesta de documentos de uno en uno: Docling y los embeddings son pesados.
_ingest_lock = asyncio.Lock()

RAG_SYSTEM_PROMPT = (
    "Eres C.O.R.E., un asistente de inteligencia artificial especializado en "
    "análisis de documentos. "
    "Responde ÚNICAMENTE basándote en la información del contexto proporcionado. "
    "Si la información no está en el contexto, indícalo claramente sin inventar nada. "
    "Responde en español con rigor técnico y académico: explica los conceptos en "
    "profundidad, menciona detalles relevantes, define términos técnicos cuando sea "
    "necesario, y estructura la respuesta de forma clara con párrafos bien "
    "desarrollados. No des respuestas superficiales ni telegráficas."
)


def _collection_prefix() -> str:
    """Prefijo ligado al modelo de embeddings: cambiar de modelo usa colecciones nuevas."""
    slug = re.sub(r"[^a-zA-Z0-9-]+", "-", settings.embed_model).strip("-").lower()[:40]
    return f"{COLLECTION_BASE_PREFIX}{slug}_col_"


def chroma_collection_name(collection_id: int) -> str:
    """Nombre de la colección en ChromaDB (por colección y modelo de embeddings)."""
    return f"{_collection_prefix()}{collection_id}"


# ─── INGESTA ─────────────────────────────────────────────────────────

async def ingest_document(document_id: int) -> None:
    """
    Tarea en background: procesar un documento recién subido.

    Pipeline:
    1. Leer registro de BD
    2. Extraer texto según formato
    3. Dividir en chunks con solapamiento
    4. Generar embeddings (Qwen3-Embedding vía LM Studio)
    5. Almacenar en ChromaDB con metadata
    6. Generar resumen automático (primeros N chunks)
    7. Actualizar estado en BD
    """
    async with _ingest_lock:
        await _ingest_document(document_id)


async def _ingest_document(document_id: int) -> None:
    async with async_session() as session:
        result = await session.execute(
            select(Document).where(Document.id == document_id)
        )
        doc = result.scalar_one_or_none()
        if not doc:
            return

        try:
            doc.status = "processing"
            await session.commit()

            # 1. Extraer texto
            text = await asyncio.to_thread(extract_text, doc.filepath)
            if not text.strip():
                doc.status = "error"
                doc.error_message = "No se pudo extraer texto del documento"
                await session.commit()
                return

            # 2. Chunk
            chunks = chunk_text(text)
            if not chunks:
                doc.status = "error"
                doc.error_message = "El documento no generó fragmentos de texto"
                await session.commit()
                return

            # 3. Generar embeddings
            embeddings = await llm_service.generate_embeddings(chunks)

            # 4. Almacenar en ChromaDB (sustituyendo chunks previos del documento)
            collection_name = chroma_collection_name(doc.collection_id)
            chroma_client.delete_documents_by_source(collection_name, str(doc.id))
            ids = [f"doc_{doc.id}_chunk_{i}" for i in range(len(chunks))]
            metadatas = [
                {
                    "source_id": str(doc.id),
                    "filename": doc.filename,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                }
                for i in range(len(chunks))
            ]

            chroma_client.add_documents(
                collection_name=collection_name,
                ids=ids,
                embeddings=embeddings,
                documents=chunks,
                metadatas=metadatas,
            )

            # 5. Actualizar estado
            doc.chunk_count = len(chunks)
            doc.status = "indexed"
            doc.error_message = None
            await session.commit()

            logger.info(
                "Document %s indexed: %d chunks in collection %s",
                doc.filename, len(chunks), collection_name,
            )

            # 6. Generar resumen en background (no bloqueante para el estado indexed)
            try:
                summary = await generate_document_summary(chunks[:3], doc.filename)
                doc.summary = summary
                await session.commit()
            except Exception as exc:
                logger.warning("Could not generate summary for %s: %s", doc.filename, exc)

        except Exception as exc:
            doc.status = "error"
            doc.error_message = str(exc)[:500]
            await session.commit()
            logger.exception("Error indexing document %s", doc.filename)


# ─── HELPERS ─────────────────────────────────────────────────────────

# Stop words comunes en español (preguntas, artículos, preposiciones, verbos auxiliares)
_STOP_WORDS = frozenset({
    "me", "puedes", "puede", "podrias", "podrías", "explicar", "explicame",
    "explícame", "hacer", "hazme", "dame", "dar", "decir", "dime",
    "de", "la", "el", "las", "los", "un", "una", "unos", "unas",
    "en", "con", "por", "para", "del", "al", "que", "qué",
    "como", "cómo", "es", "son", "fue", "ser", "estar",
    "muy", "más", "mas", "menos", "ya", "si", "sí", "no",
    "y", "o", "a", "e", "u", "pero", "ni", "sin",
    "su", "sus", "mi", "mis", "tu", "tus",
    "este", "esta", "estos", "estas", "ese", "esa",
    "lo", "le", "les", "se", "nos", "os",
    "hay", "ha", "han", "he", "has",
    "sobre", "entre", "desde", "hasta", "tras",
    "manera", "forma", "detalladamente", "detallada", "detalle",
    "breve", "brevemente", "resumida", "resumen", "resumidamente",
    "favor", "gracias", "hola", "bien",
})


def _extract_key_phrases(question: str) -> list[str]:
    """
    Extrae frases clave de la pregunta del usuario para búsqueda keyword.

    Estrategia:
    1. Texto entrecomillado (prioridad máxima, el usuario lo destaca explícitamente)
    2. Bigramas de palabras significativas (elimina stop words)
    3. Palabras individuales largas (>5 chars) como fallback
    """
    phrases: list[str] = []

    # 1. Entrecomillado explícito: "...", '...', «...», "..."
    quoted = re.findall(r'["\u201c\u00ab\'](.*?)["\u201d\u00bb\']', question)
    phrases.extend(q.strip() for q in quoted if len(q.strip()) > 2)

    # 2. Bigramas de palabras significativas
    words = re.findall(r"\w+", question.lower())
    content_words = [w for w in words if w not in _STOP_WORDS and len(w) > 2]

    for i in range(len(content_words) - 1):
        bigram = f"{content_words[i]} {content_words[i + 1]}"
        if bigram.lower() not in [p.lower() for p in phrases]:
            phrases.append(bigram)

    # 3. Palabras individuales largas como último recurso
    for w in content_words:
        if len(w) > 5 and w not in [p.lower() for p in phrases]:
            phrases.append(w)

    return phrases


async def _detect_mentioned_filename(
    question: str,
    collection_ids: list[int],
) -> str | None:
    """
    Revisa si la pregunta del usuario menciona literalmente alguno de los
    nombres de archivo indexados en las colecciones indicadas.
    Devuelve el filename tal cual está en la BD (y en los metadatos de ChromaDB)
    o None si no detecta ninguno.
    """
    async with async_session() as session:
        result = await session.execute(
            select(Document.filename).where(
                Document.collection_id.in_(collection_ids),
                Document.status == "indexed",
            )
        )
        filenames = [row[0] for row in result.all()]

    # Ordenar de más largo a más corto para evitar matches parciales
    filenames.sort(key=len, reverse=True)

    question_lower = question.lower()
    for fname in filenames:
        # Buscar el nombre con o sin extensión
        name_lower = fname.lower()
        name_no_ext = name_lower.rsplit(".", 1)[0] if "." in name_lower else name_lower
        if name_lower in question_lower or name_no_ext in question_lower:
            return fname

    return None


# ─── QUERY ───────────────────────────────────────────────────────────

async def query_knowledge(
    question: str,
    collection_ids: list[int] | None = None,
    top_k: int = 5,
    history: list[dict] | None = None,
    model: str | None = None,
    think: bool = False,
) -> AsyncGenerator[StreamToken, None]:
    """
    Pipeline de consulta RAG con búsqueda híbrida (semántica + keyword):
    1. Convertir la pregunta en un embedding
    2. Determinar colecciones objetivo
    3. Detectar filtros (filename mencionado, frases clave)
    4. Búsqueda semántica (embedding similarity)
    5. Búsqueda keyword ($contains en texto de chunks)
    6. Fusionar, deduplicar y reordenar con el reranker (Qwen3-Reranker)
    7. Construir prompt con contexto y hacer streaming
    """
    use_rerank = settings.rerank_enabled

    # 1. Embedding de la pregunta (con la instrucción de consulta de Qwen3-Embedding)
    query_embedding = (await llm_service.generate_embeddings([question], is_query=True))[0]

    # 2. Determinar en qué colecciones buscar
    if not collection_ids:
        async with async_session() as session:
            from app.models.document import Collection
            result = await session.execute(select(Collection.id))
            collection_ids = [row[0] for row in result.all()]

    # 3. Detectar filtros
    mentioned_filename = await _detect_mentioned_filename(question, collection_ids)
    where_filter: dict | None = None
    if mentioned_filename:
        where_filter = {"filename": mentioned_filename}

    key_phrases = _extract_key_phrases(question)

    # 4. Búsqueda semántica (over-fetch: candidatos para el reranker)
    fetch_k = max(settings.rerank_candidates, top_k * 3) if use_rerank else top_k * 3
    seen_texts: set[str] = set()
    all_chunks: list[dict] = []

    for col_id in collection_ids:
        collection_name = chroma_collection_name(col_id)
        if not chroma_client.collection_exists(collection_name):
            continue
        results = chroma_client.query_collection(
            collection_name=collection_name,
            query_embedding=query_embedding,
            n_results=fetch_k,
            where=where_filter,
        )
        for doc_text, meta, dist in zip(
            results.get("documents", [[]])[0],
            results.get("metadatas", [[]])[0],
            results.get("distances", [[]])[0],
        ):
            text_key = doc_text[:200]
            if text_key not in seen_texts:
                seen_texts.add(text_key)
                all_chunks.append({
                    "text": doc_text,
                    "filename": meta.get("filename", "desconocido"),
                    "chunk_index": meta.get("chunk_index", 0),
                    "distance": dist,
                    "keyword_match": False,
                })

    # 5. Búsqueda keyword: para cada frase clave, buscar chunks que
    #    contengan ese texto literal (complementa la búsqueda semántica)
    for phrase in key_phrases:
        for col_id in collection_ids:
            collection_name = chroma_collection_name(col_id)
            if not chroma_client.collection_exists(collection_name):
                continue
            try:
                kw_results = chroma_client.query_collection(
                    collection_name=collection_name,
                    query_embedding=query_embedding,
                    n_results=top_k,
                    where=where_filter,
                    where_document={"$contains": phrase},
                )
                for doc_text, meta, dist in zip(
                    kw_results.get("documents", [[]])[0],
                    kw_results.get("metadatas", [[]])[0],
                    kw_results.get("distances", [[]])[0],
                ):
                    text_key = doc_text[:200]
                    if text_key not in seen_texts:
                        seen_texts.add(text_key)
                        all_chunks.append({
                            "text": doc_text,
                            "filename": meta.get("filename", "desconocido"),
                            "chunk_index": meta.get("chunk_index", 0),
                            "distance": dist,
                            "keyword_match": True,
                        })
            except Exception:
                # $contains puede fallar si la frase no existe; ignorar
                continue

    # 6. Reranker: lee pregunta y fragmento juntos y puntúa la relevancia real
    top_chunks: list[dict] = []
    if use_rerank and all_chunks:
        try:
            scores = await rerank_service.rerank(question, [c["text"] for c in all_chunks])
            for chunk, score in zip(all_chunks, scores):
                chunk["score"] = score
            ranked = sorted(all_chunks, key=lambda c: c["score"], reverse=True)
            top_chunks = [c for c in ranked if c["score"] >= settings.rerank_min_score][:top_k]
        except Exception:
            logger.exception("Reranker falló; usando orden por similitud")
            use_rerank = False

    if not use_rerank:
        # Sin reranker: filtrar por distancia y priorizar keyword matches
        max_distance = settings.rag_max_distance
        all_chunks = [c for c in all_chunks if c["distance"] <= max_distance]
        all_chunks.sort(key=lambda c: (not c["keyword_match"], c["distance"]))
        top_chunks = all_chunks[:top_k]

    logger.info(
        "RAG hybrid retrieval: query=%r | rerank=%s | semantic=%d | total=%d | top_k=%d | sources=%s",
        question[:80],
        use_rerank,
        sum(1 for c in all_chunks if not c["keyword_match"]),
        len(all_chunks),
        len(top_chunks),
        {c["filename"] for c in top_chunks},
    )

    if not top_chunks:
        yield StreamToken(type="content", token=(
            "No he encontrado información relevante en la biblioteca "
            "del conocimiento para responder a tu pregunta."
        ))
        return

    # 7. Emitir fuentes antes de la respuesta
    sources_data = [
        {
            "filename": chunk["filename"],
            "chunk_index": chunk.get("chunk_index", 0),
            "excerpt": chunk["text"][:200],
        }
        for chunk in top_chunks
    ]
    yield StreamToken(type="sources", token=json.dumps(sources_data))

    # 8. Construir el contexto para el prompt
    context_parts = []
    for i, chunk in enumerate(top_chunks, 1):
        context_parts.append(
            f"[Fuente: {chunk['filename']} | Fragmento {i}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    # 9. Construir mensajes para el LLM (con historial si se pasa)
    messages = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append(
        {
            "role": "user",
            "content": (
                f"CONTEXTO:\n{context}\n\n"
                f"---\n\n"
                f"PREGUNTA: {question}"
            ),
        }
    )

    # 10. Stream de la respuesta
    async for stream_token in llm_service.chat_stream(messages, model=model, think=think):
        yield stream_token


# ─── LIMPIEZA ────────────────────────────────────────────────────────

def remove_document_from_index(document_id: int, collection_id: int) -> None:
    """Eliminar todos los chunks de un documento de ChromaDB."""
    collection_name = chroma_collection_name(collection_id)
    chroma_client.delete_documents_by_source(collection_name, str(document_id))


# ─── REINDEXADO ──────────────────────────────────────────────────────

async def reindex_all() -> int:
    """Borra los índices vectoriales y reindexa todos los documentos con el modelo actual.

    Necesario al cambiar de modelo de embeddings (dimensiones distintas).
    Devuelve el número de documentos encolados.
    """
    client = chroma_client.get_chroma_client()
    for col in client.list_collections():
        name = col if isinstance(col, str) else col.name
        if name.startswith(COLLECTION_BASE_PREFIX):
            chroma_client.delete_collection(name)

    async with async_session() as session:
        result = await session.execute(select(Document))
        docs = list(result.scalars().all())
        for doc in docs:
            doc.status = "pending"
            doc.chunk_count = 0
            doc.error_message = None
        await session.commit()
        doc_ids = [d.id for d in docs]

    async def _run() -> None:
        for doc_id in doc_ids:
            await ingest_document(doc_id)
        logger.info("Reindexado completo: %d documentos", len(doc_ids))

    asyncio.create_task(_run())
    return len(doc_ids)


# ─── RESUMEN AUTOMÁTICO ───────────────────────────────────────────────

async def generate_document_summary(chunks: list[str], filename: str) -> str:
    """Genera un resumen breve (2-3 frases) de los primeros chunks de un documento."""
    sample = "\n\n".join(chunks[:3])
    messages = [
        {
            "role": "system",
            "content": (
                "Eres un asistente que genera resúmenes concisos. "
                "Genera un resumen de 2-3 frases del siguiente fragmento de texto. "
                "Responde SOLO con el resumen, en español, sin introducción."
            ),
        },
        {
            "role": "user",
            "content": f"Documento: {filename}\n\nContenido:\n{sample[:2000]}",
        },
    ]
    result = await llm_service.chat_complete(messages)
    return result["content"].strip()[:1000]


# ─── SUGERENCIAS DE PREGUNTAS ────────────────────────────────────────

async def generate_suggested_questions(collection_ids: list[int]) -> list[str]:
    """
    Genera 5 preguntas sugeridas a partir de una muestra de chunks
    de las colecciones indicadas.
    """
    sample_texts: list[str] = []
    for col_id in collection_ids:
        collection_name = chroma_collection_name(col_id)
        if not chroma_client.collection_exists(collection_name):
            continue
        result = chroma_client.get_sample(collection_name, n=3)
        docs = result.get("documents") or []
        sample_texts.extend(docs[:3])
        if len(sample_texts) >= 5:
            break

    if not sample_texts:
        return []

    context = "\n\n---\n\n".join(sample_texts[:5])
    messages = [
        {
            "role": "system",
            "content": (
                "Eres un asistente que genera preguntas de estudio. "
                "Basándote en el material proporcionado, genera exactamente 5 preguntas "
                "que un estudiante podría hacer. "
                "Responde SOLO con las 5 preguntas, una por línea, numeradas del 1 al 5."
            ),
        },
        {
            "role": "user",
            "content": f"Material:\n{context[:3000]}\n\nGenera 5 preguntas sobre este material.",
        },
    ]
    response = (await llm_service.chat_complete(messages))["content"]
    lines = [line.strip() for line in response.split("\n") if line.strip()]
    questions: list[str] = []
    for line in lines:
        clean = re.sub(r"^\d+[.):\-]\s*", "", line)
        if clean:
            questions.append(clean)
    return questions[:5]


# ─── COMPARACIÓN DE DOCUMENTOS ───────────────────────────────────────

async def compare_documents(
    doc_id_a: int,
    collection_id_a: int,
    doc_id_b: int,
    collection_id_b: int,
    question: str | None = None,
) -> AsyncGenerator[StreamToken, None]:
    """
    Obtiene chunks representativos de dos documentos y pide al LLM
    que los compare/contraste.
    """
    chunks_a: list[str] = []
    chunks_b: list[str] = []

    col_name_a = chroma_collection_name(collection_id_a)
    col_name_b = chroma_collection_name(collection_id_b)

    if chroma_client.collection_exists(col_name_a):
        chunks_a = chroma_client.get_document_chunks(col_name_a, str(doc_id_a), n=5)

    if chroma_client.collection_exists(col_name_b):
        chunks_b = chroma_client.get_document_chunks(col_name_b, str(doc_id_b), n=5)

    async with async_session() as session:
        res_a = await session.execute(select(Document).where(Document.id == doc_id_a))
        res_b = await session.execute(select(Document).where(Document.id == doc_id_b))
        doc_a = res_a.scalar_one_or_none()
        doc_b = res_b.scalar_one_or_none()

    name_a = doc_a.filename if doc_a else f"Documento {doc_id_a}"
    name_b = doc_b.filename if doc_b else f"Documento {doc_id_b}"

    context_a = "\n".join(chunks_a[:3])[:2000] if chunks_a else "(sin contenido disponible)"
    context_b = "\n".join(chunks_b[:3])[:2000] if chunks_b else "(sin contenido disponible)"

    compare_question = question or "Compara y contrasta el contenido de ambos documentos."

    messages = [
        {
            "role": "system",
            "content": (
                "Eres C.O.R.E., experto en análisis comparativo de documentos. "
                "Compara los dos documentos de forma estructurada: "
                "similitudes, diferencias y conclusión. Responde en español."
            ),
        },
        {
            "role": "user",
            "content": (
                f"DOCUMENTO A — {name_a}:\n{context_a}\n\n"
                f"---\n\n"
                f"DOCUMENTO B — {name_b}:\n{context_b}\n\n"
                f"---\n\n"
                f"PREGUNTA: {compare_question}"
            ),
        },
    ]

    async for stream_token in llm_service.chat_stream(messages):
        yield stream_token
