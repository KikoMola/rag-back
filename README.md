# RAG Local — Backend

Sistema de **Retrieval-Augmented Generation** (RAG) 100% local con FastAPI, LM Studio y ChromaDB. Sin APIs de pago, sin telemetría, tus datos se quedan en tu máquina.

---

## Tabla de contenidos / Table of Contents

- [Español](#español)
- [English](#english)

---

## Español

### Requisitos previos

- **Python 3.11+**
- **LM Studio** con el servidor local activado ([descargar](https://lmstudio.ai)). Sirve cualquier servidor compatible con la API de OpenAI (llama.cpp, vLLM...)
- **16 GB de VRAM** recomendados para el modelo por defecto (Gemma 4 26B A4B QAT, ~15 GB)

### Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/KikoMola/rag-back.git
cd rag-back

# 2. Crear entorno virtual
python -m venv .venv

# 3. Activar entorno virtual (Windows)
.venv\Scripts\Activate.ps1

# 3. Activar entorno virtual (Linux/macOS)
source .venv/bin/activate

# 4. Instalar dependencias
pip install -r requirements.txt
```

### Descargar modelos en LM Studio

| Uso | Modelo | Origen |
|-----|--------|--------|
| Chat (perfiles *rápido* y *razonamiento*), visión y OCR con visión | Gemma 4 26B A4B QAT | `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (oficial de Google) |
| Programación (perfil *código*) | Inkling 2 Mini | `ggml-org/Inkling-2-Mini-GGUF` (equipo de llama.cpp) |
| Embeddings | Qwen3-Embedding-4B | `Qwen/Qwen3-Embedding-4B-GGUF` (oficial de Qwen) — cargar **solo en CPU** (GPU offload 0) |

Se descargan solos la primera vez desde Hugging Face:

- **Qwen3-Reranker-0.6B** (`Qwen/Qwen3-Reranker-0.6B`, oficial) — reranker en CPU, ~1,2 GB
- **Docling** (IBM) — modelos de maquetación, tablas y OCR

> En LM Studio: activar el servidor, crear un token de API y desactivar *"Only Keep Last JIT Loaded Model"*, para que el embedder y el modelo de chat convivan.

### Configuración

Crea un fichero `.env` en la raíz:

```env
CORE_LLM_BASE_URL=http://localhost:1234/v1   # Servidor de LM Studio
CORE_LLM_API_KEY=...                         # Token de API de LM Studio
CORE_LLM_CHAT_MODEL=gemma-4-26b-a4b-it-qat   # Identificadores exactos: `lms ls`
CORE_LLM_CODING_MODEL=inkling-2-mini
CORE_EMBED_MODEL=text-embedding-qwen3-embedding-4b
CORE_RERANK_ENABLED=true                     # Reranker Qwen3 (CPU)
CORE_OCR_ENGINE=docling                      # docling | vision
CORE_CHUNK_SIZE=300                          # Palabras por chunk (default: 300)
CORE_CHUNK_OVERLAP=50                        # Solapamiento entre chunks (default: 50)
CORE_RAG_TOP_K=8                             # Chunks de contexto enviados al LLM (default: 8)
CORE_TTS_DEFAULT_VOICE=ef_dora               # Voz TTS por defecto (ef_dora, em_alex, em_santa...)
CORE_TTS_MP3_BITRATE=64                      # Bitrate del MP3 generado en kbps (default: 64)
```

> **Perfiles de chat**: cada mensaje lleva `profile`: `fast` (Gemma 4 sin razonamiento), `reasoning` (Gemma 4 con razonamiento, por defecto) o `coding` (modelo de programación). También se puede forzar un modelo concreto con `model`.
>
> Al cambiar `CORE_EMBED_MODEL` hay que llamar a `POST /api/knowledge/reindex`: cada modelo genera vectores distintos y los índices se guardan separados por modelo.

### Ejecutar

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

La documentación interactiva (Swagger) estará disponible en: **http://localhost:8000/docs**

### Pipeline RAG — Búsqueda híbrida + reranking

1. **Ingesta** — Docling convierte PDF y DOCX a Markdown (tablas, columnas y OCR de escaneados); el texto se trocea por párrafos (~300 palabras, solape 50) y se indexa con **Qwen3-Embedding-4B**.
2. **Embedding de la pregunta** — Con la instrucción de búsqueda de Qwen3-Embedding.
3. **Detección de filtros** — Si el usuario menciona un archivo concreto, se filtra por metadata.
4. **Extracción de frases clave** — Entrecomillados, bigramas y palabras largas, sin stop words.
5. **Búsqueda semántica** — Recupera ~40 candidatos por similitud de embeddings.
6. **Búsqueda keyword** — Chunks que contienen literalmente cada frase clave (`$contains`).
7. **Reranking** — **Qwen3-Reranker-0.6B** lee pregunta y fragmento juntos y puntúa la relevancia real; pasan los 8 mejores.
8. **Generación** — Prompt con el contexto y streaming de la respuesta del LLM.

### Endpoints principales

**Dashboard**

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/dashboard` | `GET` | Dashboard con estadísticas generales |
| `/api/dashboard/search` | `GET` | Buscar colecciones por nombre/descripción |

**Knowledge (colecciones y documentos)**

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/knowledge/collections` | `GET` | Listar colecciones |
| `/api/knowledge/collections` | `POST` | Crear colección |
| `/api/knowledge/collections/{id}` | `DELETE` | Eliminar colección |
| `/api/knowledge/collections/{id}/documents` | `POST` | Subir documentos (múltiples) |
| `/api/knowledge/collections/{id}/documents` | `GET` | Listar documentos |
| `/api/knowledge/collections/{id}/documents/{id}` | `GET` | Estado de un documento (incluye `summary`) |
| `/api/knowledge/collections/{id}/documents/{id}` | `DELETE` | Eliminar documento |
| `/api/knowledge/collections/{id}/query` | `POST` | Pregunta RAG (SSE streaming) |
| `/api/knowledge/collections/{id}/suggested-questions` | `GET` | Sugerencias de preguntas (cacheadas) |
| `/api/knowledge/documents/compare` | `POST` | Comparar dos documentos (SSE streaming) |

**Chat (conversaciones)**

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/chat/conversations` | `GET` | Listar conversaciones |
| `/api/chat/conversations` | `POST` | Crear conversación (`mode`: `general`\|`rag`) |
| `/api/chat/conversations/search?q=` | `GET` | Buscar texto en historial |
| `/api/chat/conversations/{id}` | `GET` | Obtener conversación con mensajes |
| `/api/chat/conversations/{id}` | `DELETE` | Eliminar conversación |
| `/api/chat/conversations/{id}/messages` | `POST` | Enviar mensaje + stream (SSE). Acepta `profile` (`fast` · `reasoning` · `coding`) y `model` opcionales |
| `/api/chat/conversations/{id}/fork` | `POST` | Bifurcar conversación hasta un mensaje |
| `/api/chat/conversations/{id}/forks` | `GET` | Listar bifurcaciones de una conversación |
| `/api/chat/conversations/{id}/export?format=md\|pdf` | `GET` | Exportar conversación (Markdown o PDF) |

**OCR (documentos escaneados)**

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/ocr/documents` | `GET` | Listar todos los documentos OCR |
| `/api/ocr/documents` | `POST` | Subir imagen o PDF y lanzar OCR en background |
| `/api/ocr/documents/{id}` | `GET` | Obtener documento OCR con contenido Markdown |
| `/api/ocr/documents/{id}` | `DELETE` | Eliminar documento OCR y archivo original |

**Transcripción (vídeo y audio a Markdown)**

Usa faster-whisper en CPU. El modelo (~1,6 GB) se descarga la primera vez. El archivo se envía tal cual en el cuerpo y su copia se borra al terminar.

| Ruta | Método | Descripción |
|------|--------|-------------|
| `/api/transcriptions?filename=video.mp4` | `POST` | Subir vídeo o audio y transcribirlo en background |
| `/api/transcriptions` | `GET` | Listar transcripciones con su progreso |
| `/api/transcriptions/{id}` | `GET` | Obtener transcripción con contenido Markdown |
| `/api/transcriptions/{id}` | `DELETE` | Eliminar transcripción (la cancela si está en marcha) |

**TTS (texto a voz)**

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/tts/voices` | `GET` | Voces disponibles y voz por defecto |
| `/api/tts/audios` | `GET` | Listar todos los audios |
| `/api/tts/audios` | `POST` | Crear audio (multipart) y generar el MP3 en background |
| `/api/tts/audios/{id}` | `GET` | Estado, progreso (0-100) y texto que se lee |
| `/api/tts/audios/{id}/file` | `GET` | MP3 generado (admite `Range`; `?download=true` fuerza la descarga) |
| `/api/tts/audios/{id}` | `DELETE` | Eliminar audio (cancela la generación si está en curso) |

Campos de `POST /api/tts/audios` (exactamente un origen: `file`, `document_id` o `text`):

| Campo | Descripción |
|-------|-------------|
| `file` | Archivo PDF, DOCX, EPUB, HTML, TXT o Markdown |
| `document_id` | ID de un documento ya subido a una colección |
| `text` | Texto libre |
| `page_start`, `page_end` | Rango de páginas, ambos inclusive (solo PDF) |
| `voice` | ID de voz (default: `CORE_TTS_DEFAULT_VOICE`) |
| `speed` | Velocidad entre 0.5 y 2.0 (default: 1.0) |
| `title` | Título del audio (default: nombre del archivo) |

> **Motores TTS**: hay dos, ambos sobre ONNX Runtime en CPU (no consumen VRAM). **Kokoro-82M** es el más natural (voces `ef_dora`, `em_alex`, `em_santa`...) y **Piper** aporta voces en español de España (`piper_sharvard_f`, `piper_sharvard_m`) y es más rápido. La primera vez se descargan automáticamente los modelos (~310 MB + ~27 MB de Kokoro, ~75 MB de Piper) a `data/tts_models/`.
>
> El texto se lee de forma literal tras una limpieza: se eliminan cabeceras y pies repetidos, números de página, tablas, URLs y marcas de Markdown. Los PDFs escaneados no tienen texto: pásalos antes por OCR.

**Tags (etiquetas)**

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/tags/tags` | `GET` | Listar todas las etiquetas |
| `/api/tags/tags` | `POST` | Crear etiqueta (`name`, `color`) |
| `/api/tags/tags/{id}` | `DELETE` | Eliminar etiqueta |
| `/api/tags/conversations/{id}/tags` | `GET` | Tags de una conversación |
| `/api/tags/conversations/{id}/tags` | `POST` | Asignar tag a conversación |
| `/api/tags/conversations/{id}/tags/{tag_id}` | `DELETE` | Desasignar tag de conversación |
| `/api/tags/documents/{id}/tags` | `GET` | Tags de un documento |
| `/api/tags/documents/{id}/tags` | `POST` | Asignar tag a documento |
| `/api/tags/documents/{id}/tags/{tag_id}` | `DELETE` | Desasignar tag de documento |

### Eventos SSE (streaming)

Las respuestas de chat y RAG se envían mediante Server-Sent Events. Los eventos disponibles son:

| Evento | Descripción | Datos |
|--------|-------------|-------|
| `thinking` | Token de razonamiento interno (cadena de pensamiento) | `{ "token": "..." }` |
| `sources` | Fuentes RAG utilizadas — llega **antes** de los tokens (solo modo RAG) | `[{ "filename", "chunk_index", "excerpt" }]` |
| `token` | Token de respuesta visible para el usuario | `{ "token": "..." }` |
| `done` | Fin de la respuesta | `{ "message_id": 42 }` |
| `error` | Error durante la generación | `{ "error": "..." }` |

### Formatos de documento soportados

PDF, DOCX, EPUB, HTML, TXT, Markdown

### Nuevas funcionalidades

- **Modo dual de chat** — Conversaciones en modo `general` o `rag` (con colecciones seleccionadas)
- **Perfiles por mensaje** — `fast`, `reasoning` o `coding` (Gemma 4 con o sin razonamiento, o Inkling 2 Mini para programación)
- **Bifurcaciones** — Ramifica cualquier conversación a partir de un mensaje concreto
- **Títulos automáticos** — El título se genera automáticamente tras el primer mensaje
- **Exportación** — Descarga conversaciones en Markdown o PDF
- **Búsqueda** — Busca texto en el historial de todas las conversaciones
- **Citas con referencias** — El evento `sources` devuelve los chunks RAG usados antes de la respuesta
- **Sugerencias de preguntas** — Se generan y cachean automáticamente por colección
- **Resumen de documentos** — Generado automáticamente tras la indexación
- **Comparación de documentos** — Contrasta dos documentos vía SSE streaming
- **Etiquetas** — Sistema de tags para organizar conversaciones y documentos
- **OCR** — Extrae texto de imágenes y PDFs escaneados a Markdown con Docling (por defecto) o con Gemma 4 con visión (`?engine=vision`, para fotos o letra a mano)
- **TTS** — Convierte un documento, un rango de páginas o un texto en un MP3 con Kokoro-82M (voces en español, inglés, francés, italiano y portugués)

### Stack tecnológico

| Componente | Función |
|-----------|-------|
| **FastAPI** | API REST async |
| **LM Studio** (API OpenAI-compatible) | LLM local (Gemma 4 26B A4B · Inkling 2 Mini) + embeddings (Qwen3-Embedding-4B) |
| **Qwen3-Reranker-0.6B** (transformers, CPU) | Reranking de los fragmentos recuperados |
| **Docling** (IBM) | Conversión de PDF/DOCX a Markdown y OCR |
| **ChromaDB** | Base de datos vectorial (distancia coseno) |
| **SQLite + SQLAlchemy** | Metadata async (conversaciones, documentos, colecciones, tags, OCR) |
| **SSE (sse-starlette)** | Streaming de respuestas con thinking/sources/content |
| **fpdf2** | Exportación de conversaciones a PDF |
| **PyMuPDF** | Extracción de texto de PDF + renderizado de páginas para OCR |
| **python-docx** | Extracción de texto de DOCX |
| **ebooklib** | Extracción de texto de EPUB |
| **kokoro-onnx + piper-tts (ONNX Runtime)** | Síntesis de voz (TTS) en CPU |
| **lameenc** | Codificación de audio a MP3 |

---

## English

### Prerequisites

- **Python 3.11+**
- **LM Studio** with the local server enabled ([download](https://lmstudio.ai)). Any OpenAI-compatible server works (llama.cpp, vLLM...)
- **16 GB VRAM** recommended for the default model (Gemma 4 26B A4B QAT, ~15 GB)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/KikoMola/rag-back.git
cd rag-back

# 2. Create virtual environment
python -m venv .venv

# 3. Activate virtual environment (Windows)
.venv\Scripts\Activate.ps1

# 3. Activate virtual environment (Linux/macOS)
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

### Download models in LM Studio

| Use | Model | Source |
|-----|-------|--------|
| Chat (*fast* and *reasoning* profiles), vision and vision OCR | Gemma 4 26B A4B QAT | `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (official, Google) |
| Coding (*coding* profile) | Inkling 2 Mini | `ggml-org/Inkling-2-Mini-GGUF` (llama.cpp team) |
| Embeddings | Qwen3-Embedding-4B | `Qwen/Qwen3-Embedding-4B-GGUF` (official, Qwen) — load **on CPU only** (GPU offload 0) |

Downloaded automatically from Hugging Face on first use:

- **Qwen3-Reranker-0.6B** (`Qwen/Qwen3-Reranker-0.6B`, official) — CPU reranker, ~1.2 GB
- **Docling** (IBM) — layout, table and OCR models

> In LM Studio: start the server, create an API token and disable *"Only Keep Last JIT Loaded Model"* so the embedder and the chat model can stay loaded together.

### Configuration

Create a `.env` file in the project root:

```env
CORE_LLM_BASE_URL=http://localhost:1234/v1   # LM Studio server
CORE_LLM_API_KEY=...                         # LM Studio API token
CORE_LLM_CHAT_MODEL=gemma-4-26b-a4b-it-qat   # Exact identifiers: `lms ls`
CORE_LLM_CODING_MODEL=inkling-2-mini
CORE_EMBED_MODEL=text-embedding-qwen3-embedding-4b
CORE_RERANK_ENABLED=true                     # Qwen3 reranker (CPU)
CORE_OCR_ENGINE=docling                      # docling | vision
CORE_CHUNK_SIZE=300                          # Words per chunk (default: 300)
CORE_CHUNK_OVERLAP=50                        # Overlap between chunks (default: 50)
CORE_RAG_TOP_K=8                             # Context chunks sent to the LLM (default: 8)
CORE_TTS_DEFAULT_VOICE=ef_dora               # Default TTS voice (ef_dora, em_alex, em_santa...)
CORE_TTS_MP3_BITRATE=64                      # Generated MP3 bitrate in kbps (default: 64)
```

> **Chat profiles**: each message carries `profile`: `fast` (Gemma 4 without reasoning), `reasoning` (Gemma 4 with reasoning, default) or `coding` (coding model). A specific model can also be forced with `model`.
>
> After changing `CORE_EMBED_MODEL`, call `POST /api/knowledge/reindex`: each model produces different vectors and indexes are stored separately per model.

### Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API docs (Swagger) available at: **http://localhost:8000/docs**

### RAG Pipeline — Hybrid search + reranking

1. **Ingestion** — Docling converts PDF and DOCX to Markdown (tables, columns and OCR for scans); text is split by paragraphs (~300 words, 50 overlap) and indexed with **Qwen3-Embedding-4B**.
2. **Query embedding** — Using Qwen3-Embedding's retrieval instruction.
3. **Filter detection** — If the user mentions a specific file, results are filtered by metadata.
4. **Key phrase extraction** — Quoted text, bigrams and long words, without stop words.
5. **Semantic search** — Retrieves ~40 candidates by embedding similarity.
6. **Keyword search** — Chunks that literally contain each key phrase (`$contains`).
7. **Reranking** — **Qwen3-Reranker-0.6B** reads question and passage together and scores real relevance; the top 8 are kept.
8. **Generation** — Prompt with the context and streamed LLM response.

### Main endpoints

**Dashboard**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/dashboard` | `GET` | Dashboard with general statistics |
| `/api/dashboard/search` | `GET` | Search collections by name/description |

**Knowledge (collections & documents)**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/knowledge/collections` | `GET` | List collections |
| `/api/knowledge/collections` | `POST` | Create collection |
| `/api/knowledge/collections/{id}` | `DELETE` | Delete collection |
| `/api/knowledge/collections/{id}/documents` | `POST` | Upload documents (multiple) |
| `/api/knowledge/collections/{id}/documents` | `GET` | List documents |
| `/api/knowledge/collections/{id}/documents/{id}` | `GET` | Document status (includes `summary`) |
| `/api/knowledge/collections/{id}/documents/{id}` | `DELETE` | Delete document |
| `/api/knowledge/collections/{id}/query` | `POST` | RAG query (SSE streaming) |
| `/api/knowledge/collections/{id}/suggested-questions` | `GET` | Suggested questions (cached) |
| `/api/knowledge/documents/compare` | `POST` | Compare two documents (SSE streaming) |

**Chat (conversations)**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/chat/conversations` | `GET` | List conversations |
| `/api/chat/conversations` | `POST` | Create conversation (`mode`: `general`\|`rag`) |
| `/api/chat/conversations/search?q=` | `GET` | Search text across conversation history |
| `/api/chat/conversations/{id}` | `GET` | Get conversation with messages |
| `/api/chat/conversations/{id}` | `DELETE` | Delete conversation |
| `/api/chat/conversations/{id}/messages` | `POST` | Send message + stream (SSE). Optional `profile` (`fast` · `reasoning` · `coding`) and `model` fields |
| `/api/chat/conversations/{id}/fork` | `POST` | Fork conversation up to a specific message |
| `/api/chat/conversations/{id}/forks` | `GET` | List forks of a conversation |
| `/api/chat/conversations/{id}/export?format=md\|pdf` | `GET` | Export conversation (Markdown or PDF) |

**OCR (scanned documents)**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/ocr/documents` | `GET` | List all OCR documents |
| `/api/ocr/documents` | `POST` | Upload image or PDF and trigger OCR in background |
| `/api/ocr/documents/{id}` | `GET` | Get OCR document with Markdown content |
| `/api/ocr/documents/{id}` | `DELETE` | Delete OCR document and original file |

**Transcription (video and audio to Markdown)**

Uses faster-whisper on CPU. The model (~1.6 GB) is downloaded on first use. The file is sent as the raw request body and its copy is deleted when the job ends.

| Route | Method | Description |
|-------|--------|-------------|
| `/api/transcriptions?filename=video.mp4` | `POST` | Upload video or audio and transcribe it in background |
| `/api/transcriptions` | `GET` | List transcriptions with their progress |
| `/api/transcriptions/{id}` | `GET` | Get transcription with Markdown content |
| `/api/transcriptions/{id}` | `DELETE` | Delete transcription (cancels it if running) |

**TTS (text to speech)**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/tts/voices` | `GET` | Available voices and default voice |
| `/api/tts/audios` | `GET` | List all audios |
| `/api/tts/audios` | `POST` | Create audio (multipart) and generate the MP3 in background |
| `/api/tts/audios/{id}` | `GET` | Status, progress (0-100) and the text being read |
| `/api/tts/audios/{id}/file` | `GET` | Generated MP3 (supports `Range`; `?download=true` forces download) |
| `/api/tts/audios/{id}` | `DELETE` | Delete audio (cancels generation if in progress) |

Fields of `POST /api/tts/audios` (exactly one source: `file`, `document_id` or `text`):

| Field | Description |
|-------|-------------|
| `file` | PDF, DOCX, EPUB, HTML, TXT or Markdown file |
| `document_id` | ID of a document already uploaded to a collection |
| `text` | Free text |
| `page_start`, `page_end` | Page range, both inclusive (PDF only) |
| `voice` | Voice ID (default: `CORE_TTS_DEFAULT_VOICE`) |
| `speed` | Speed between 0.5 and 2.0 (default: 1.0) |
| `title` | Audio title (default: file name) |

> **TTS engines**: there are two, both on ONNX Runtime (CPU, no VRAM used). **Kokoro-82M** is the most natural (voices `ef_dora`, `em_alex`, `em_santa`...) and **Piper** adds Spain-Spanish voices (`piper_sharvard_f`, `piper_sharvard_m`) and is faster. On first use the models (~310 MB + ~27 MB for Kokoro, ~75 MB for Piper) are downloaded automatically to `data/tts_models/`.
>
> Text is read literally after a cleanup pass: repeated headers and footers, page numbers, tables, URLs and Markdown marks are removed. Scanned PDFs contain no text: run them through OCR first.

**Tags**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/tags/tags` | `GET` | List all tags |
| `/api/tags/tags` | `POST` | Create tag (`name`, `color`) |
| `/api/tags/tags/{id}` | `DELETE` | Delete tag |
| `/api/tags/conversations/{id}/tags` | `GET` | Tags of a conversation |
| `/api/tags/conversations/{id}/tags` | `POST` | Assign tag to conversation |
| `/api/tags/conversations/{id}/tags/{tag_id}` | `DELETE` | Remove tag from conversation |
| `/api/tags/documents/{id}/tags` | `GET` | Tags of a document |
| `/api/tags/documents/{id}/tags` | `POST` | Assign tag to document |
| `/api/tags/documents/{id}/tags/{tag_id}` | `DELETE` | Remove tag from document |

### SSE events (streaming)

Chat and RAG responses are sent via Server-Sent Events with the following event types:

| Event | Description | Data |
|-------|-------------|------|
| `thinking` | Internal reasoning token (chain of thought) | `{ "token": "..." }` |
| `sources` | RAG sources used — fires **before** tokens (RAG mode only) | `[{ "filename", "chunk_index", "excerpt" }]` |
| `token` | User-visible response token | `{ "token": "..." }` |
| `done` | End of response | `{ "message_id": 42 }` |
| `error` | Error during generation | `{ "error": "..." }` |

### Supported document formats

PDF, DOCX, EPUB, HTML, TXT, Markdown

### New features

- **Dual chat mode** — Conversations in `general` mode (Gemma4:26b / Qwen3.6:27b) or `rag` mode (with selected collections)
- **Per-message profiles** — `fast`, `reasoning` or `coding` (Gemma 4 with or without reasoning, or Inkling 2 Mini for coding)
- **Conversation forking** — Branch any conversation from a specific message
- **Auto-titles** — Conversation title is auto-generated after the first message
- **Export** — Download conversations as Markdown or PDF
- **Search** — Full-text search across all conversation history
- **Source citations** — The `sources` event returns the RAG chunks used, before the response
- **Suggested questions** — Auto-generated and cached per collection
- **Document summaries** — Auto-generated after indexing
- **Document comparison** — Compare two documents via SSE streaming
- **Tags** — Label system for organizing conversations and documents
- **OCR** — Extracts text from scanned images and PDFs to Markdown with Docling (default) or Gemma 4 vision (`?engine=vision`, for photos or handwriting)
- **TTS** — Turns a document, a page range or a text into an MP3 with Kokoro-82M (Spanish, English, French, Italian and Portuguese voices)

### Tech stack

| Component | Role |
|-----------|------|
| **FastAPI** | Async REST API |
| **LM Studio** (OpenAI-compatible API) | Local LLM (Gemma 4 26B A4B · Inkling 2 Mini) + embeddings (Qwen3-Embedding-4B) |
| **Qwen3-Reranker-0.6B** (transformers, CPU) | Reranking of retrieved passages |
| **Docling** (IBM) | PDF/DOCX to Markdown conversion and OCR |
| **ChromaDB** | Vector database (cosine distance) |
| **SQLite + SQLAlchemy** | Async metadata (conversations, documents, collections, tags, OCR) |
| **SSE (sse-starlette)** | Response streaming with thinking/sources/content |
| **fpdf2** | Conversation export to PDF |
| **PyMuPDF** | PDF text extraction + page rendering for OCR |
| **python-docx** | DOCX text extraction |
| **ebooklib** | EPUB text extraction |
| **kokoro-onnx + piper-tts (ONNX Runtime)** | Speech synthesis (TTS) on CPU |
| **lameenc** | MP3 audio encoding |
