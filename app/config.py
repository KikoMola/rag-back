from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # --- Paths ---
    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = base_dir / "data"
    db_path: Path = data_dir / "core.db"
    chroma_dir: Path = data_dir / "chroma"
    uploads_dir: Path = data_dir / "uploads"
    ocr_uploads_dir: Path = data_dir / "ocr_uploads"
    tts_audio_dir: Path = data_dir / "tts_audio"
    tts_models_dir: Path = data_dir / "tts_models"
    transcription_uploads_dir: Path = data_dir / "transcription_uploads"
    transcription_models_dir: Path = data_dir / "transcription_models"

    # --- TTS ---
    tts_default_voice: str = "ef_dora"
    tts_mp3_bitrate: int = 64
    tts_max_chars: int = 600_000
    tts_kokoro_base_url: str = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
    tts_kokoro_model_file: str = "kokoro-v1.0.onnx"
    tts_kokoro_voices_file: str = "voices-v1.0.bin"
    tts_piper_base_url: str = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
    tts_piper_voice: str = "es/es_ES/sharvard/medium/es_ES-sharvard-medium"

    # --- Transcripción de vídeo y audio (faster-whisper en CPU) ---
    transcription_model: str = "large-v3-turbo"
    transcription_language: str = ""  # vacío = detectar; "es", "en"... para fijarlo
    transcription_threads: int = 8

    # --- LLM local (LM Studio o cualquier servidor compatible con OpenAI) ---
    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = ""
    llm_chat_model: str = "gemma-4-26b-a4b-it-qat"   # perfiles "fast" y "reasoning"
    llm_coding_model: str = "inkling-2-mini"         # perfil "coding"
    llm_vision_model: str = "gemma-4-26b-a4b-it-qat"

    # --- Embeddings (Qwen3-Embedding-4B, GGUF oficial de Qwen) ---
    embed_model: str = "text-embedding-qwen3-embedding-4b"
    embed_query_instruction: str = (
        "Given a question, retrieve relevant passages from the documents that answer the question"
    )

    # --- Reranker (pesos oficiales de Qwen, transformers en CPU) ---
    rerank_enabled: bool = True
    rerank_model: str = "Qwen/Qwen3-Reranker-0.6B"
    rerank_instruction: str = (
        "Given a question, judge whether the passage contains information that answers the question"
    )
    rerank_candidates: int = 40
    rerank_min_score: float = 0.05
    rerank_threads: int = 8

    # --- Extracción de documentos y OCR ---
    docling_enabled: bool = True
    ocr_engine: str = "docling"  # "docling" (OCR clásico) | "vision" (modelo con visión)
    ocr_vision_model: str = "gemma-4-26b-a4b-it-qat"

    # --- RAG ---
    chunk_size: int = 300
    chunk_overlap: int = 50
    rag_top_k: int = 8
    rag_max_distance: float = 0.75  # distancia coseno máxima (solo sin reranker)

    # --- CORS ---
    cors_origins: list[str] = [
        "http://localhost:4200",
        "http://127.0.0.1:4200",
    ]

    # --- Server ---
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def database_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.db_path}"

    def ensure_dirs(self) -> None:
        """Crear directorios de datos si no existen."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.ocr_uploads_dir.mkdir(parents=True, exist_ok=True)
        self.tts_audio_dir.mkdir(parents=True, exist_ok=True)
        self.tts_models_dir.mkdir(parents=True, exist_ok=True)
        self.transcription_uploads_dir.mkdir(parents=True, exist_ok=True)
        self.transcription_models_dir.mkdir(parents=True, exist_ok=True)

    model_config = {
        "env_prefix": "CORE_",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }


settings = Settings()
