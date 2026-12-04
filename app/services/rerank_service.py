"""Reranker local con los pesos oficiales de Qwen3-Reranker (transformers, CPU).

Sigue el uso oficial del model card: se puntúa P("yes") del último token para
cada par (pregunta, fragmento).
"""

import asyncio
import logging
import threading

from app.config import settings

logger = logging.getLogger(__name__)

_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_MAX_LENGTH = 8192
_BATCH_SIZE = 8

_lock = threading.Lock()
_model = None
_tokenizer = None
_prefix_ids: list[int] = []
_suffix_ids: list[int] = []
_token_yes = 0
_token_no = 0


def _load() -> None:
    global _model, _tokenizer, _prefix_ids, _suffix_ids, _token_yes, _token_no
    with _lock:
        if _model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Cargando reranker %s (CPU)...", settings.rerank_model)
        torch.set_num_threads(max(1, settings.rerank_threads))
        tokenizer = AutoTokenizer.from_pretrained(settings.rerank_model, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(settings.rerank_model).eval()
        _prefix_ids = tokenizer.encode(_PREFIX, add_special_tokens=False)
        _suffix_ids = tokenizer.encode(_SUFFIX, add_special_tokens=False)
        _token_yes = tokenizer.convert_tokens_to_ids("yes")
        _token_no = tokenizer.convert_tokens_to_ids("no")
        _tokenizer, _model = tokenizer, model
        logger.info("Reranker cargado")


def _format(query: str, doc: str) -> str:
    return f"<Instruct>: {settings.rerank_instruction}\n<Query>: {query}\n<Document>: {doc}"


def _score_sync(query: str, docs: list[str]) -> list[float]:
    import torch

    _load()
    scores: list[float] = []
    max_body = _MAX_LENGTH - len(_prefix_ids) - len(_suffix_ids)
    for start in range(0, len(docs), _BATCH_SIZE):
        pairs = [_format(query, d) for d in docs[start:start + _BATCH_SIZE]]
        enc = _tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=max_body,
        )
        enc["input_ids"] = [_prefix_ids + ids + _suffix_ids for ids in enc["input_ids"]]
        batch = _tokenizer.pad(enc, padding=True, return_tensors="pt", max_length=_MAX_LENGTH)
        with torch.no_grad():
            logits = _model(**batch).logits[:, -1, :]
            pair_logits = torch.stack([logits[:, _token_no], logits[:, _token_yes]], dim=1)
            probs = torch.nn.functional.log_softmax(pair_logits, dim=1)[:, 1].exp()
        scores.extend(probs.tolist())
    return scores


async def rerank(query: str, docs: list[str]) -> list[float]:
    """Devuelve la puntuación de relevancia (0-1) de cada fragmento respecto a la pregunta."""
    if not docs:
        return []
    return await asyncio.to_thread(_score_sync, query, docs)
