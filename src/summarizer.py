"""Optional LLM summarizer for 'preview mode' audiobook generation.

Wraps ``sshleifer/distilbart-cnn-12-6`` (a 300MB-ish CPU-friendly BART
summarizer). Used by the Gradio app when the user wants a short spoken
summary of a long passage instead of the full narration.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_ID = "sshleifer/distilbart-cnn-12-6"


class Summarizer:
    def __init__(
        self,
        model_id: str = _DEFAULT_MODEL_ID,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipeline = None

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        from transformers import pipeline

        logger.info("Loading summarizer '%s' (first call only)...", self.model_id)
        device_index = 0 if self.device == "cuda" else -1
        self._pipeline = pipeline(
            "summarization",
            model=self.model_id,
            device=device_index,
        )

    def summarize(
        self,
        text: str,
        ratio: float = 0.3,
        min_length: int = 40,
        max_length: int = 220,
    ) -> str:
        """Return a summary of ``text``.

        ``ratio`` is a rough target: the summary target length is
        ``ratio * len(input_words)`` clamped to [min_length, max_length].
        """
        text = text.strip()
        if not text:
            return ""
        words = text.split()
        if len(words) < 60:
            # Too short to be worth summarizing; return as-is.
            return text

        self._ensure_loaded()
        assert self._pipeline is not None

        target = int(len(words) * ratio)
        target = max(min_length, min(max_length, target))
        # The summarizer expects max_length > min_length.
        lo = max(20, min(min_length, target - 10))

        # BART accepts ~1024 tokens; we chunk on word count as a cheap proxy.
        word_chunks = _chunk_words(words, chunk_size=700)
        partial_summaries = []
        for chunk in word_chunks:
            chunk_text = " ".join(chunk)
            result = self._pipeline(
                chunk_text,
                max_length=target,
                min_length=lo,
                do_sample=False,
                truncation=True,
            )
            partial_summaries.append(result[0]["summary_text"].strip())
        combined = " ".join(partial_summaries)
        # If we combined multiple summaries, do one more pass for coherence.
        if len(word_chunks) > 1 and len(combined.split()) > target * 1.5:
            result = self._pipeline(
                combined,
                max_length=target,
                min_length=lo,
                do_sample=False,
                truncation=True,
            )
            combined = result[0]["summary_text"].strip()
        return combined


def _chunk_words(words, chunk_size: int):
    return [words[i : i + chunk_size] for i in range(0, len(words), chunk_size)]


__all__ = ["Summarizer"]
