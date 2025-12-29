# src/segmenter.py
from typing import List, Literal
import re


class TextSegmenter:
    """
    Segmenter = découpe du TEXTE BRUT uniquement.
    Ne lit PAS de fichiers.
    Ne fait PAS d'extraction.
    """

    def __init__(
        self,
        strategy: Literal["chars", "sentences", "paragraphs"] = "chars",
        chunk_size: int = 500,
        overlap: int = 50,
        min_chunk_size: int = 30,
    ):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size

    # ---------- STRATÉGIES ----------

    def segment(self, text: str) -> List[str]:
        if not text:
            return []

        if self.strategy == "sentences":
            return self._segment_sentences(text)

        if self.strategy == "paragraphs":
            return self._segment_paragraphs(text)

        # default: chars
        return self._segment_chars(text)

    # ---------- IMPLÉMENTATIONS ----------

    def _segment_chars(self, text: str) -> List[str]:
        chunks: List[str] = []
        start = 0
        n = len(text)

        while start < n:
            end = min(start + self.chunk_size, n)
            chunk = text[start:end].strip()

            if len(chunk) >= self.min_chunk_size:
                chunks.append(chunk)

            # avancer correctement
            next_start = end - self.overlap

            # 🔒 sécurité anti-boucle infinie
            if next_start <= start:
                next_start = end

            start = next_start

        return chunks


    def _segment_paragraphs(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        return self._merge_small_units(paragraphs)

    def _segment_sentences(self, text: str) -> List[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return self._merge_small_units(sentences)

    # ---------- UTILITAIRE ----------

    def _merge_small_units(self, units: List[str]) -> List[str]:
        chunks: List[str] = []
        current = ""

        for u in units:
            if len(current) + len(u) <= self.chunk_size:
                current += (" " if current else "") + u
            else:
                if len(current) >= self.min_chunk_size:
                    chunks.append(current)
                current = u

        if len(current) >= self.min_chunk_size:
            chunks.append(current)

        return chunks
