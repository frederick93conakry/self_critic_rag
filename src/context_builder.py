# src/context_builder.py
from typing import List, Dict, Any, Optional
import logging

from src.retriever import Retriever

logger = logging.getLogger(__name__)


class ContextBuilder:
    """
    ContextBuilder = FORMATAGE DU CONTEXTE

    Responsabilités :
    - appeler le Retriever
    - filtrer les passages non pertinents
    - construire un contexte fiable pour le LLM

    Règle clé :
    👉 Pas de contexte pertinent = PAS de contexte du tout
    """

    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def build_context(
        self,
        query: str,
        top_k: int = 5,
        max_chars: Optional[int] = 1000,
        min_score: float = 0.30,  # 🔥 SEUIL CRUCIAL
        include_scores: bool = False,
        separator: str = "\n\n",
    ) -> Dict[str, Any]:

        results = self.retriever.search(query, top_k=top_k)

        if not results:
            logger.info("Aucun résultat du retriever.")
            return {"context": "", "sources": []}

        parts: List[str] = []
        sources: List[Dict[str, Any]] = []
        seen_texts = set()
        current_len = 0

        for uid, score, metadata in results:

            # 🚫 Score trop faible → rejet
            if score < min_score:
                continue

            if not metadata or "text" not in metadata:
                continue

            text = metadata["text"].strip()

            # 🚫 Déduplication stricte
            if text in seen_texts:
                continue
            seen_texts.add(text)

            prefix = f"[{uid}]"
            if include_scores:
                prefix += f" (score={score:.4f})"

            chunk = f"{prefix} {text}"

            if max_chars is not None and current_len + len(chunk) > max_chars:
                break

            parts.append(chunk)
            current_len += len(chunk) + len(separator)

            sources.append(
                {
                    "id": uid,
                    "score": score if include_scores else None,
                    "source": metadata.get("source"),
                }
            )

            if len(parts) >= top_k:
                break

        # 🚨 RÈGLE D’OR : rien de pertinent → contexte vide
        if not parts:
            logger.warning("Aucun passage pertinent après filtrage.")
            return {"context": "", "sources": []}

        return {
            "context": separator.join(parts),
            "sources": sources,
        }
