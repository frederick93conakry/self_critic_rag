# src/rag.py
from typing import Dict, Any, Optional
import logging

from src.context_builder import ContextBuilder
from src.llm_client import LLMClient

logger = logging.getLogger(__name__)


class RAG:
    """
    RAG = orchestration finale

    Responsabilités :
    - construire le contexte via ContextBuilder
    - formater le prompt
    - appeler le LLM
    - retourner la réponse

    Ne fait PAS :
    - retrieval
    - embedding
    - indexation
    - extraction
    """

    def __init__(
        self,
        context_builder: ContextBuilder,
        llm_client: LLMClient,
        prompt_template: Optional[str] = None,
    ):
        self.context_builder = context_builder
        self.llm_client = llm_client

        self.prompt_template = prompt_template or (
            "Answer the question using ONLY the context below.\n"
            "If the answer is not contained in the context, say clearly that you don't know.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        )

    def answer(
        self,
        question: str,
        top_k: int = 5,
        max_chars: Optional[int] = 1000,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Génère une réponse RAG.
        """
        ctx = self.context_builder.build_context(
            query=question,
            top_k=top_k,
            max_chars=max_chars,
        )

        # 🚫 Pas de contexte → pas d'appel LLM
        if not ctx["context"].strip():
            return {
                "answer": "Je n'ai pas trouvé d'information pertinente dans les documents.",
                "context": "",
                "sources": ctx["sources"],
                "raw_prompt": None,
                "llm_info": None,
            }

        prompt = self.prompt_template.format(
            context=ctx["context"],
            question=question,
        )

        try:
            answer = self.llm_client.generate(prompt)

        except Exception as exc:
            logger.exception("Erreur lors de la génération LLM: %s", exc)
            answer = "Erreur lors de la génération de la réponse."

        return {
            "answer": answer.strip(),
            "context": ctx["context"],
            "sources": ctx["sources"],
            "raw_prompt": prompt,
            "llm_info": self.llm_client.info(),
        }
