# src/decision.py
from typing import Optional, Dict, Any, Iterable
import logging
import re

from .evaluator import Evaluator
from .llm_client import LLMClient

logger = logging.getLogger(__name__)


class Decision:
    """
    Module de décision post-RAG.

    Responsabilités :
    1. Décider si une réponse est acceptable
    2. Identifier les cas de contexte insuffisant
    3. (Optionnel) déclencher une self-critique via LLM
    """

    def __init__(
        self,
        evaluator: Optional[Evaluator] = None,
        critic_prompt: Optional[str] = None,
    ):
        self.evaluator = evaluator or Evaluator()
        self.critic_prompt = critic_prompt or (
            "Vérifie si la réponse suivante est correcte par rapport au contexte.\n\n"
            "Réponse:\n{answer}\n\nContexte:\n{context}\n\n"
            "Réponds strictement avec :\n"
            "VERDICT: CORRECT ou INCORRECT\n"
            "Si INCORRECT, ajoute : REVISED_ANSWER: <texte>"
        )

    # --------------------------------------------------
    # 1️⃣ Décision AVEC références (supervisée)
    # --------------------------------------------------

    def decide_with_references(
        self,
        prediction: str,
        references: Iterable[str],
        f1_accept: float = 0.9,
        f1_review: float = 0.6,
    ) -> Dict[str, Any]:
        pair = self.evaluator.evaluate_pair(prediction, references)

        if pair["exact_match"] == 1 or pair["f1"] >= f1_accept:
            decision = "accept"
        elif pair["f1"] >= f1_review:
            decision = "review"
        else:
            decision = "refine"

        return {
            "decision": decision,
            "exact_match": pair["exact_match"],
            "f1": pair["f1"],
            "best_reference": pair["best_reference"],
        }

    # --------------------------------------------------
    # 2️⃣ Décision SANS références (heuristique)
    # --------------------------------------------------

    def decide_without_references(
        self,
        sources: Iterable[Dict[str, Any]],
        min_avg_sim: float = 0.2,
        review_sim: float = 0.4,
    ) -> Dict[str, Any]:
        srcs = list(sources)

        if not srcs:
            return {"decision": "insufficient_context", "avg_sim": None}

        sims = [s.get("sim_to_query", 0.0) for s in srcs]
        avg_sim = sum(sims) / len(sims)

        if avg_sim < min_avg_sim:
            decision = "insufficient_context"
        elif avg_sim < review_sim:
            decision = "review"
        else:
            decision = "accept"

        return {"decision": decision, "avg_sim": avg_sim}

    # --------------------------------------------------
    # 3️⃣ Self-critique LLM (optionnelle)
    # --------------------------------------------------

    def self_critique(
        self,
        llm: LLMClient,
        answer: str,
        context: str,
        max_new_tokens: int = 128,
    ) -> Dict[str, Any]:
        prompt = self.critic_prompt.format(answer=answer, context=context)
        raw = llm.generate(prompt, max_new_tokens=max_new_tokens)

        verdict_match = re.search(r"VERDICT\s*:\s*(CORRECT|INCORRECT)", raw, re.I)
        revised_match = re.search(r"REVISED_ANSWER\s*:\s*(.*)", raw, re.I | re.S)

        return {
            "verdict": verdict_match.group(1).upper() if verdict_match else "UNKNOWN",
            "revised_answer": revised_match.group(1).strip() if revised_match else None,
            "raw": raw,
        }

    # --------------------------------------------------
    # 4️⃣ Point d’entrée principal
    # --------------------------------------------------

    def decide(
        self,
        rag_output: Dict[str, Any],
        references: Optional[Iterable[str]] = None,
        llm: Optional[LLMClient] = None,
        enable_self_critique: bool = False,
    ) -> Dict[str, Any]:
        answer = rag_output.get("answer", "")
        sources = rag_output.get("sources", [])
        context = rag_output.get("context", "")

        if references is not None:
            result = self.decide_with_references(answer, references)
        else:
            result = self.decide_without_references(sources)

        if enable_self_critique and llm and result["decision"] in {"review", "refine"}:
            critique = self.self_critique(llm, answer, context)
            result["self_critique"] = critique

            if critique["verdict"] == "INCORRECT" and critique["revised_answer"]:
                result["decision"] = "refine"
                result["revised_answer"] = critique["revised_answer"]

        return result
