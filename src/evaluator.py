# ...existing code...
from typing import List, Union, Iterable, Dict, Any, Optional
import re
import string
import logging

logger = logging.getLogger(__name__)


def _normalize_answer(s: str) -> str:
    """Lower, remove punctuation/articles/extra whitespace."""
    if s is None:
        return ""
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s


def exact_match(pred: str, gold: str) -> int:
    return int(_normalize_answer(pred) == _normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p_tokens = _normalize_answer(pred).split()
    g_tokens = _normalize_answer(gold).split()
    if not p_tokens and not g_tokens:
        return 1.0
    if not p_tokens or not g_tokens:
        return 0.0
    common = {}
    for t in p_tokens:
        common[t] = common.get(t, 0) + 1
    match = 0
    for t in g_tokens:
        if common.get(t, 0) > 0:
            match += 1
            common[t] -= 1
    if match == 0:
        return 0.0
    precision = match / len(p_tokens)
    recall = match / len(g_tokens)
    return 2 * precision * recall / (precision + recall)


class Evaluator:
    """
    Minimal evaluator for RAG outputs.

    Usage:
      ev = Evaluator()
      results = ev.evaluate_dataset(preds, refs)  # refs may be list[str] or list[list[str]]
      stats = ev.aggregate(results)
    """

    @staticmethod
    def _get_refs(ref: Union[str, Iterable[str]]) -> List[str]:
        if isinstance(ref, str):
            return [ref]
        return list(ref)

    def evaluate_pair(self, pred: str, ref: Union[str, Iterable[str]]) -> Dict[str, Any]:
        refs = self._get_refs(ref)
        ems = [exact_match(pred, r) for r in refs]
        f1s = [f1_score(pred, r) for r in refs]
        # best-match strategy (max over references)
        best_idx = int(max(range(len(refs)), key=lambda i: (ems[i], f1s[i])))
        return {
            "prediction": pred,
            "references": refs,
            "exact_match": ems[best_idx],
            "f1": f1s[best_idx],
            "best_reference": refs[best_idx],
        }

    def evaluate_dataset(
        self,
        preds: List[str],
        refs: List[Union[str, Iterable[str]]],
    ) -> List[Dict[str, Any]]:
        if len(preds) != len(refs):
            raise ValueError("preds and refs must have same length")
        results = []
        for p, r in zip(preds, refs):
            results.append(self.evaluate_pair(p, r))
        return results

    def aggregate(self, results: List[Dict[str, Any]]) -> Dict[str, float]:
        if not results:
            return {"exact_match": 0.0, "f1": 0.0, "n": 0}
        em = float(sum(r["exact_match"] for r in results)) / len(results) * 100.0
        f1 = float(sum(r["f1"] for r in results)) / len(results) * 100.0
        return {"exact_match": em, "f1": f1, "n": len(results)}

    def evaluate_rag(
        self,
        rag: Any,
        dataset: Iterable[Dict[str, Any]],
        query_key: str = "question",
        ref_key: str = "answer",
        top_k: int = 5,
        max_chars: Optional[int] = 1000,
        **rag_kwargs,
    ) -> Dict[str, Any]:
        """
        Evaluate a RAG instance over a dataset of dicts containing at least the query and reference.

        Each item: {query_key: str, ref_key: str or [str], ...}
        Returns per-sample results and aggregate metrics.
        """
        preds = []
        refs = []
        items = list(dataset)
        for item in items:
            q = item[query_key]
            ref = item[ref_key]
            try:
                out = rag.answer(q, top_k=top_k, max_chars=max_chars, **rag_kwargs)
                pred = out.get("answer", "")
            except Exception as e:
                logger.exception("RAG generation failed for query=%s: %s", q, e)
                pred = ""
            preds.append(pred)
            refs.append(ref)
        per_sample = self.evaluate_dataset(preds, refs)
        agg = self.aggregate(per_sample)
        return {"per_sample": per_sample, "aggregate": agg}

    @staticmethod
    def print_summary(agg: Dict[str, Any]):
        print(f"n = {agg.get('n', 0)} | EM = {agg.get('exact_match', 0):.2f}% | F1 = {agg.get('f1', 0):.2f}% ")