"""Answer evaluation utilities comparing LLM outputs to ground-truth answers."""

from dataclasses import dataclass
import re
from typing import List


def _normalize_tokens(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [tok for tok in cleaned.split() if tok]


@dataclass(frozen=True)
class EvaluationResult:
    """Evaluation verdict for a single RAG response."""

    is_correct: bool
    matched_keywords: List[str]
    token_f1: float


def evaluate_answer(
    prediction: str,
    expected_answer: str,
    required_keywords: List[str],
) -> EvaluationResult:
    """Score a predicted answer using keyword coverage (exact fact check) and token F1."""
    pred_lower = prediction.lower().replace(",", "")
    matched = []
    for kw in required_keywords:
        kw_norm = kw.lower().replace(",", "")
        if kw_norm in pred_lower:
            matched.append(kw)

    # Pass if at least one numeric/fact variant matches when alternatives like ["3,200", "3200"] exist,
    # or all distinct concept keywords match.
    unique_norm_kws = {kw.lower().replace(",", "") for kw in required_keywords}
    matched_norm_kws = {kw.lower().replace(",", "") for kw in matched}
    is_correct = len(unique_norm_kws) > 0 and unique_norm_kws.issubset(matched_norm_kws)

    pred_tokens = _normalize_tokens(prediction)
    exp_tokens = _normalize_tokens(expected_answer)
    if not pred_tokens or not exp_tokens:
        f1 = 0.0
    else:
        common = set(pred_tokens) & set(exp_tokens)
        if not common:
            f1 = 0.0
        else:
            prec = len(common) / len(pred_tokens)
            rec = len(common) / len(exp_tokens)
            f1 = (2.0 * prec * rec) / (prec + rec)

    return EvaluationResult(
        is_correct=is_correct,
        matched_keywords=matched,
        token_f1=f1,
    )
