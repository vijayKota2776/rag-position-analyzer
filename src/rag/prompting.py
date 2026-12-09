"""Prompt builders for standard vs. quote-evidence RAG strategies."""

from typing import Dict, List
from src.rag.retrieval import RetrievedChunk


def estimate_tokens(text: str) -> int:
    """Rough word-to-token estimate (~1.33 tokens per word) when tokenizer isn't invoked."""
    return max(1, int(round(len(text.split()) * 1.33)))


def build_rag_prompt(
    question: str,
    chunks: List[RetrievedChunk],
    quote_evidence: bool = False,
) -> Dict[str, str]:
    """Build system and user prompts for standard (V0/V1/V2) or quote-first (V3) RAG."""
    context_blocks = []
    for idx, item in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Chunk {idx} | Source: {item.chunk.source}]\n{item.chunk.text}"
        )
    joined_context = "\n\n".join(context_blocks)

    if quote_evidence:
        system_prompt = (
            "You are a precise research assistant for the Kutch Salt Workers Co-operative Federation. "
            "Answer ONLY using the provided context chunks. First quote the exact supporting sentence "
            "verbatim under 'Supporting Quote:', then give a concise final answer under 'Answer:'."
        )
    else:
        system_prompt = (
            "You are a precise research assistant for the Kutch Salt Workers Co-operative Federation. "
            "Answer the question concisely using ONLY the provided context chunks."
        )

    user_prompt = (
        f"Context:\n{joined_context}\n\n"
        f"Question: {question}\n"
    )
    return {
        "system": system_prompt,
        "user": user_prompt,
        "estimated_prompt_tokens": str(estimate_tokens(system_prompt + " " + user_prompt)),
    }
