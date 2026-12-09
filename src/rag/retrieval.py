"""Offline TF-IDF retriever and position-manipulation utilities."""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.rag.chunking import DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its similarity score."""

    chunk: DocumentChunk
    score: float
    is_gold: bool = False


class LocalTfidfRetriever:
    """Lightweight offline TF-IDF retriever over DocumentChunk objects."""

    def __init__(self, chunks: List[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build retriever from empty chunk list.")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        gold_hint: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Return top_k chunks ranked by TF-IDF cosine similarity."""
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        ranked_indices = np.argsort(-sims)[: min(top_k, len(self.chunks))]

        results: List[RetrievedChunk] = []
        for idx in ranked_indices:
            ch = self.chunks[int(idx)]
            is_gold = bool(gold_hint and gold_hint.lower() in ch.text.lower())
            results.append(RetrievedChunk(chunk=ch, score=float(sims[int(idx)]), is_gold=is_gold))
        return results


def place_gold_chunk_at_position(
    retrieved: List[RetrievedChunk],
    target_position: int,
    total_slots: int = 10,
    gold_hint: Optional[str] = None,
    fallback_corpus: Optional[List[DocumentChunk]] = None,
) -> List[RetrievedChunk]:
    """Arrange `total_slots` chunks placing the gold chunk at 1-indexed `target_position`."""
    if not 1 <= target_position <= total_slots:
        raise ValueError(f"target_position must be between 1 and {total_slots}.")

    gold_item: Optional[RetrievedChunk] = None
    distractors: List[RetrievedChunk] = []

    for item in retrieved:
        if gold_item is None and (
            item.is_gold or (gold_hint and gold_hint.lower() in item.chunk.text.lower())
        ):
            gold_item = RetrievedChunk(chunk=item.chunk, score=item.score, is_gold=True)
        else:
            distractors.append(RetrievedChunk(chunk=item.chunk, score=item.score, is_gold=False))

    # If gold chunk wasn't in top_k, pull it from fallback_corpus if available
    if gold_item is None and fallback_corpus and gold_hint:
        for ch in fallback_corpus:
            if gold_hint.lower() in ch.text.lower():
                gold_item = RetrievedChunk(chunk=ch, score=1.0, is_gold=True)
                break

    # Pad distractors from fallback_corpus if corpus has additional non-gold chunks
    if fallback_corpus:
        seen_ids = {d.chunk.chunk_id for d in distractors}
        if gold_item:
            seen_ids.add(gold_item.chunk.chunk_id)
        for ch in fallback_corpus:
            if len(distractors) >= total_slots - (1 if gold_item else 0):
                break
            if ch.chunk_id not in seen_ids:
                distractors.append(RetrievedChunk(chunk=ch, score=0.0, is_gold=False))
                seen_ids.add(ch.chunk_id)

    distractors = distractors[: total_slots - (1 if gold_item else 0)]
    if gold_item is None:
        return distractors[:total_slots]

    arranged: List[RetrievedChunk] = []
    d_idx = 0
    for pos in range(1, total_slots + 1):
        if gold_item is not None and (pos == target_position or d_idx >= len(distractors)):
            arranged.append(gold_item)
            gold_item = None
        elif d_idx < len(distractors):
            arranged.append(distractors[d_idx])
            d_idx += 1
    return arranged[:total_slots]


def reorder_u_shaped(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """Reorder ranked chunks (V2): strongest placed alternately at beginning and end."""
    if len(chunks) <= 2:
        return list(chunks)
    left: List[RetrievedChunk] = []
    right: List[RetrievedChunk] = []
    for idx, ch in enumerate(chunks):
        if idx % 2 == 0:
            left.append(ch)
        else:
            right.insert(0, ch)
    return left + right
