"""Unit tests for the offline chunking, TF-IDF retrieval, prompting, and evaluation modules."""

from src.rag.chunking import load_benchmark_qa, load_sample_corpus_chunks
from src.rag.evaluator import evaluate_answer
from src.rag.prompting import build_rag_prompt
from src.rag.retrieval import (
    LocalTfidfRetriever,
    place_gold_chunk_at_position,
    reorder_u_shaped,
)


def test_sample_corpus_loads_and_chunks() -> None:
    chunks = load_sample_corpus_chunks()
    qa_items = load_benchmark_qa()
    assert len(chunks) >= 10
    assert len(qa_items) == 5


def test_retrieval_and_gold_position_placement() -> None:
    chunks = load_sample_corpus_chunks()
    qa = load_benchmark_qa()[0]
    retriever = LocalTfidfRetriever(chunks)
    retrieved = retriever.retrieve(
        query=str(qa["question"]),
        top_k=10,
        gold_hint=str(qa["gold_snippet_hint"]),
    )
    assert len(retrieved) == 10

    for target_pos in (1, 6, 10):
        arranged = place_gold_chunk_at_position(
            retrieved=retrieved,
            target_position=target_pos,
            total_slots=10,
            gold_hint=str(qa["gold_snippet_hint"]),
            fallback_corpus=chunks,
        )
        assert len(arranged) == 10
        assert arranged[target_pos - 1].is_gold is True
        assert sum(1 for c in arranged if c.is_gold) == 1


def test_u_shaped_reordering_places_top_at_edges() -> None:
    chunks = load_sample_corpus_chunks()[:6]
    retriever = LocalTfidfRetriever(chunks)
    ranked = retriever.retrieve("salt piece-rate wage", top_k=6)
    reordered = reorder_u_shaped(ranked)
    assert len(reordered) == 6
    # Highest-ranked stays at start; second-highest moves to end
    assert reordered[0].chunk.chunk_id == ranked[0].chunk.chunk_id
    assert reordered[-1].chunk.chunk_id == ranked[1].chunk.chunk_id


def test_prompting_and_evaluator() -> None:
    chunks = load_sample_corpus_chunks()
    qa = load_benchmark_qa()[0]
    retriever = LocalTfidfRetriever(chunks)
    retrieved = retriever.retrieve(str(qa["question"]), top_k=4, gold_hint=str(qa["gold_snippet_hint"]))

    standard = build_rag_prompt(str(qa["question"]), retrieved, quote_evidence=False)
    quoted = build_rag_prompt(str(qa["question"]), retrieved, quote_evidence=True)
    assert "Supporting Quote:" in quoted["system"]
    assert "Supporting Quote:" not in standard["system"]

    good_eval = evaluate_answer(
        prediction="Workers receive INR 485 per metric ton of crystal salt.",
        expected_answer=str(qa["expected_answer"]),
        required_keywords=list(qa["required_keywords"]),
    )
    bad_eval = evaluate_answer(
        prediction="The weighbridge opens at 06:00 IST.",
        expected_answer=str(qa["expected_answer"]),
        required_keywords=list(qa["required_keywords"]),
    )
    assert good_eval.is_correct is True
    assert bad_eval.is_correct is False
