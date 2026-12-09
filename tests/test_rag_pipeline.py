"""Unit tests for the offline chunking, TF-IDF retrieval, prompting, and evaluation modules."""

from types import SimpleNamespace
import pytest

from src.rag.chunking import load_benchmark_qa, load_sample_corpus_chunks
from src.rag.evaluator import evaluate_answer
from src.rag.llm_client import call_llm, resolve_api_key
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


def test_resolve_api_key_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key-123")
    assert resolve_api_key("openai") == "env-key-123"
    assert resolve_api_key("openai", explicit_key="  explicit-999 ") == "explicit-999"

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert resolve_api_key("anthropic") is None


def test_call_llm_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="No API key found"):
        call_llm("openai", "sys", "user")


def test_call_llm_providers_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Mock OpenAI
    class FakeOpenAIClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="INR 485 per metric ton"))],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=12),
            )

    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAIClient)
    res_oai = call_llm("openai", "sys", "user", api_key="test-oai")
    assert res_oai.provider == "openai"
    assert res_oai.text == "INR 485 per metric ton"
    assert res_oai.input_tokens == 120
    assert res_oai.output_tokens == 12

    # 2. Mock Anthropic
    class FakeAnthropicClient:
        def __init__(self, api_key: str) -> None:
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **kwargs):
            return SimpleNamespace(
                content=[SimpleNamespace(text="15 percent")],
                usage=SimpleNamespace(input_tokens=140, output_tokens=8),
            )

    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropicClient)
    res_ant = call_llm("anthropic", "sys", "user", api_key="test-ant")
    assert res_ant.provider == "anthropic"
    assert res_ant.text == "15 percent"
    assert res_ant.input_tokens == 140
    assert res_ant.output_tokens == 8

    # 3. Mock Google Gemini
    class FakeGeminiClient:
        def __init__(self, api_key: str) -> None:
            self.models = SimpleNamespace(generate_content=self._generate)

        def _generate(self, **kwargs):
            return SimpleNamespace(
                text="12:30 to 15:30 IST",
                usage_metadata=SimpleNamespace(prompt_token_count=110, candidates_token_count=10),
            )

    from google import genai
    monkeypatch.setattr(genai, "Client", FakeGeminiClient)
    res_gem = call_llm("gemini", "sys", "user", api_key="test-gem")
    assert res_gem.provider == "gemini"
    assert res_gem.text == "12:30 to 15:30 IST"
    assert res_gem.input_tokens == 110
    assert res_gem.output_tokens == 10

