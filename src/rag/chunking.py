"""Document loading and chunking utilities for the Kutch Salt Workers sample corpus."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List


DEFAULT_DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_documents"


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk extracted from a source document."""

    chunk_id: str
    source: str
    text: str
    word_count: int


def split_text_into_chunks(
    text: str,
    source: str,
    max_words: int = 80,
    overlap_words: int = 15,
) -> List[DocumentChunk]:
    """Split text by paragraphs first, then apply sliding word-window chunking if needed."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[DocumentChunk] = []
    idx = 1

    for para in paragraphs:
        words = para.split()
        if len(words) <= max_words:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{Path(source).stem}::c{idx}",
                    source=source,
                    text=para,
                    word_count=len(words),
                )
            )
            idx += 1
        else:
            step = max(1, max_words - overlap_words)
            for start in range(0, len(words), step):
                window = words[start : start + max_words]
                if not window:
                    break
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{Path(source).stem}::c{idx}",
                        source=source,
                        text=" ".join(window),
                        word_count=len(window),
                    )
                )
                idx += 1
                if start + max_words >= len(words):
                    break
    return chunks


def load_sample_corpus_chunks(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    max_words: int = 80,
) -> List[DocumentChunk]:
    """Load and chunk all `.txt` files in `docs_dir`."""
    all_chunks: List[DocumentChunk] = []
    for path in sorted(docs_dir.glob("*.txt")):
        content = path.read_text(encoding="utf-8")
        all_chunks.extend(split_text_into_chunks(content, source=path.name, max_words=max_words))
    return all_chunks


def load_benchmark_qa(docs_dir: Path = DEFAULT_DOCS_DIR) -> List[Dict[str, object]]:
    """Load predefined ground-truth Q&A items for live RAG testing."""
    qa_path = docs_dir / "benchmark_qa.json"
    return json.loads(qa_path.read_text(encoding="utf-8"))
