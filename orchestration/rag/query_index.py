from functools import lru_cache
from orchestration.rag.build_index import build_index, tokenize_text
import json
import os
from pathlib import Path


@lru_cache(maxsize=4)
def _cached_index(source_dir: str) -> dict[str, object]:
    return build_index(source_dir)


def _get_retrieval_backend() -> str:
    return os.getenv("RETRIEVAL_BACKEND", "auto").strip().lower()


def _get_faiss_paths() -> tuple[Path, Path]:
    return (
        Path(os.getenv("FAISS_INDEX_PATH", "artifacts/faiss/sop.index")),
        Path(os.getenv("FAISS_METADATA_PATH", "artifacts/faiss/sop.metadata.json")),
    )


def _try_import_faiss_dependencies():
    try:
        import faiss  # type: ignore
        import numpy as np
    except ImportError:
        return None, None
    return faiss, np


def _vectorize_tokens(tokens: list[str], dimensions: int = 256) -> list[float]:
    vector = [0.0] * dimensions
    for token in tokens:
        bucket = hash(token) % dimensions
        vector[bucket] += 1.0
    norm = sum(value * value for value in vector) ** 0.5
    if norm <= 0:
        return vector
    return [value / norm for value in vector]


def _load_or_build_faiss_index(source_dir: str):
    faiss, np = _try_import_faiss_dependencies()
    if faiss is None or np is None:
        return None

    index_path, metadata_path = _get_faiss_paths()
    if index_path.exists() and metadata_path.exists():
        try:
            index = faiss.read_index(str(index_path))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            return index, metadata
        except Exception:
            pass

    keyword_index = _cached_index(source_dir)
    entries = list(keyword_index.get("entries", []))
    if not entries:
        return None

    vectors = np.array([
        _vectorize_tokens(list(entry.get("tokens", []))) for entry in entries
    ], dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    metadata_path.write_text(
        json.dumps(
            {
                "documents_indexed": int(keyword_index.get("documents_indexed", 0)),
                "chunks_indexed": int(keyword_index.get("chunks_indexed", 0)),
                "entries": entries,
            }
        ),
        encoding="utf-8",
    )
    return index, {
        "documents_indexed": int(keyword_index.get("documents_indexed", 0)),
        "chunks_indexed": int(keyword_index.get("chunks_indexed", 0)),
        "entries": entries,
    }


def _query_faiss_index(query: str, source_dir: str, top_k: int) -> dict[str, object] | None:
    loaded = _load_or_build_faiss_index(source_dir)
    faiss, np = _try_import_faiss_dependencies()
    if loaded is None or faiss is None or np is None:
        return None

    index, metadata = loaded
    query_vector = np.array([_vectorize_tokens(tokenize_text(query))], dtype="float32")
    scores, indices = index.search(query_vector, max(top_k, 0))

    matches: list[dict[str, object]] = []
    entries = list(metadata.get("entries", []))
    for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
        if idx < 0 or idx >= len(entries) or score <= 0:
            continue
        entry = entries[idx]
        matches.append(
            {
                "document_id": entry.get("document_id"),
                "source": entry.get("source"),
                "title": entry.get("title"),
                "content": entry.get("content"),
                "score": float(score),
            }
        )

    return {
        "query": query,
        "match": matches[0]["content"] if matches else "No relevant SOP context found.",
        "matches": matches,
        "documents_indexed": int(metadata.get("documents_indexed", 0)),
        "chunks_indexed": int(metadata.get("chunks_indexed", 0)),
    }


def _score_match(query_tokens: list[str], candidate_tokens: list[str]) -> float:
    if not query_tokens or not candidate_tokens:
        return 0.0
    query_set = set(query_tokens)
    candidate_set = set(candidate_tokens)
    overlap = query_set & candidate_set
    if not overlap:
        return 0.0
    precision = len(overlap) / len(query_set)
    recall = len(overlap) / len(candidate_set)
    return (2 * precision * recall) / max(precision + recall, 1e-8)


def query_index(query: str, source_dir: str = "docs", top_k: int = 3) -> dict[str, object]:
    backend = _get_retrieval_backend()
    if backend in {"faiss", "auto"}:
        faiss_result = _query_faiss_index(query, source_dir=source_dir, top_k=top_k)
        if faiss_result is not None and faiss_result.get("matches"):
            return faiss_result

    query_tokens = tokenize_text(query)
    index = _cached_index(source_dir)
    matches: list[dict[str, object]] = []

    for entry in index.get("entries", []):
        score = _score_match(query_tokens, list(entry.get("tokens", [])))
        if score <= 0:
            continue
        matches.append(
            {
                "document_id": entry.get("document_id"),
                "source": entry.get("source"),
                "title": entry.get("title"),
                "content": entry.get("content"),
                "score": float(score),
            }
        )

    matches.sort(key=lambda match: (float(match["score"]), str(match["title"])), reverse=True)
    top_matches = matches[: max(top_k, 0)]
    return {
        "query": query,
        "match": top_matches[0]["content"] if top_matches else "No relevant SOP context found.",
        "matches": top_matches,
        "documents_indexed": int(index.get("documents_indexed", 0)),
        "chunks_indexed": int(index.get("chunks_indexed", 0)),
    }


if __name__ == "__main__":
    print(query_index("deep scratch on aluminum casing"))
