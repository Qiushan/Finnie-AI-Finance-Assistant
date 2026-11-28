import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).resolve().parent
KB = BASE / "knowledge"

ARTICLES_FILE = KB / "articles.json"
CHUNKS_FILE = KB / "chunks.json"
INDEX_FILE = KB / "finance.index"
META_FILE = KB / "index_meta.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None


def get_embedding_model():
    global _model

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def load_articles():
    with open(
        ARTICLES_FILE, "r", encoding="utf-8"
    ) as f:
        return json.load(f)


def source_hash():
    return hashlib.sha256(
        ARTICLES_FILE.read_bytes()
    ).hexdigest()


def create_chunks(articles, size=110, overlap=20):
    """
    Word-based chunking with overlapping context.
    """
    if not 0 <= overlap < size:
        raise ValueError("Invalid chunk overlap.")

    chunks = []

    for article in articles:
        words = article["content"].split()
        step = size - overlap

        for start in range(0, len(words), step):
            piece = words[start:start + size]

            if len(piece) < 15:
                continue

            chunks.append({
                "title": article["title"],
                "source": article["source"],
                "url": article["url"],
                "content": " ".join(piece),
                "chunk_number": start // step + 1
            })

    return chunks


def build_index():
    articles = load_articles()

    if not articles:
        raise ValueError("Knowledge base is empty.")

    chunks = create_chunks(articles)

    if not chunks:
        raise ValueError("No chunks could be created.")

    texts = [
        item["title"] + "\n" + item["content"]
        for item in chunks
    ]

    embeddings = get_embedding_model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=32,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings, dtype="float32"
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    KB.mkdir(exist_ok=True)

    CHUNKS_FILE.write_text(
        json.dumps(
            chunks, indent=2, ensure_ascii=False
        ),
        encoding="utf-8"
    )

    faiss.write_index(index, str(INDEX_FILE))

    META_FILE.write_text(
        json.dumps({
            "source_hash": source_hash(),
            "model": MODEL_NAME,
            "chunks": len(chunks),
            "articles": len(articles)
        }, indent=2),
        encoding="utf-8"
    )

    return len(articles), len(chunks)


def search_knowledge(query: str, top_k=3):
    if not query.strip():
        return []

    if not all(p.exists() for p in (
        INDEX_FILE, CHUNKS_FILE, META_FILE
    )):
        raise FileNotFoundError(
            "Missing index files. Run rag_tools.py."
        )

    metadata = json.loads(
        META_FILE.read_text(encoding="utf-8")
    )

    if metadata["source_hash"] != source_hash():
        raise ValueError(
            "Knowledge base changed. Rebuild the index."
        )

    chunks = json.loads(
        CHUNKS_FILE.read_text(encoding="utf-8")
    )

    index = faiss.read_index(str(INDEX_FILE))

    if index.ntotal != len(chunks):
        raise ValueError("Index and chunks do not match.")

    vector = get_embedding_model().encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    vector = np.asarray(vector, dtype="float32")

    scores, indices = index.search(
        vector,
        min(len(chunks), max(top_k * 5, 10))
    )

    results = []
    seen_urls = set()

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        item = chunks[int(idx)]

        # Starting threshold; calibrate against test questions.
        if float(score) < 0.20:
            continue

        if item["url"] in seen_urls:
            continue

        seen_urls.add(item["url"])

        result = item.copy()
        result["similarity"] = float(score)
        results.append(result)

        if len(results) >= top_k:
            break

    return results


if __name__ == "__main__":
    articles, chunks = build_index()

    print(f"Indexed {articles} source articles.")
    print(f"Created {chunks} searchable chunks.")
