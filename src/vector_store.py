import re

import numpy as np
import faiss

# Multilingual: retrieves for non-English questions (e.g. Arabic) over English/German manuals.
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def build_faiss_index(chunks, embedding_model):
    if not chunks:
        raise ValueError("No readable text chunks to index.")
    texts = [chunk["text"] if isinstance(chunk, dict) else chunk for chunk in chunks]
    embeddings = embedding_model.encode(texts, normalize_embeddings=True)
    embeddings_np = np.array(embeddings).astype("float32")

    dimension = embeddings_np.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_np)

    return index


# Words too common to signal relevance; everything else must match as a whole word.
STOPWORDS = {"a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "in", "is", "it",
             "my", "of", "on", "or", "the", "to", "what", "when", "where", "which", "who", "with"}


def tokenize(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def bm25_scores(question, texts, k1=1.5, b=0.75):
    """Okapi BM25 keyword score of every text; finds exact terms (names, codes) embeddings miss."""
    docs = [tokenize(t) for t in texts]
    avg_len = sum(map(len, docs)) / max(1, len(docs)) or 1
    scores = np.zeros(len(docs))
    words = tokenize(question)
    # Also try joined pairs: the question's "Master Code" is "MasterCode" in the manual.
    for term in set(words + [a + b for a, b in zip(words, words[1:])]):
        df = sum(term in d for d in docs)
        if not df:
            continue
        idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            tf = d.count(term)
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
    return scores


def retrieve_chunks(question, chunks, index, embedding_model, top_k=5, context=""):
    """Hybrid search: fuse the meaning (FAISS) and keyword (BM25) rankings by reciprocal rank.

    context, e.g. the previous question, adds rankings for a follow-up like "and how do I reset it?".
    """
    if not question.strip() or not chunks or top_k <= 0 or index.ntotal == 0:
        return []
    if index.ntotal != len(chunks):
        raise ValueError("The index and chunk list must describe the same document.")
    texts = [chunk["text"] if isinstance(chunk, dict) else chunk for chunk in chunks]
    queries = [question] + ([f"{context} {question}"] if context.strip() else [])
    embeddings = np.array(embedding_model.encode(queries, normalize_embeddings=True)).astype("float32")
    _, dense = index.search(embeddings, k=len(chunks))
    rankings = [list(row) for row in dense]
    for query in queries:
        keyword = bm25_scores(query, texts)
        rankings.append([i for i in np.argsort(-keyword, kind="stable") if keyword[i] > 0])

    fused = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            if idx >= 0:
                fused[int(idx)] = fused.get(int(idx), 0) + 1 / (60 + rank)  # 60: the usual RRF constant
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [{
        "chunk": texts[idx],
        "filename": chunks[idx].get("filename") if isinstance(chunks[idx], dict) else None,
        "page": chunks[idx].get("page") if isinstance(chunks[idx], dict) else None,
        "score": fused[idx],
        "source_id": f"S{number}",
    } for number, idx in enumerate(best, start=1)]
