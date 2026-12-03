from langsmith import traceable


def _document(chunk):
    metadata = chunk.get("metadata") or {}
    return (
        chunk.get("document")
        or chunk.get("document_name")
        or metadata.get("document")
        or metadata.get("document_name")
    )


def candidate_identity(chunk):
    """Keep distinct chunks/pages separate while matching the same chunk across indexes."""

    document = _document(chunk)
    chunk_id = chunk.get("chunk_id")
    if chunk_id:
        return ("chunk", document, chunk_id)
    return (
        "fallback",
        document,
        chunk.get("page"),
        chunk.get("parent_id"),
        chunk.get("child_id"),
        chunk.get("text", ""),
    )


def _record_source(chunk, source):
    sources = list(chunk.get("retrieval_sources") or [])
    retrieval_type = chunk.get("retrieval_type")
    if retrieval_type:
        sources.append(retrieval_type)
    sources.append(source)
    return list(dict.fromkeys(sources))


@traceable(name="rrf_fusion", run_type="chain")
def rrf_fusion(
    dense_chunks,
    bm25_chunks,
    k=60
):

    scores = {}
    objects = {}

    # =====================================================
    # Dense Retrieval
    # =====================================================

    for rank, chunk in enumerate(dense_chunks):

        key = candidate_identity(chunk)

        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)

        objects[key] = dict(chunk)
        objects[key]["retrieval_sources"] = _record_source(chunk, "dense")

    # =====================================================
    # BM25 Retrieval
    # =====================================================

    for rank, chunk in enumerate(bm25_chunks):

        key = candidate_identity(chunk)

        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)

        if key in objects:

            # Merge metadata
            sources = list(objects[key].get("retrieval_sources") or [])
            objects[key].update(chunk)
            objects[key]["retrieval_sources"] = list(dict.fromkeys(
                [*sources, *_record_source(chunk, "bm25")]
            ))

        else:

            objects[key] = dict(chunk)
            objects[key]["retrieval_sources"] = _record_source(chunk, "bm25")

    # =====================================================
    # Add RRF Score
    # =====================================================

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    fused = []

    for identity, score in ranked:

        chunk = objects[identity]

        chunk["rrf_score"] = score

        fused.append(chunk)

    return fused