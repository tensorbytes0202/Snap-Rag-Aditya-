"""Pluggable inference back-ends (LLM, embeddings, reranker).

The old entry points (`llm_provider.chat`, `get_embedding_model`,
`get_cross_encoder`) keep their signatures and delegate here, so the protected
research modules need no change. Defaults reproduce the original behaviour.
"""
