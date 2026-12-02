"""Whose documents the benchmarks search.

Documents are scoped by owner (see app.core.identity). The benchmark PDFs were
indexed by the user below, so every benchmark searches that user's documents;
set BENCHMARK_DOC_OWNER to use another user's. Vectors indexed before owner
scoping existed carry no owner key and need the (separate) backfill first.
"""

import os

from app.core.identity import owner_key

DOC_OWNER_USER = os.getenv("BENCHMARK_DOC_OWNER", "dev-user")
DOC_OWNER_KEY = owner_key(DOC_OWNER_USER)
