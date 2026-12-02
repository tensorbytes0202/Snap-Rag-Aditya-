# Storage architecture

Everything the RAG service persists to files goes through one interface, the
**ObjectStore** (`rag-service/app/storage/`). Today the only backend is a local
folder (`STORAGE_BACKEND=local`). **Cloudflare R2 is not implemented or
activated**; the interface is the boundary where it will be added.

## ObjectStore

```
get(key) -> (data, etag) | None        head(key)             list(prefix)
put(key, data, if_none_match=True)     create-only: never overwrites
put(key, data, if_match=etag)          compare-and-swap
delete(key)   delete_prefix("a/b/")    copy(src, dst)
```

* A key is `/`-separated segments of `A-Za-z0-9._=-`; `..`, empty segments,
  backslashes, spaces and anything else are rejected (`InvalidKey`).
* A write is atomic: readers see the old object or the new one, never half.
* Errors are distinct and never turned into "empty": `StorageUnavailable`
  (try again), `StorageDenied` (permissions), `StorageCorrupted` (data exists
  but cannot be trusted), `PreconditionFailed` (a conditional write lost).
  The API answers 503 for the first two and 500 (no details) for the third.
* `LocalStore` is single-process (one lock). Running several instances needs
  the R2 backend.

On top of it:

| Module | Purpose |
|---|---|
| `storage/jsonl.py` | append-only logs. Each record has an event id `eid`; an append re-reads the log, skips if its `eid` is already there, and writes with compare-and-swap. A write that succeeded but whose reply was lost is therefore never duplicated. Unreadable lines are reported (warning with line numbers, metric), never dropped silently. |
| `storage/jsonobj.py` | small JSON documents (registries, counters) updated with compare-and-swap; an optional operation id makes a non-idempotent change (a counter) safe to retry. |
| `storage/integrity.py` | independent snapshot verification (below). |

## What is stored where

| Data | Object key | Notes |
|---|---|---|
| Uploaded PDF | `documents/<owner>/<name hash>/source.pdf` | replaced atomically on re-upload |
| BM25 index | `documents/<owner>/<name hash>/bm25.pkl` | staged under `bm25.staged-<id>.pkl`, then published; a failed re-index leaves the old one |
| Document registry | `document_registry_v2.json` | key `<owner>/<filename>` |
| Active documents | `active_documents_v2.json` | user id -> filename of one of their own documents |
| Guest usage | `usage.json` | atomic counters, same format as before |
| Conversation log | `chats/<owner>/<chat id>.jsonl` | one turn per line |
| Memory | `memory/<owner>/<chat id>/` | `snapshot_NNN_<hash12>.json`, `cqm.jsonl`, `state.jsonl` |

`<owner>` is `owner_key(user_id)`, a hash of the user id from the verified JWT;
`<name hash>` is a hash of the filename (filenames may hold spaces, unicode or
characters a key must not). Every key is built from validated parts only, and a
missing or malformed owner raises rather than falling back to a shared place.
With the local backend the root is `STORAGE_DIR`, so `chats/` and `memory/`
keep the layout they always had and older data is read in place.

### Deliberately left on the local filesystem

| What | Why |
|---|---|
| `STORAGE_DIR/tmp/` (uploads being processed) | scratch space, deleted after use; the extractor needs a real file |
| Embedding and reranker model caches | managed by the model libraries |
| Logs | stdout / logging |
| Benchmark folders (`benchmarks/results`, `MEMORY_ROOT` copies) | research tooling, not service state |

## Snapshots and integrity

A snapshot's `state_hash` is the sha256 of its canonical body (`seq`,
`from_turn`, `to_turn`, `prev_hash`, `facets`), and `prev_hash` is the previous
snapshot's `state_hash`: each snapshot pins the whole chain before it.

* **Create-only.** A snapshot is written with `if_none_match`; an existing
  object is never overwritten. Saving the same bytes again is a no-op (so a retry
  after a lost reply is safe); different bytes under the same name raise.
* **Verified on write** (always): the snapshot's own hash and that it extends
  the chat's existing chain, else it is refused.
* **Verified on read** (`SNAPSHOT_VERIFY_ON_READ`, default on): hash of every
  snapshot, file name vs content, contiguous `seq`, a first snapshot without a
  parent, every other pointing at the one before. Unreadable JSON, a missing
  parent or a broken hash raise `StorageCorrupted`; memory is then skipped for
  that turn rather than built from damaged data.
* `integrity.py` re-implements the rules independently of the snapshot engine;
  a test asserts the two agree.
* Not covered by the hash, hence not detectable by it: `meta`, `created_at`,
  `exemplars_used`.

## Legacy compatibility

Before documents were owner-scoped, the registry was keyed by filename alone
(`document_registry.json`), PDFs lived in `raw/<filename>` and indexes in
`bm25_indexes/<filename>.pkl`, and some Qdrant vectors carry no `owner_key`.

* The application **never reads or writes** the old registry, `raw/` or
  `bm25_indexes/`; their records have no verified owner, so no user can reach
  them. Nothing is deleted, moved or assigned an owner automatically.
* `chats/` and `memory/` are unchanged in layout and are read in place by the
  user whose id hashes to their owner key.
* `active_documents.json` (old) is not touched; the new one is
  `active_documents_v2.json`. `usage.json` continues in place.
* **Migration preview** (read-only, writes nothing):

  ```
  python -m app.tools.legacy_preview            # human summary
  python -m app.tools.legacy_preview --json     # full report
  python -m app.tools.legacy_preview --check-vectors   # also counts Qdrant points without owner_key
  ```

  For every old document it shows the recorded uploader (`ownership_recorded_not_applied`
  or `UNRESOLVED`), whether its files still exist, and the log and snapshot-chain
  health of each owner key. Records whose owner cannot be established are listed,
  not guessed. **There is no migration command yet**; it will be explicit, opt-in,
  and reviewed before it exists.

## Future R2 boundary

`get_store()` / `get_chat_store()` (in `app/storage/__init__.py`) are the only
places that choose a backend. An R2 backend would implement the same
`ObjectStore` methods over an S3 client (conditional writes via
`If-None-Match` / `If-Match`), keep the keys above under a prefix, and be
selected with `STORAGE_BACKEND=r2`. Until then that value raises
`NotImplementedError`. Moving the registry and usage counters to PostgreSQL,
BM25 versioning and asynchronous ingestion are separate, later phases.
