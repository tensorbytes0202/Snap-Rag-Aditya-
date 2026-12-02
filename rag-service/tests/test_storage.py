"""The object-store interface (LocalStore) and idempotent JSONL appends.

The contract tests take the store from the `store` fixture, so the R2 backend
can be added to its params later and must pass the same tests.
"""

import os
import threading

import pytest

from app.storage import (
    InvalidKey,
    LocalStore,
    PreconditionFailed,
    StorageUnavailable,
    get_store,
)
from app.storage import jsonl
from app.core.config import settings


@pytest.fixture(params=["local"])
def store(request, tmp_path):
    return LocalStore(str(tmp_path / "objects"))


# ---------- contract ----------

def test_a_missing_object_is_none_and_a_written_one_round_trips(store):
    assert store.get("a/b.txt") is None
    assert store.head("a/b.txt") is None

    etag = store.put("a/b.txt", b"hello")

    found = store.get("a/b.txt")
    assert found.data == b"hello" and found.etag == etag
    assert store.head("a/b.txt").size == 5


def test_the_etag_changes_with_the_content(store):
    first = store.put("k", b"one")
    second = store.put("k", b"two")

    assert first != second
    assert store.put("k", b"two") == second


def test_create_only_never_overwrites(store):
    store.put("snap/1.json", b"original", if_none_match=True)

    with pytest.raises(PreconditionFailed):
        store.put("snap/1.json", b"replacement", if_none_match=True)

    assert store.get("snap/1.json").data == b"original"


def test_compare_and_swap(store):
    etag = store.put("log", b"v1")

    store.put("log", b"v2", if_match=etag)

    with pytest.raises(PreconditionFailed):
        store.put("log", b"v3", if_match=etag)             # stale etag

    with pytest.raises(PreconditionFailed):
        store.put("missing", b"x", if_match="whatever")    # nothing to swap

    assert store.get("log").data == b"v2"


def test_conditions_are_mutually_exclusive(store):
    with pytest.raises(ValueError):
        store.put("k", b"x", if_none_match=True, if_match="e")


def test_delete_is_idempotent(store):
    store.put("a/b", b"x")

    assert store.delete("a/b") is True
    assert store.delete("a/b") is False
    assert store.get("a/b") is None


def test_delete_prefix_only_removes_that_folder(store):
    store.put("users/u1/chats/c1/turns", b"1")
    store.put("users/u1/chats/c1/cqm", b"2")
    store.put("users/u1/chats/c10/turns", b"3")        # a sibling, not a child
    store.put("users/u2/chats/c1/turns", b"4")         # another user

    assert store.delete_prefix("users/u1/chats/c1/") == 2
    assert store.delete_prefix("users/u1/chats/c1/") == 0      # idempotent

    assert [o.key for o in store.list("users/")] == ["users/u1/chats/c10/turns", "users/u2/chats/c1/turns"]


def test_list_is_sorted_and_scoped_to_the_prefix(store):
    for key in ("p/b", "p/a", "q/a", "p/sub/c"):
        store.put(key, b"x")

    assert [o.key for o in store.list("p/")] == ["p/a", "p/b", "p/sub/c"]
    assert store.list("none/") == []


def test_copy(store):
    store.put("src", b"data")

    store.copy("src", "dst", if_none_match=True)

    assert store.get("dst").data == b"data"

    with pytest.raises(PreconditionFailed):
        store.copy("src", "dst", if_none_match=True)


@pytest.mark.parametrize("key", [
    "", "/abs", "a//b", "../escape", "a/../b", "a/./b", "a\\b", "a b", "a/b/", ".tmp-x", "a/.tmp-x",
    "x" * 600, "a/é", "a:b", None,
])
def test_unsafe_keys_are_rejected(store, key):
    with pytest.raises(InvalidKey):
        store.put(key, b"x")

    with pytest.raises(InvalidKey):
        store.get(key)


@pytest.mark.parametrize("prefix", ["a/b", "", "../", "a/../"])
def test_prefixes_must_be_whole_folders(store, prefix):
    with pytest.raises(InvalidKey):
        store.list(prefix)

    with pytest.raises(InvalidKey):
        store.delete_prefix(prefix)


def test_writes_leave_no_temp_files_behind(store):
    store.put("a/b", b"1")
    store.put("a/b", b"2")
    store.put("a/c", b"3", if_none_match=True)

    names = [name for _, _, files in os.walk(store.root) for name in files]

    assert sorted(names) == ["b", "c"]


def test_a_key_cannot_be_both_an_object_and_a_folder(store):
    store.put("a/b", b"x")

    with pytest.raises(InvalidKey):
        store.put("a/b/c", b"y")


def test_get_store_follows_the_setting(monkeypatch):
    assert isinstance(get_store(), LocalStore)

    monkeypatch.setattr(settings, "STORAGE_BACKEND", "r2")
    with pytest.raises(NotImplementedError):
        get_store()

    monkeypatch.setattr(settings, "STORAGE_BACKEND", "nope")
    with pytest.raises(ValueError):
        get_store()


# ---------- idempotent JSONL ----------

def numbered(records):
    return {"turn": len(records) + 1, "question": "q"}


def test_append_adds_one_line_per_record_with_an_event_id(store):
    jsonl.append_record(store, "log", numbered, "e1")
    jsonl.append_record(store, "log", numbered, "e2")

    records = jsonl.read_records(store, "log")

    assert [r["turn"] for r in records] == [1, 2]
    assert [r["eid"] for r in records] == ["e1", "e2"]
    assert list(records[0]) == ["turn", "question", "eid"]       # the old format, plus eid


def test_the_same_event_is_never_appended_twice(store):
    jsonl.append_record(store, "log", numbered, "e1")
    jsonl.append_record(store, "log", numbered, "e1")

    assert len(jsonl.read_records(store, "log")) == 1


class CommitsThenFails:
    """A store whose put is applied but whose reply is lost (a timeout)."""

    def __init__(self, inner, failures):
        self.inner, self.failures = inner, failures

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def put(self, key, data, **kwargs):
        etag = self.inner.put(key, data, **kwargs)
        if self.failures:
            self.failures -= 1
            raise StorageUnavailable("timeout after the write")
        return etag


def test_a_committed_append_is_not_duplicated_when_the_reply_is_lost(store):
    flaky = CommitsThenFails(store, failures=1)

    record = jsonl.append_record(flaky, "log", numbered, "e1", sleep=lambda s: None)

    records = jsonl.read_records(store, "log")

    assert len(records) == 1 and records[0]["eid"] == "e1" and record["turn"] == 1


def test_a_lost_reply_on_a_later_append_is_not_duplicated_either(store):
    jsonl.append_record(store, "log", numbered, "e1")

    flaky = CommitsThenFails(store, failures=2)         # the write, then the retry's read path

    jsonl.append_record(flaky, "log", numbered, "e2", sleep=lambda s: None)

    assert [r["eid"] for r in jsonl.read_records(store, "log")] == ["e1", "e2"]


def test_an_append_that_cannot_be_confirmed_raises(store):
    class Down:
        def get(self, key):
            raise StorageUnavailable("down")

    with pytest.raises(StorageUnavailable):
        jsonl.append_record(Down(), "log", numbered, "e1", max_failures=3, sleep=lambda s: None)


def test_an_outage_is_not_mistaken_for_an_empty_log():
    class Down:
        def get(self, key):
            raise StorageUnavailable("down")

    with pytest.raises(StorageUnavailable):
        jsonl.read_records(Down(), "log")


def test_concurrent_appenders_lose_nothing_and_number_turns_correctly(store):
    errors = []

    def writer(name):
        try:
            for i in range(10):
                jsonl.append_record(store, "log", numbered, f"{name}-{i}")
        except Exception as exc:                      # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(f"t{n}",)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    records = jsonl.read_records(store, "log")

    assert not errors
    assert len(records) == 40
    assert sorted(r["turn"] for r in records) == list(range(1, 41))
    assert len({r["eid"] for r in records}) == 40


def test_duplicate_lines_are_dropped_on_read_and_torn_lines_skipped(store):
    store.put("log", b'{"turn": 1, "eid": "a"}\n{"turn": 1, "eid": "a"}\n{"turn": 2, "ei')

    assert [r["eid"] for r in jsonl.read_records(store, "log")] == ["a"]


def test_a_torn_last_line_does_not_swallow_the_next_record(store):
    store.put("log", b'{"turn": 1, "eid": "a"}\n{"turn": 2, "ei')

    jsonl.append_record(store, "log", numbered, "b")

    assert [r["eid"] for r in jsonl.read_records(store, "log")] == ["a", "b"]


def test_existing_lines_are_kept_byte_for_byte(store):
    old = b'{"turn": 1, "question": "q", "answer": "caf\xc3\xa9"}\n'
    store.put("log", old)

    jsonl.append_record(store, "log", numbered, "e1")

    assert store.get("log").data.startswith(old)
