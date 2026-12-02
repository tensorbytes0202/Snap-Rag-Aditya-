"""LocalStore: the object store on a local folder, for development and tests.

Keys map to files under `root`. Writes go to a temp file in the same folder
and are published with os.replace (overwrite) or os.link (create-only, which
fails if the key exists), so a reader never sees a partial object.

Compare-and-swap is serialised by one process-wide lock: the local backend is
for a single process. Running several instances needs the R2 backend.
"""

import hashlib
import os
import threading
import time
import uuid

from app.storage.base import (
    TEMP_PREFIX,
    InvalidKey,
    ObjectInfo,
    PreconditionFailed,
    StorageDenied,
    StorageUnavailable,
    StoredObject,
    validate_key,
    validate_prefix,
)


_lock = threading.RLock()

# Antivirus and indexers sometimes hold a freshly written file for a moment.
_REPLACE_RETRIES = 5
_REPLACE_DELAY = 0.1


def etag_of(data: bytes) -> str:

    return hashlib.sha256(data).hexdigest()


class LocalStore:

    def __init__(self, root: str):

        self.root = os.path.abspath(root)

    # ------------------------------------------------------ paths

    def _path(self, key: str) -> str:

        validate_key(key)

        path = os.path.abspath(os.path.join(self.root, *key.split("/")))

        # validate_key already forbids "..", this is the belt to its braces.
        if os.path.commonpath([self.root, path]) != self.root:
            raise InvalidKey("invalid object key")

        return path

    def _dir(self, prefix: str) -> str:

        validate_prefix(prefix)

        return os.path.abspath(os.path.join(self.root, *prefix[:-1].split("/")))

    # ------------------------------------------------------ reads

    @staticmethod
    def _read(path: str) -> bytes | None:
        """The file's bytes, None if it is not there.

        On Windows a file that is being replaced at that instant refuses to be
        opened for a moment; that is retried. A refusal that lasts is a real
        permission problem and raises StorageDenied."""

        for attempt in range(_REPLACE_RETRIES):
            try:
                with open(path, "rb") as f:
                    return f.read()
            except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
                return None
            except PermissionError as exc:
                if attempt == _REPLACE_RETRIES - 1:
                    raise StorageDenied(str(exc)) from exc
                time.sleep(_REPLACE_DELAY / 5)
            except OSError as exc:
                raise StorageUnavailable(str(exc)) from exc

    def get(self, key: str) -> StoredObject | None:

        data = self._read(self._path(key))

        return None if data is None else StoredObject(data, etag_of(data))

    def head(self, key: str) -> ObjectInfo | None:

        found = self.get(key)

        if found is None:
            return None

        return ObjectInfo(key, len(found.data), found.etag, self._mtime(key))

    def _mtime(self, key: str) -> float:

        try:
            return os.path.getmtime(self._path(key))
        except OSError:
            return 0.0

    # ------------------------------------------------------ writes

    def put(
        self,
        key: str,
        data: bytes,
        *,
        if_none_match: bool = False,
        if_match: str | None = None,
    ) -> str:

        if if_none_match and if_match is not None:
            raise ValueError("if_none_match and if_match are mutually exclusive")

        path = self._path(key)
        directory = os.path.dirname(path)

        with _lock:

            try:
                os.makedirs(directory, exist_ok=True)
            except (FileExistsError, NotADirectoryError) as exc:
                raise InvalidKey("key conflicts with an existing object") from exc
            except OSError as exc:
                raise StorageUnavailable(str(exc)) from exc

            if if_match is not None:
                current = self.get(key)
                if current is None or current.etag != if_match:
                    raise PreconditionFailed(key)

            tmp_path = os.path.join(directory, f"{TEMP_PREFIX}{uuid.uuid4().hex}")

            try:
                with open(tmp_path, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())

                if if_none_match:
                    try:
                        os.link(tmp_path, path)
                    except FileExistsError as exc:
                        raise PreconditionFailed(key) from exc
                else:
                    self._replace(tmp_path, path)

            except PermissionError as exc:
                raise StorageDenied(str(exc)) from exc
            except OSError as exc:
                raise StorageUnavailable(str(exc)) from exc

            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        return etag_of(data)

    @staticmethod
    def _replace(tmp_path: str, path: str) -> None:

        for attempt in range(_REPLACE_RETRIES):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt == _REPLACE_RETRIES - 1:
                    raise
                time.sleep(_REPLACE_DELAY)

    def copy(self, source: str, destination: str, *, if_none_match: bool = False) -> str:

        found = self.get(source)

        if found is None:
            raise FileNotFoundError(source)

        return self.put(destination, found.data, if_none_match=if_none_match)

    # ------------------------------------------------------ deletes

    def delete(self, key: str) -> bool:

        path = self._path(key)

        with _lock:
            try:
                os.remove(path)
            except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
                return False
            except PermissionError as exc:
                raise StorageDenied(str(exc)) from exc
            except OSError as exc:
                raise StorageUnavailable(str(exc)) from exc

            self._prune(os.path.dirname(path))

        return True

    def delete_prefix(self, prefix: str) -> int:

        deleted = 0

        with _lock:
            for info in self.list(prefix):
                if self.delete(info.key):
                    deleted += 1

        return deleted

    def _prune(self, directory: str) -> None:
        """Remove now-empty folders up to (not including) the root."""

        while directory != self.root and os.path.commonpath([self.root, directory]) == self.root:
            try:
                os.rmdir(directory)
            except OSError:
                return
            directory = os.path.dirname(directory)

    # ------------------------------------------------------ listing

    def list(self, prefix: str) -> list[ObjectInfo]:

        base = self._dir(prefix)
        found = []

        for folder, _, names in os.walk(base):
            for name in names:

                if name.startswith(TEMP_PREFIX):
                    continue

                path = os.path.join(folder, name)
                key = os.path.relpath(path, self.root).replace(os.sep, "/")

                data = self._read(path)

                if data is None:                 # removed while listing
                    continue

                found.append(ObjectInfo(key, len(data), etag_of(data), os.path.getmtime(path)))

        return sorted(found, key=lambda info: info.key)
