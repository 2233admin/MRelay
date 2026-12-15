"""会话磁盘持久化: 每会话一个 JSON 文件, 原子写(tmp + rename)。

IO 只发生在工作线程(回合结束/停止时保存)与启动加载, 不阻塞 UI 帧。
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import sqlite3
import threading
import uuid
from pathlib import Path
from contextlib import ExitStack, contextmanager
from collections.abc import Iterable, Iterator
from typing import BinaryIO, TYPE_CHECKING

from ..file_lock import try_lock_file
from .attachment_storage import StoredGroupAttachments, prepare_group_attachments
from .session import Session
from .index import LazySession, is_loaded, refresh_session_body, summarize

if TYPE_CHECKING:
    from ..attachment_inputs import PendingAttachment

INDEX_VERSION = 3
CONVERSATION_IN_USE = "This conversation is being edited in another Blender instance."
CONVERSATION_CHANGED = "This conversation changed on disk. Open it again to continue."
CONVERSATION_UNAVAILABLE = "Conversation is unavailable"
_TRASH_LOCK = ".session-trash"


def _file_revision(stat: os.stat_result) -> tuple[int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size


class SessionStore:
    def __init__(self, directory: Path, *, lock_directory: Path | None = None) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._io_lock = threading.RLock()
        self._claim_lock = threading.Lock()
        self._lock_directory = lock_directory if lock_directory is not None else self.directory / ".write-locks"
        self._writers: dict[str, BinaryIO] = {}
        self._closed = False
        self._deleted_ids: set[str] = set()
        # Snapshot order per session; a slower writer never replaces a newer file.
        self._save_sequence = itertools.count()
        self._written_sequence: dict[str, int] = {}
        self._index_path = self.directory / ".history.sqlite3"
        self._init_index()
        self._cleanup_trash()

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        database = sqlite3.connect(self._index_path)
        try:
            with database:
                yield database
        finally:
            database.close()

    def _init_index(self) -> None:
        with self._database() as database:
            database.execute("CREATE TABLE IF NOT EXISTS history (id TEXT PRIMARY KEY, stamp INTEGER, size INTEGER, summary TEXT NOT NULL)")
            database.execute("CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, session_id TEXT NOT NULL)")
            database.execute("CREATE TABLE IF NOT EXISTS project_paths (id TEXT PRIMARY KEY, path TEXT NOT NULL)")
            version = database.execute("PRAGMA user_version").fetchone()[0]
            if version != INDEX_VERSION:
                database.execute("DELETE FROM history")
                database.execute(f"PRAGMA user_version = {INDEX_VERSION}")

    def _index_session(self, session: Session, data: dict) -> None:
        path = self._path(session.id)
        stat = path.stat()
        record = summarize(session, data)
        with self._database() as database:
            database.execute("INSERT OR REPLACE INTO history VALUES (?, ?, ?, ?)",
                             (session.id, stat.st_mtime_ns, stat.st_size, json.dumps(record, ensure_ascii=False)))

    def load(self, session_id: str) -> Session:
        with self._io_lock:
            with self._path(session_id).open(encoding="utf-8") as stream:
                revision = _file_revision(os.fstat(stream.fileno()))
                data = json.load(stream)
            session = Session.from_dict(data)
            if session.id != session_id:
                raise ValueError("Session identity does not match its file")
            with self._database() as database:
                row = database.execute("SELECT path FROM project_paths WHERE id = ?", (session.project_id,)).fetchone()
            if row is not None:
                session.project_path = row[0]
            session._claim_write = self.claim_write
            session._file_revision = revision
            return session

    def load_indexed(self) -> list[Session]:
        """Migrate changed/legacy files once, then restore summary handles only."""
        with self._io_lock:
            with self._database() as database:
                records = {row[0]: row[1:] for row in database.execute("SELECT id, stamp, size, summary FROM history")}
                project_paths = dict(database.execute("SELECT id, path FROM project_paths"))
            sessions = []
            live = set()
            updates = []
            for path in self.directory.glob("*.json"):
                if path.name.startswith("."):
                    continue
                session_id = path.stem
                try:
                    stat = path.stat()
                    cached = records.get(session_id)
                    if cached is None or cached[:2] != (stat.st_mtime_ns, stat.st_size):
                        session = self.load(session_id)
                        record = summarize(session, session.to_dict())
                        updates.append((session_id, stat.st_mtime_ns, stat.st_size, json.dumps(record, ensure_ascii=False)))
                        # Old stores may have a child checkpoint whose parent
                        # card was never written. Repair once during migration.
                        record["legacy_parent_repair"] = session.kind == "subagent"
                    else:
                        record = json.loads(cached[2])
                    if record.get("project_id") in project_paths:
                        record["project_path"] = project_paths[record["project_id"]]
                    sessions.append(LazySession(record, self.load, self.claim_write))
                    live.add(session_id)
                except (OSError, ValueError, TypeError, AttributeError):
                    continue
            missing = set(records) - live
            with self._database() as database:
                database.executemany("INSERT OR REPLACE INTO history VALUES (?, ?, ?, ?)", updates)
                database.executemany("DELETE FROM history WHERE id = ?", ((sid,) for sid in missing))
                database.execute("DELETE FROM projects WHERE session_id NOT IN (SELECT id FROM history)")
            sessions.sort(key=lambda session: session.updated_at, reverse=True)
            return sessions

    def remember_project_path(self, project_id: str, path: str) -> None:
        """Persist Save As metadata once, independent of large session bodies."""
        if not project_id or not path:
            return
        with self._io_lock, self._database() as database:
            database.execute("INSERT OR REPLACE INTO project_paths VALUES (?, ?)", (project_id, path))

    def remember_project(self, project_id: str, session_id: str) -> None:
        if not project_id or not session_id:
            return
        with self._io_lock, self._database() as database:
            database.execute("INSERT OR REPLACE INTO projects VALUES (?, ?)", (project_id, session_id))

    def project_session(self, project_id: str) -> str:
        with self._io_lock, self._database() as database:
            row = database.execute("SELECT session_id FROM projects WHERE id = ?", (project_id,)).fetchone()
        return row[0] if row else ""

    def _path(self, session_id: str) -> Path:
        if not session_id or Path(session_id).name != session_id:
            raise ValueError(f"Invalid session ID: {session_id}")
        return self.directory / f"{session_id}.json"

    def _try_lock(self, session_id: str) -> BinaryIO | None:
        lock_name = self._path(session_id).with_suffix(".lock").name
        self._lock_directory.mkdir(parents=True, exist_ok=True)
        return try_lock_file(self._lock_directory / lock_name)

    def _owns_write(self, session: Session) -> bool:
        handle = self._writers.get(session.id)
        return handle is not None and vars(session).get("_write_handle") is handle

    def _lock_for_write(self, session_id: str, locks: ExitStack) -> None:
        if session_id in self._writers:
            return
        handle = self._try_lock(session_id)
        if handle is None:
            raise OSError(CONVERSATION_IN_USE)
        locks.enter_context(handle)

    @staticmethod
    def _revision(path: Path) -> tuple[int, int, int, int] | None:
        try:
            return _file_revision(path.stat())
        except FileNotFoundError:
            return None

    def claim_write(self, session: Session) -> str:
        """Claim the conversation and refresh stale snapshots before an edit or turn."""
        with self._claim_lock:
            handle = None
            try:
                with self._io_lock:
                    if self._closed or session.id in self._deleted_ids:
                        return CONVERSATION_UNAVAILABLE
                    if self._owns_write(session):
                        return ""
                    if session.id in self._writers:
                        return CONVERSATION_IN_USE
                    handle = self._try_lock(session.id)
                    if handle is None:
                        return CONVERSATION_IN_USE
                    self._writers[session.id] = handle

                revision = self._revision(self._path(session.id))
                if revision is None and (not is_loaded(session) or vars(session).get("_file_revision")):
                    return CONVERSATION_UNAVAILABLE
                if revision is not None and revision != vars(session).get("_file_revision"):
                    refresh_session_body(session, self.load(session.id))
                session._claim_write = self.claim_write
                session._claim_on_save = False
                session._writer_recovery_pending = revision is not None and session.run_status == "running"
                session._write_handle = handle
                return ""
            except (OSError, sqlite3.Error, ValueError) as error:
                return str(error)
            finally:
                with self._io_lock:
                    if handle is not None and not self._owns_write(session):
                        self._writers.pop(session.id, None)
                        handle.close()

    def close(self) -> None:
        with self._claim_lock, self._io_lock:
            self._closed = True
            for handle in self._writers.values():
                handle.close()
            self._writers.clear()

    def flush_owned(self, sessions: Iterable[Session]) -> None:
        for session in sessions:
            self.save(session, owned_changes_only=True)

    def prepare_group_attachments(self, session_id: str, items: Iterable[PendingAttachment]) -> StoredGroupAttachments:
        self._path(session_id)
        with self._io_lock, ExitStack() as locks:
            if self._closed or session_id in self._deleted_ids:
                raise ValueError("The conversation was deleted")
            self._lock_for_write(session_id, locks)
            return prepare_group_attachments(self.directory / f"{session_id}.assets", items)

    def save(self, session: Session, *, strict: bool = False, owned_changes_only: bool = False) -> None:
        """Persist a session; strict callers retain responsibility for retrying.

        Serialization happens outside the store-wide lock, so other sessions'
        saves (including the UI's draft saves) do not wait for a large one. The
        snapshot and its sequence are taken together under the session's own
        lock; a write whose snapshot is older than one already written is
        skipped, so the file never moves backwards.
        """
        if not is_loaded(session):
            return
        if owned_changes_only:
            with self._io_lock:
                if not self._owns_write(session):
                    return
        elif session._claim_on_save:
            error = self.claim_write(session)
            if error:
                if strict:
                    raise OSError(error)
                return
        with session.transcript.lock:
            sequence = next(self._save_sequence)
            data = session.to_dict()
        encoded = json.dumps(data, ensure_ascii=False)
        with self._io_lock, ExitStack() as locks:
            if self._closed or session.id in self._deleted_ids:
                return
            if self._written_sequence.get(session.id, -1) > sequence:
                return
            if (session.__dict__.get("_ephemeral_empty") and not summarize(session, data)["history_visible"]
                    and not self._path(session.id).exists()):
                return
            path = self._path(session.id)
            tmp = path.with_suffix(".json.tmp")
            if not self._owns_write(session):
                if owned_changes_only:
                    return
                try:
                    if session.id in self._writers:
                        raise OSError(CONVERSATION_IN_USE)
                    self._lock_for_write(session.id, locks)
                    if self._revision(path) != vars(session).get("_file_revision"):
                        raise OSError(CONVERSATION_CHANGED)
                except OSError:
                    if strict:
                        raise
                    return
            try:
                if owned_changes_only and path.is_file() and path.read_text(encoding="utf-8") == encoded:
                    return
                tmp.write_text(encoded, encoding="utf-8")
                os.replace(tmp, path)
                session._file_revision = self._revision(path)
                session._claim_write = self.claim_write
                self._written_sequence[session.id] = sequence
                self._index_session(session, data)
            except (OSError, sqlite3.Error) as error:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                if strict:
                    if isinstance(error, OSError):
                        raise
                    raise OSError("Unable to write the conversation history index") from error
                if isinstance(error, sqlite3.Error):
                    raise

    def load_all(self) -> list[Session]:
        sessions: list[Session] = []
        for path in self.directory.glob("*.json"):
            if path.name.startswith("."):
                continue
            try:
                sessions.append(self.load(path.stem))
            except (OSError, ValueError, TypeError):
                continue
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions

    def delete_many(self, session_ids: list[str] | tuple[str, ...]) -> list[str]:
        """Remove persisted sessions as one staged batch.

        Files first move out of the live sessions directory.  If staging fails,
        already-moved files are restored; if the final purge fails, the staged
        directory stays under ``.trash`` and is retried on the next startup.
        """

        unique_ids = list(dict.fromkeys(str(value) for value in session_ids if value))
        if not unique_ids:
            return []

        with self._claim_lock, self._io_lock, ExitStack() as locks:
            if self._closed:
                raise OSError(CONVERSATION_UNAVAILABLE)
            for session_id in unique_ids:
                self._lock_for_write(session_id, locks)
            self._lock_for_write(_TRASH_LOCK, locks)
            trash_root = self.directory / ".trash"
            batch_dir = trash_root / uuid.uuid4().hex
            moved: list[tuple[Path, Path]] = []
            try:
                batch_dir.mkdir(parents=True, exist_ok=False)
                for session_id in unique_ids:
                    live_path = self._path(session_id)
                    for source in (live_path, live_path.with_suffix(".json.tmp"), self.directory / f"{session_id}.assets",
                                   self.directory / f"{session_id}.focus"):
                        if not source.exists():
                            continue
                        target = batch_dir / source.name
                        os.replace(source, target)
                        moved.append((source, target))
            except (OSError, ValueError):
                for source, target in reversed(moved):
                    try:
                        os.replace(target, source)
                    except OSError:
                        pass
                try:
                    shutil.rmtree(batch_dir)
                except OSError:
                    pass
                raise

            self._deleted_ids.update(unique_ids)
            for session_id in unique_ids:
                handle = self._writers.pop(session_id, None)
                if handle is not None:
                    locks.enter_context(handle)
            try:
                shutil.rmtree(batch_dir)
            except OSError as exc:
                self._forget_index(unique_ids)
                return [f"Session trash cleanup will be retried on startup: {exc}"]
            self._forget_index(unique_ids)
            try:
                trash_root.rmdir()
            except OSError:
                pass
            return []

    def _forget_index(self, session_ids: list[str]) -> None:
        with self._database() as database:
            database.executemany("DELETE FROM history WHERE id = ?", ((sid,) for sid in session_ids))
            database.executemany("DELETE FROM projects WHERE session_id = ?", ((sid,) for sid in session_ids))

    def delete(self, session_id: str) -> None:
        self.delete_many((session_id,))

    def _cleanup_trash(self) -> None:
        trash_root = self.directory / ".trash"
        if not trash_root.exists() and not trash_root.is_symlink():
            return
        with ExitStack() as locks:
            try:
                self._lock_for_write(_TRASH_LOCK, locks)
                if trash_root.is_symlink():
                    trash_root.unlink()
                else:
                    shutil.rmtree(trash_root)
            except OSError:
                pass
