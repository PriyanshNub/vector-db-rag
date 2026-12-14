"""Keep a store's data across restarts.

Two files per store:

* ``<name>.log``      one JSON line per insert/delete, written *before* the
                      change is applied (a write-ahead log)
* ``<name>.snapshot`` the whole state, including the HNSW graph, so a restart
                      does not have to rebuild the index

Recovery = load the snapshot, then replay the log on top of it. Saving a
snapshot clears the log.
"""
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

from . import config


class Journal:
    """Reads and writes the two files."""

    def __init__(self, directory: Path, name: str,
                 snapshot_every: int = config.SNAPSHOT_EVERY) -> None:
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.log_path = Path(directory) / f"{name}.log"
        self.snapshot_path = Path(directory) / f"{name}.snapshot"
        self.snapshot_every = snapshot_every
        self.pending = 0                      # log records since the last snapshot

    def load(self) -> Tuple[Optional[dict], List[dict]]:
        """The last snapshot (or ``None``) and the records logged after it."""
        state = None
        if self.snapshot_path.exists():
            state = json.loads(self.snapshot_path.read_bytes())

        records, good_bytes = [], 0
        if self.log_path.exists():
            with open(self.log_path, "rb") as log:
                for line in log:
                    if not line.endswith(b"\n"):
                        break                 # half-written line from a crash
                    records.append(json.loads(line))
                    good_bytes += len(line)
            os.truncate(self.log_path, good_bytes)    # so new lines start clean
        self.pending = len(records)
        return state, records

    def append(self, record: dict) -> None:
        with open(self.log_path, "ab") as log:
            log.write(json.dumps(record).encode() + b"\n")
            log.flush()
            os.fsync(log.fileno())            # on disk before we say "done"
        self.pending += 1

    def snapshot_due(self) -> bool:
        return self.pending >= self.snapshot_every

    def save_snapshot(self, state: dict) -> None:
        """Replace the snapshot in one step, then clear the log."""
        temp = self.snapshot_path.with_suffix(".tmp")
        with open(temp, "wb") as file:
            file.write(json.dumps(state).encode())
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, self.snapshot_path)  # atomic: old or new, never half
        with open(self.log_path, "wb"):
            pass
        self.pending = 0


class PersistentStore:
    """Base class for stores that can be saved.

    Without a journal (tests, benchmark) the store is purely in memory.
    A subclass provides ``_apply``, ``_export`` and ``_restore``, holds
    ``self._lock`` and makes every change through ``_commit``.
    """

    _journal: Optional[Journal] = None

    def open(self, journal: Journal) -> bool:
        """Recover saved data and log changes from now on.

        Returns ``False`` if there was nothing saved yet.
        """
        with self._lock:
            state, records = journal.load()
            if state is not None:
                self._restore(state)
            for record in records:
                self._apply(record)
            self._journal = journal
            return state is not None or bool(records)

    def checkpoint(self) -> None:
        """Save a snapshot now (used at shutdown)."""
        with self._lock:
            if self._journal and self._journal.pending:
                self._journal.save_snapshot(self._export())

    def _commit(self, record: dict) -> None:
        """Log a change, apply it, and snapshot if the log has grown long."""
        if self._journal:
            self._journal.append(record)
        self._apply(record)
        if self._journal and self._journal.snapshot_due():
            self._journal.save_snapshot(self._export())

    # A crash between writing a snapshot and clearing the log means some records
    # get replayed twice, so _apply must ignore an id it already has (insert)
    # or does not have (delete).
    def _apply(self, record: dict) -> None:
        raise NotImplementedError

    def _export(self) -> dict:
        raise NotImplementedError

    def _restore(self, state: dict) -> None:
        raise NotImplementedError
