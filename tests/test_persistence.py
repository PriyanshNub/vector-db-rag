import random
import tempfile
import unittest

from vectordb.document_store import DocumentStore
from vectordb.persistence import Journal
from vectordb.vector_store import VectorStore


def vector(rng):
    return [rng.random() for _ in range(16)]


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        self.rng = random.Random(1)

    def open_store(self, snapshot_every=1000):
        """What a server start does; calling it again simulates a restart."""
        store = VectorStore()
        journal = Journal(self.dir, "vectors", snapshot_every)
        return store, store.open(journal), journal

    def fill(self, store, count=50):
        for i in range(count):
            store.insert(f"v{i}", "cs", vector(self.rng))
        store.remove(3)

    def results(self, store):
        query = [0.5] * 16
        return [store.search(query, 10, "cosine", algo).hits
                for algo in ("hnsw", "kdtree", "bruteforce")]

    def test_first_start_is_empty(self):
        self.assertFalse(self.open_store()[1])

    def test_recovers_from_the_log_alone_like_after_a_crash(self):
        store = self.open_store()[0]
        self.fill(store)
        recovered, found, journal = self.open_store()      # no checkpoint
        self.assertTrue(found)
        self.assertFalse(journal.snapshot_path.exists())
        self.assertEqual(self.results(recovered), self.results(store))

    def test_recovers_from_a_snapshot(self):
        store, _, journal = self.open_store()
        self.fill(store)
        store.checkpoint()
        self.assertEqual(journal.log_path.stat().st_size, 0)
        recovered = self.open_store()[0]
        self.assertEqual(self.results(recovered), self.results(store))
        self.assertEqual(recovered.hnsw_info(), store.hnsw_info())

    def test_snapshot_plus_later_log_records(self):
        store = self.open_store(snapshot_every=20)[0]
        self.fill(store)
        recovered, _, journal = self.open_store()
        self.assertTrue(journal.snapshot_path.exists())
        self.assertEqual(journal.pending, 11)              # 51 changes, 40 in snapshot
        self.assertEqual(len(recovered), 49)

    def test_deleted_ids_are_not_reused(self):
        store = self.open_store()[0]
        store.insert("a", "cs", vector(self.rng))
        store.remove(1)
        store.checkpoint()
        self.assertEqual(self.open_store()[0].insert("b", "cs", vector(self.rng)), 2)

    def test_half_written_line_is_dropped(self):
        store, _, journal = self.open_store()
        store.insert("a", "cs", vector(self.rng))
        with open(journal.log_path, "ab") as log:
            log.write(b'{"op": "ins')
        recovered = self.open_store()[0]
        recovered.insert("b", "cs", vector(self.rng))
        self.assertEqual([v.metadata for v in self.open_store()[0].all()], ["a", "b"])

    def test_crash_before_the_log_was_cleared(self):
        store, _, journal = self.open_store()
        self.fill(store)
        log = journal.log_path.read_bytes()
        store.checkpoint()
        journal.log_path.write_bytes(log)                  # records replay twice
        recovered = self.open_store()[0]
        self.assertEqual([v.id for v in recovered.all()], [v.id for v in store.all()])

    def test_documents_survive_a_restart(self):
        store = DocumentStore()
        store.open(Journal(self.dir, "documents"))
        store.insert("Title", "some text", [1.0, 0.0, 0.0])
        store.checkpoint()
        recovered = DocumentStore()
        recovered.open(Journal(self.dir, "documents"))
        self.assertEqual(recovered.dims, 3)
        self.assertEqual(recovered.search([1.0, 0.0, 0.0], 1), store.search([1.0, 0.0, 0.0], 1))


if __name__ == "__main__":
    unittest.main()
