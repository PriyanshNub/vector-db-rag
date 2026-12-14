import tempfile
import unittest

from vectordb.bm25 import BM25, tokenize
from vectordb.document_store import DocumentStore
from vectordb.fusion import reciprocal_rank_fusion
from vectordb.persistence import Journal


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.index = BM25()
        self.index.add(1, "the cat sat on the mat")
        self.index.add(2, "the dog chased the cat")
        self.index.add(3, "error E1234 means the disk is full")

    def ids(self, query):
        return [i for _, i in self.index.search(query, 10)]

    def test_tokenize_drops_common_words_and_keeps_identifiers(self):
        self.assertEqual(tokenize("What is the ef_build?"), ["ef_build"])

    def test_finds_exact_terms(self):
        self.assertEqual(self.ids("what is e1234"), [3])

    def test_rare_words_count_for_more(self):
        self.assertEqual(self.ids("cat dog"), [2, 1])

    def test_no_shared_words_and_removed_docs(self):
        self.assertEqual(self.ids("what is the"), [])
        self.index.remove(3)
        self.assertEqual(self.ids("e1234"), [])


class FusionTests(unittest.TestCase):
    def test_being_in_both_lists_beats_topping_one(self):
        self.assertEqual(reciprocal_rank_fusion([[1, 2], [3, 2]])[0], 2)


class HybridStoreTests(unittest.TestCase):
    def fill(self, store):
        store.insert("Pets", "cats and dogs", [1.0, 0.0])
        store.insert("Errors", "code E1234 means the disk is full", [0.0, 1.0])

    def titles(self, hits):
        return [doc.title for _, doc in hits]

    def test_keyword_match_is_found_even_when_the_vector_is_far(self):
        store = DocumentStore()
        self.fill(store)
        query = [1.0, 0.0]                      # "near" Pets, far from Errors
        self.assertEqual(self.titles(store.search(query, 2)), ["Pets"])
        self.assertEqual(sorted(self.titles(store.hybrid_search("E1234", query, 2))),
                         ["Errors", "Pets"])

    def test_keyword_index_follows_deletes_and_restarts(self):
        with tempfile.TemporaryDirectory() as folder:
            store = DocumentStore()
            store.open(Journal(folder, "documents"))
            self.fill(store)
            store.checkpoint()
            restarted = DocumentStore()
            restarted.open(Journal(folder, "documents"))
            self.assertIn("Errors", self.titles(restarted.hybrid_search("disk", [1.0, 0.0], 2)))
            restarted.remove(2)
            self.assertEqual(self.titles(restarted.hybrid_search("disk", [1.0, 0.0], 2)), ["Pets"])


if __name__ == "__main__":
    unittest.main()
