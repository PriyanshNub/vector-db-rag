import random
import unittest

from vectordb.distance import cosine, euclidean, manhattan
from vectordb.evaluation import make_vectors, recall
from vectordb.indexes import HNSW, BruteForce, KDTree
from vectordb.models import VectorItem


def make_items(count, dims=16, seed=1):
    rng = random.Random(seed)
    return [VectorItem(i, f"v{i}", "cs", [rng.random() for _ in range(dims)])
            for i in range(1, count + 1)]


def ids(hits):
    return [item_id for _, item_id in hits]


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.items = make_items(500)
        self.query = [0.5] * 16
        self.brute = BruteForce()
        for item in self.items:
            self.brute.insert(item)

    def test_kd_tree_is_exact_for_every_metric(self):
        tree = KDTree(16)
        tree.rebuild(self.items)
        for dist in (euclidean, manhattan, cosine):
            found = tree.knn(self.query, 10, dist)
            truth = self.brute.knn(self.query, 10, dist)
            self.assertEqual(ids(found), ids(truth))
            for (got, _), (want, _) in zip(found, truth):
                self.assertAlmostEqual(got, want)

    def test_kd_tree_cosine_handles_zero_vectors(self):
        tree = KDTree(2)
        tree.rebuild([VectorItem(1, "", "", [0.0, 0.0]),
                      VectorItem(2, "", "", [5.0, 0.0])])
        self.assertEqual(tree.knn([1.0, 0.0], 2, cosine), [(0.0, 2), (1.0, 1)])
        self.assertEqual(len(tree.knn([0.0, 0.0], 2, cosine)), 2)

    def test_kd_tree_survives_a_very_deep_tree(self):
        tree = KDTree(16)
        for i in range(3000):
            tree.insert(VectorItem(i, "same", "cs", [0.5] * 16))
        self.assertEqual(len(tree.knn(self.query, 5, euclidean)), 5)

    def test_hnsw_finds_most_true_neighbours_and_handles_removal(self):
        graph = HNSW()
        for item in self.items:
            graph.insert(item, cosine)
        truth = set(ids(self.brute.knn(self.query, 10, cosine)))
        found = set(ids(graph.knn(self.query, 10, 50, cosine)))
        self.assertGreaterEqual(len(truth & found), 9)

        for item in self.items[:250]:
            graph.remove(item.id)
        hits = graph.knn(self.query, 10, 50, cosine)
        self.assertEqual(len(hits), 10)
        self.assertTrue(all(item_id > 250 for item_id in ids(hits)))

    def test_hnsw_keeps_clusters_connected(self):
        sample, vectors = make_vectors(1000, 16, clusters=20, seed=7)
        brute, graph = BruteForce(), HNSW()
        for i, vector in enumerate(vectors):
            item = VectorItem(i, "", "", vector)
            brute.insert(item)
            graph.insert(item, cosine)
        scores = [recall(graph.knn(q, 10, 50, cosine), brute.knn(q, 10, cosine))
                  for q in sample(50)]
        self.assertGreaterEqual(sum(scores) / len(scores), 0.95)


if __name__ == "__main__":
    unittest.main()
