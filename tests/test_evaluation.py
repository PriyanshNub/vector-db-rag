import unittest

from vectordb.distance import euclidean
from vectordb.evaluation import make_vectors, percentile, recall, run_sweep


class EvaluationTests(unittest.TestCase):
    def test_percentile_uses_nearest_rank(self):
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile([7], 95), 7)

    def test_recall_counts_ties_as_correct(self):
        truth = [(0.1, 1), (0.2, 2)]
        self.assertEqual(recall([(0.1, 1), (0.2, 9)], truth), 1.0)
        self.assertEqual(recall([(0.1, 1), (0.3, 9)], truth), 0.5)
        self.assertEqual(recall([], truth), 0.0)

    def test_sweep_reports_every_configuration(self):
        sample, vectors = make_vectors(200, 8, clusters=0, seed=1)
        rows = []
        run_sweep(vectors, sample(20), 5, euclidean, [8], [5, 200], 100, rows.append)
        self.assertEqual([r["index"] for r in rows],
                         ["bruteforce", "kdtree", "hnsw", "hnsw"])
        self.assertEqual(rows[0]["recall"], 1.0)
        self.assertEqual(rows[1]["recall"], 1.0)
        self.assertGreaterEqual(rows[-1]["recall"], 0.99)   # ef = N is near exhaustive


if __name__ == "__main__":
    unittest.main()
