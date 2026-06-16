import unittest

from swift.metrics.triple_f1 import compute_triple_f1_from_texts


class TestTripleF1Metric(unittest.TestCase):

    def test_exact_match(self):
        metrics = compute_triple_f1_from_texts(
            ["John##Live_In##Paris"],
            ["John##Live_In##Paris<|endoftext|>"],
        )
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertAlmostEqual(metrics["ner_f1"], 1.0)
        self.assertAlmostEqual(metrics["re_f1"], 1.0)

    def test_wrong_relation_keeps_entity_score(self):
        metrics = compute_triple_f1_from_texts(
            ["John##Work_For##Paris"],
            ["John##Live_In##Paris"],
        )
        self.assertAlmostEqual(metrics["f1"], 0.0)
        self.assertAlmostEqual(metrics["ner_f1"], 1.0)
        self.assertAlmostEqual(metrics["re_f1"], 0.0)

    def test_empty_prediction(self):
        metrics = compute_triple_f1_from_texts([""], ["John##Live_In##Paris"])
        self.assertAlmostEqual(metrics["f1"], 0.0)
        self.assertAlmostEqual(metrics["ner_f1"], 0.0)
        self.assertAlmostEqual(metrics["re_f1"], 0.0)

    def test_none_matches_existing_sft_aggregate_behavior(self):
        metrics = compute_triple_f1_from_texts(["None"], ["None"])
        self.assertAlmostEqual(metrics["f1"], 0.0)
        self.assertAlmostEqual(metrics["ner_f1"], 0.0)
        self.assertAlmostEqual(metrics["re_f1"], 0.0)

    def test_multi_triplet_partial_match(self):
        metrics = compute_triple_f1_from_texts(
            ["A##R1##B$$C##R2##D"],
            ["A##R1##B$$X##R2##Y"],
        )
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["ner_f1"], 0.5)
        self.assertAlmostEqual(metrics["re_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
