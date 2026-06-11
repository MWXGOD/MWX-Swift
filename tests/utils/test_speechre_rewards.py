import unittest

from grpo_plugins.speechre_reward import (
    SpeechRETripleReward,
    debug_reward_cases,
    explain_reward_case,
    infer_dataset_name,
    load_relation_registry,
)


class TestSpeechRERewards(unittest.TestCase):

    def test_relation_registry_loads_all_datasets(self):
        registry = load_relation_registry()
        self.assertIn("CoNLL04", registry)
        self.assertIn("CSRTE", registry)
        self.assertIn("ESRTE", registry)
        self.assertEqual(len(registry["CoNLL04"]), 5)
        self.assertEqual(len(registry["CSRTE"]), 46)
        self.assertEqual(len(registry["ESRTE"]), 53)

    def test_infer_dataset_from_audio_path(self):
        dataset = infer_dataset_name("/root/autodl-fs/data/SRTE_data/CSRTE/audio/example.wav")
        self.assertEqual(dataset, "CSRTE")

    def test_conll04_exact_match_scores_full_reward(self):
        result = explain_reward_case(
            completion="Martin Van Buren##Live_In##Kinderhook , N.Y.",
            solution="Martin Van Buren##Live_In##Kinderhook , N.Y.",
            audio_path="/root/autodl-fs/data/SRTE_data/CoNLL04/audio/train-28.wav",
        )

        self.assertEqual(result["dataset"], "CoNLL04")
        self.assertAlmostEqual(result["rewards"]["accuracy"], 1.0)
        self.assertAlmostEqual(result["rewards"]["entity"], 1.0)
        self.assertAlmostEqual(result["rewards"]["relation"], 1.0)
        self.assertAlmostEqual(result["rewards"]["format"], 1.0)
        self.assertAlmostEqual(result["rewards"]["count"], 1.0)
        self.assertAlmostEqual(result["rewards"]["clean"], 1.0)
        self.assertAlmostEqual(result["total_reward"], 1.0)

    def test_wrong_relation_keeps_entity_overlap_but_loses_accuracy(self):
        result = explain_reward_case(
            completion="Martin Van Buren##Work_For##Kinderhook , N.Y.",
            solution="Martin Van Buren##Live_In##Kinderhook , N.Y.",
            audio_path="/root/autodl-fs/data/SRTE_data/CoNLL04/audio/train-28.wav",
        )

        self.assertAlmostEqual(result["rewards"]["accuracy"], 0.0)
        self.assertAlmostEqual(result["rewards"]["entity"], 1.0)
        self.assertAlmostEqual(result["rewards"]["relation"], 0.0)
        self.assertAlmostEqual(result["rewards"]["format"], 1.0)
        self.assertAlmostEqual(result["rewards"]["count"], 1.0)
        self.assertAlmostEqual(result["rewards"]["clean"], 1.0)
        self.assertAlmostEqual(result["total_reward"], 0.20, places=6)

    def test_esrte_relation_with_internal_colons_parses_correctly(self):
        result = explain_reward_case(
            completion="Tom Waits##Person:business/work:Person##Francis Thumm",
            solution="Tom Waits##Person:business/work:Person##Francis Thumm",
            audio_path="/root/autodl-fs/data/SRTE_data/ESRTE/audio/common_voice_en_20964299.wav",
        )

        self.assertEqual(result["dataset"], "ESRTE")
        self.assertEqual(
            result["prediction"]["unique_triplets"],
            [["tom waits", "person:business/work:person", "francis thumm"]],
        )
        self.assertAlmostEqual(result["total_reward"], 1.0)

    def test_newline_separator_is_allowed_but_degraded(self):
        result = explain_reward_case(
            completion="包应登##人物:共指:人物##稺升\n包应登##人物:居住于:地点##钱塘县",
            solution="包应登##人物:共指:人物##稺升$$包应登##人物:居住于:地点##钱塘县",
            audio_path="/root/autodl-fs/data/SRTE_data/CSRTE/audio/common_voice_zh-CN_18682400.wav",
        )

        self.assertEqual(result["prediction"]["separator_mode"], "newline")
        self.assertAlmostEqual(result["rewards"]["accuracy"], 1.0)
        self.assertAlmostEqual(result["rewards"]["format"], 0.85, places=6)
        self.assertLess(result["total_reward"], 1.0)
        self.assertIn("used_newline_separator", result["penalty_reasons"])

    def test_illegal_relation_is_penalized(self):
        result = explain_reward_case(
            completion=(
                "包应登##人物:共指:人物##稺升$$"
                "包应登##人物:居住于:地点##钱塘县$$"
                "包应登##人物:不存在的关系##杭州"
            ),
            solution="包应登##人物:共指:人物##稺升$$包应登##人物:居住于:地点##钱塘县",
            audio_path="/root/autodl-fs/data/SRTE_data/CSRTE/audio/common_voice_zh-CN_18682400.wav",
        )

        self.assertEqual(result["prediction"]["illegal_relation_count"], 1)
        self.assertLess(result["rewards"]["clean"], 1.0)
        self.assertIn("illegal_relations=1", result["penalty_reasons"])
        self.assertLess(result["rewards"]["accuracy"], 1.0)

    def test_malformed_segment_is_detected(self):
        result = explain_reward_case(
            completion="包应登#人物:共指:人物#稺升",
            solution="包应登##人物:共指:人物##稺升",
            audio_path="/root/autodl-fs/data/SRTE_data/CSRTE/audio/common_voice_zh-CN_18682400.wav",
        )

        self.assertEqual(result["prediction"]["malformed_count"], 1)
        self.assertAlmostEqual(result["rewards"]["accuracy"], 0.0)
        self.assertLess(result["rewards"]["format"], 0.5)
        self.assertIn("malformed_segments=1", result["penalty_reasons"])

    def test_duplicate_triplets_reduce_clean_reward(self):
        result = explain_reward_case(
            completion="AP##OrgBased_In##LOS ANGELES$$AP##OrgBased_In##LOS ANGELES",
            solution="AP##OrgBased_In##LOS ANGELES",
            audio_path="/root/autodl-fs/data/SRTE_data/CoNLL04/audio/train-647.wav",
        )

        self.assertEqual(result["prediction"]["duplicate_count"], 1)
        self.assertAlmostEqual(result["rewards"]["accuracy"], 1.0)
        self.assertLess(result["rewards"]["clean"], 1.0)
        self.assertIn("duplicate_triplets=1", result["penalty_reasons"])

    def test_none_solution_requires_explicit_none(self):
        result = explain_reward_case(
            completion="None",
            solution="None",
            audio_path="/root/autodl-fs/data/SRTE_data/ESRTE/audio/common_voice_en_22927769.wav",
        )

        self.assertTrue(result["prediction"]["is_none_output"])
        self.assertAlmostEqual(result["total_reward"], 1.0)

    def test_empty_string_is_not_treated_as_correct_none(self):
        result = explain_reward_case(
            completion="",
            solution="None",
            audio_path="/root/autodl-fs/data/SRTE_data/ESRTE/audio/common_voice_en_22927769.wav",
        )

        self.assertFalse(result["prediction"]["is_none_output"])
        self.assertAlmostEqual(result["total_reward"], 0.0)
        self.assertIn("gold_is_none_but_prediction_is_not_none", result["penalty_reasons"])

    def test_composite_reward_class_returns_batch_scores(self):
        reward = SpeechRETripleReward()
        rewards = reward(
            completions=["None", "Tom Waits##Person:business/work:Person##Francis Thumm"],
            solution=["None", "Tom Waits##Person:business/work:Person##Francis Thumm"],
            audios=[
                ["/root/autodl-fs/data/SRTE_data/ESRTE/audio/common_voice_en_22927769.wav"],
                ["/root/autodl-fs/data/SRTE_data/ESRTE/audio/common_voice_en_20964299.wav"],
            ],
        )

        self.assertEqual(len(rewards), 2)
        self.assertAlmostEqual(rewards[0], 1.0)
        self.assertAlmostEqual(rewards[1], 1.0)

    def test_debug_reward_cases_returns_examples(self):
        results = debug_reward_cases("CSRTE")
        self.assertGreaterEqual(len(results), 4)
        self.assertTrue(all("rewards" in item for item in results))


if __name__ == "__main__":
    unittest.main()
