import json
import os
import unittest
from types import SimpleNamespace


REQUIRED_ENV_VARS = (
    'QWEN2_AUDIO_SMOKE_MODEL',
    'QWEN2_AUDIO_SMOKE_ADAPTER',
    'QWEN2_AUDIO_SMOKE_DATASET',
)


def _load_rows(limit: int):
    rows = []
    with open(os.environ['QWEN2_AUDIO_SMOKE_DATASET'], 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx >= limit:
                break
            rows.append(json.loads(line))
    return rows


def _assert_structured_completion(text: str) -> None:
    text = text.strip()
    assert text
    assert text == 'None' or '##' in text, text


@unittest.skipUnless(all(os.getenv(name) for name in REQUIRED_ENV_VARS),
                     'requires QWEN2_AUDIO_SMOKE_MODEL/QWEN2_AUDIO_SMOKE_ADAPTER/QWEN2_AUDIO_SMOKE_DATASET')
class TestQwen2AudioRuntimeSmoke(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from swift import TransformersEngine

        cls.limit = int(os.getenv('QWEN2_AUDIO_SMOKE_LIMIT', '2'))
        cls.rows = _load_rows(cls.limit)
        cls.engine = TransformersEngine(
            os.environ['QWEN2_AUDIO_SMOKE_MODEL'],
            adapters=[os.environ['QWEN2_AUDIO_SMOKE_ADAPTER']],
            max_batch_size=cls.limit,
        )

    def test_transformers_engine_inference_smoke(self):
        from swift import InferRequest, RequestConfig

        infer_requests = []
        for row in self.rows:
            payload = {'messages': row['messages']}
            if row.get('audios'):
                payload['audios'] = row['audios']
            infer_requests.append(InferRequest(**payload))

        responses = self.engine.infer(
            infer_requests,
            RequestConfig(max_tokens=128, temperature=0.0, top_p=1.0),
        )

        for response in responses:
            _assert_structured_completion(response.choices[0].message.content)

    def test_rollout_request_inference_smoke(self):
        from swift.infer_engine import RequestConfig
        from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin

        trainer_stub = SimpleNamespace(args=SimpleNamespace(vllm_server_pass_dataset=False), multi_turn_scheduler=None)
        rollout_requests = RolloutTrainerMixin.inputs2requests(trainer_stub, self.rows)
        responses = self.engine.infer(
            rollout_requests,
            RequestConfig(max_tokens=128, temperature=0.0, top_p=1.0, return_details=True),
        )

        for response in responses:
            _assert_structured_completion(response.choices[0].message.content)
