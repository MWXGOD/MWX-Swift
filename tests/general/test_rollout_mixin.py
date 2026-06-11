from types import SimpleNamespace

from swift.infer_engine import RequestConfig
from swift.infer_engine.protocol import RolloutInferRequest
from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin


def test_colocate_rollout_uses_rollout_infer_requests():
    inputs = [{
        'messages': [{'role': 'user', 'content': 'hello'}],
        'solution': 'world',
        'prompt_id': 'prompt_0',
        'request_id': 'chatcmpl-test-request',
    }]
    request_config = RequestConfig()
    captured = {}

    trainer = SimpleNamespace(vllm_tensor_parallel_size=1, tp_group=None)
    expected_requests = RolloutTrainerMixin.inputs2requests(
        SimpleNamespace(args=SimpleNamespace(vllm_server_pass_dataset=False), multi_turn_scheduler=None), inputs)

    def _engine_infer(*, infer_requests, request_config):
        captured['infer_requests'] = infer_requests
        captured['request_config'] = request_config
        return ['ok']

    trainer.inputs2requests = lambda rollout_inputs: expected_requests
    trainer._engine_infer = _engine_infer

    outputs = RolloutTrainerMixin._colocate_rollout(trainer, inputs, request_config)

    assert outputs == ['ok']
    assert captured['request_config'] is request_config
    assert captured['infer_requests'] == expected_requests
    assert isinstance(captured['infer_requests'][0], RolloutInferRequest)
    assert captured['infer_requests'][0].uuid == 'chatcmpl-test-request'
    assert captured['infer_requests'][0].data_dict == {}
    assert captured['infer_requests'][0].messages == [{'role': 'user', 'content': 'hello'}]
