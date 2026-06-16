from types import SimpleNamespace

import torch
from unittest.mock import patch

from swift.template.templates.qwen import Qwen2AudioTemplate
from swift.template.template_inputs import StdTemplateInputs


def _fake_processor_outputs(dtype=torch.float32):
    return {
        'input_ids': torch.tensor([[10, 99, 99, 11]], dtype=torch.long),
        'input_features': torch.zeros((1, 2, 3), dtype=dtype),
        'feature_attention_mask': torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
    }


def _make_template(processor, *, torch_dtype=None):
    template = Qwen2AudioTemplate.__new__(Qwen2AudioTemplate)
    template.processor = processor
    template.sampling_rate = 16000
    template.loss_scale = SimpleNamespace(is_loss_scale_binary=False)
    template._tokenize = lambda context, **kwargs: [99] if context == '<|AUDIO|>' else [7]
    template.use_chat_template = True
    template.is_training = False
    template.task_type = 'causal_lm'
    template.template_backend = 'swift'
    template.template_meta = SimpleNamespace(
        default_system='SYSTEM', is_thinking=False, template_type='qwen2_audio', suffix=[])
    template.enable_thinking = False
    template.jinja_enable_thinking_key = 'enable_thinking'
    template._swift_prepare_inputs = lambda inputs: None
    template._swift_encode = lambda inputs: (['<|audio_bos|><|AUDIO|><|audio_eos|>\n'], [1.0], 0)
    template._jinja_encode = template._swift_encode
    template._simplify_context_list = lambda context_list, loss_scale_list, inputs: (context_list, loss_scale_list)
    template._add_dynamic_eos = lambda input_ids, labels, loss_scale, suffix: None
    template._encode_context_list = lambda context_list, loss_scale_list=None: ([], [], [])
    if torch_dtype is not None:
        template.model_info = SimpleNamespace(torch_dtype=torch_dtype)
    return template


class FakeProcessor:

    def __init__(self):
        self.calls = []

    def __call__(self, text, audio, sampling_rate, return_tensors, add_special_tokens):
        self.calls.append({
            'text': text,
            'audio': audio,
            'sampling_rate': sampling_rate,
            'return_tensors': return_tensors,
            'add_special_tokens': add_special_tokens,
        })
        return _fake_processor_outputs()


def test_qwen2_audio_template_uses_processor_for_audio_expansion():
    fake_audio = torch.zeros(16_000)
    template = _make_template(FakeProcessor())

    encoded = template._encode_context_list_with_processor(
        ['<|audio_bos|><|AUDIO|><|audio_eos|>\n', 'plain-text'],
        [1.0, 0.0],
        [fake_audio],
    )

    assert len(template.processor.calls) == 1
    assert template.processor.calls[0]['text'] == '<|audio_bos|><|AUDIO|><|audio_eos|>\n'
    assert template.processor.calls[0]['audio'] == [fake_audio]
    assert template.processor.calls[0]['sampling_rate'] == 16000
    assert template.processor.calls[0]['return_tensors'] == 'pt'
    assert template.processor.calls[0]['add_special_tokens'] is False
    assert encoded['input_ids'] == [10, 99, 99, 11, 7]
    assert encoded['labels'] == [10, -100, -100, 11, -100]
    assert encoded['loss_scale'] == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert encoded['input_features'].shape == (1, 2, 3)
    assert encoded['feature_attention_mask'].tolist() == [[1, 1, 1, 1]]


class FakeProcessorWithAudios:

    def __init__(self):
        self.calls = []

    def __call__(self, text, audios, sampling_rate, return_tensors, add_special_tokens):
        self.calls.append({
            'text': text,
            'audios': audios,
            'sampling_rate': sampling_rate,
            'return_tensors': return_tensors,
            'add_special_tokens': add_special_tokens,
        })
        return _fake_processor_outputs()


def test_qwen2_audio_template_falls_back_to_audios_when_needed():
    fake_audio = torch.zeros(16_000)
    template = _make_template(FakeProcessorWithAudios())

    encoded = template._encode_context_list_with_processor(
        ['<|audio_bos|><|AUDIO|><|audio_eos|>\n'],
        [1.0],
        [fake_audio],
    )

    assert len(template.processor.calls) == 1
    assert template.processor.calls[0]['audios'] == [fake_audio]
    assert encoded['input_ids'] == [10, 99, 99, 11]


class FakeProcessorWithTextKwargs:

    def __init__(self):
        self.calls = []

    def __call__(self, text, audio, sampling_rate, return_tensors, text_kwargs):
        self.calls.append({
            'text': text,
            'audio': audio,
            'sampling_rate': sampling_rate,
            'return_tensors': return_tensors,
            'text_kwargs': text_kwargs,
        })
        return _fake_processor_outputs()


def test_qwen2_audio_template_uses_text_kwargs_and_casts_features():
    fake_audio = torch.zeros(16_000)
    template = _make_template(FakeProcessorWithTextKwargs(), torch_dtype=torch.float16)

    encoded = template._encode_context_list_with_processor(
        ['<|audio_bos|><|AUDIO|><|audio_eos|>\n'],
        [1.0],
        [fake_audio],
    )

    assert template.processor.calls[0]['text_kwargs'] == {'add_special_tokens': False}
    assert encoded['input_features'].dtype == torch.float16


class FakeProcessorWithReturnAttentionMask:

    def __call__(self, text, audio, sampling_rate, return_tensors, text_kwargs, return_attention_mask):
        return _fake_processor_outputs()


def test_qwen2_audio_template_detects_but_does_not_forward_return_attention_mask():
    template = _make_template(FakeProcessorWithReturnAttentionMask())
    config = template._get_processor_call_config()
    kwargs = template._build_processor_kwargs(
        context='<|audio_bos|><|AUDIO|><|audio_eos|>\n',
        context_audios=[torch.zeros(16_000)],
        processor_config=config,
    )

    assert config['supports_return_attention_mask'] is True
    assert 'return_attention_mask' not in kwargs


def test_qwen2_audio_template_encode_uses_processor_audio_path():
    fake_audio = torch.zeros(16_000)
    template = _make_template(FakeProcessor())
    inputs = StdTemplateInputs(messages=[{'role': 'user', 'content': '<audio>\nquestion'}], audios=['fake.wav'])

    with patch('swift.template.templates.qwen.load_batch', return_value=[fake_audio]):
        encoded = template._encode(inputs)

    assert len(template.processor.calls) == 1
    assert template.processor.calls[0]['text'] == '<|audio_bos|><|AUDIO|><|audio_eos|>\n'
    assert template.processor.calls[0]['audio'] == [fake_audio]
    assert encoded['input_ids'] == [10, 99, 99, 11]
    assert encoded['labels'] is None
    assert encoded['loss_scale'] is None


def test_qwen2_audio_template_raises_on_audio_count_mismatch():
    fake_audio = torch.zeros(16_000)
    template = _make_template(FakeProcessor())

    try:
        template._encode_context_list_with_processor(['plain-text'], [0.0], [fake_audio])
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError('Expected ValueError for unused audio inputs')

    assert 'Audio count mismatch' in message


class FakeModelWithLegacyCache:

    def generate(self, input_ids=None, return_legacy_cache=None, **kwargs):
        return input_ids, return_legacy_cache, kwargs


class FakeModelWithoutLegacyCache:

    def generate(self, input_ids=None, **kwargs):
        return input_ids, kwargs


def test_qwen2_audio_template_adds_return_legacy_cache_when_supported():
    template = _make_template(FakeProcessor())
    kwargs = template._maybe_add_return_legacy_cache({}, model=FakeModelWithLegacyCache())

    assert kwargs['return_legacy_cache'] is True


def test_qwen2_audio_template_skips_return_legacy_cache_when_unsupported():
    template = _make_template(FakeProcessor())
    kwargs = template._maybe_add_return_legacy_cache({}, model=FakeModelWithoutLegacyCache())

    assert 'return_legacy_cache' not in kwargs
