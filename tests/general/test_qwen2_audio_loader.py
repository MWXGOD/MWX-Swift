from types import SimpleNamespace
from unittest.mock import patch

from swift.model.models.qwen import Qwen2AudioLoader


def _make_loader():
    return Qwen2AudioLoader.__new__(Qwen2AudioLoader)


def test_qwen2_audio_loader_detects_transformers5():
    loader = _make_loader()

    with patch('swift.model.models.qwen.transformers.__version__', '5.6.2'):
        assert loader._is_transformers5() is True


def test_qwen2_audio_loader_detects_transformers4():
    loader = _make_loader()

    with patch('swift.model.models.qwen.transformers.__version__', '4.48.0'):
        assert loader._is_transformers5() is False


def test_qwen2_audio_loader_patches_transformers5_model():
    loader = _make_loader()
    model = SimpleNamespace(generation_config=SimpleNamespace(cache_implementation='hybrid'))

    with patch('swift.model.models.qwen.transformers.__version__', '5.6.2'):
        with patch('swift.model.models.qwen._patch_hybrid_cache_device_update') as patch_helper:
            patched_model = loader._patch_transformers5_model(model)

    assert patched_model is model
    assert model.generation_config.cache_implementation is None
    patch_helper.assert_called_once_with()


def test_qwen2_audio_loader_leaves_transformers4_model_unchanged():
    loader = _make_loader()
    model = SimpleNamespace(generation_config=SimpleNamespace(cache_implementation='hybrid'))

    with patch('swift.model.models.qwen.transformers.__version__', '4.48.0'):
        with patch('swift.model.models.qwen._patch_hybrid_cache_device_update') as patch_helper:
            patched_model = loader._patch_transformers5_model(model)

    assert patched_model is model
    assert model.generation_config.cache_implementation == 'hybrid'
    patch_helper.assert_not_called()
