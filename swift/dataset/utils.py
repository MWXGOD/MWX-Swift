# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import os
from copy import deepcopy
import numpy as np
import tempfile
from datasets import Dataset as HfDataset
from modelscope.hub.utils.utils import get_cache_dir
from torch.utils.data import Dataset
from typing import Any, Callable, Dict, Optional, Sequence, Union

from swift.template import MaxLengthError, Template
from swift.utils import get_logger
from .preprocessor import RowPreprocessor

logger = get_logger()

_KNOWN_TARGET_SUFFIXES = ('<|endoftext|>', '<|im_end|>', '</s>', '<eos>')


def sample_dataset(
        dataset: HfDataset,
        dataset_sample: Optional[int],
        shuffle: bool = True,
        random_state: Optional[np.random.RandomState] = None,
        shuffle_all: bool = False,  # For compatibility, this defaults to False.
) -> HfDataset:
    """Sample dataset by a dataset_sample number
    Args:
        dataset: The dataset instance, iterable dataset is not supported
        dataset_sample: The sample number
        shuffle: Whether to perform random sampling on non-streaming datasets
        random_state: The random state
    Returns:
        The sampled dataset
    """
    if dataset_sample is None:
        return dataset

    n_repeat_sample = dataset_sample // len(dataset)
    n_remain_sample = dataset_sample % len(dataset)
    if n_repeat_sample >= 1 and n_remain_sample >= 1:
        logger.warning(f'dataset_sample:{dataset_sample} is greater than len(dataset):{len(dataset)}, '
                       'repeated sampling will be performed.')
    idx = np.tile(range(len(dataset)), n_repeat_sample)
    if random_state is None:
        random_state = np.random.RandomState()
    if n_remain_sample >= 1:
        if shuffle:
            idx_remain = random_state.permutation(len(dataset))[:n_remain_sample]
        else:
            idx_remain = np.arange(n_remain_sample)
        idx = np.concatenate([idx, idx_remain])
    if n_repeat_sample >= 1 and shuffle and shuffle_all:
        random_state.shuffle(idx)
    dataset = dataset.select(idx)
    return dataset


class LazyLLMDataset(Dataset):
    """This class if used to lazy tokenize the dataset, and skips bad ones when training"""

    def __init__(self,
                 dataset: HfDataset,
                 encode_func: Callable[[Dict[str, Any]], Dict[str, Any]],
                 *,
                 row_preprocess_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
                 n_try_fetch: int = 10,
                 strict: bool = False,
                 random_state: Optional[Union[np.random.RandomState, int]] = None,
                 traceback_limit: int = 10) -> None:
        self.dataset = dataset
        self.encode_func = encode_func
        self.row_preprocess_fn = row_preprocess_fn

        n_try_fetch = 1 if strict else min(n_try_fetch, len(self.dataset))
        assert n_try_fetch >= 1
        self.strict = strict
        self.n_try_fetch = n_try_fetch

        if not isinstance(random_state, np.random.RandomState):
            random_state = np.random.RandomState(random_state)
        self.random_state = random_state

        self.traceback_limit = traceback_limit
        self._traceback_counter = 0
        self._idx = 0
        self._idx_list = self.random_state.permutation(len(self.dataset)).tolist()

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if isinstance(idx, str):
            return self.dataset[idx]
        for i in range(self.n_try_fetch):
            if i > 0:
                idx = self._idx_list[self._idx]
                self._idx = (self._idx + 1) % len(self.dataset)
            data = self.dataset[idx]
            try:
                if self.row_preprocess_fn is not None:
                    data = self.row_preprocess_fn(data)
                return self.encode_func(data, return_length=True)
            except Exception as e:
                if self.strict:
                    logger.warning('To avoid errors, you can pass `strict=False`.')
                    raise
                if isinstance(e, MaxLengthError):
                    continue
                if self.traceback_limit is not None and self._traceback_counter < self.traceback_limit:
                    import traceback
                    logger.info(traceback.format_exc())
                    logger.warning('👆👆👆There are errors in the template.encode, '
                                   'and another piece of data will be randomly selected.')
                    self._traceback_counter += 1

        raise ValueError('Failed to retrieve the dataset. You can avoid this issue by increasing `max_length` or '
                         'modifying the `truncation_strategy`.')

    def __len__(self) -> int:
        return len(self.dataset)


class EncodePreprocessor(RowPreprocessor):

    def __init__(self,
                 template: 'Template',
                 row_preprocess_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None):
        super().__init__()
        self.template = template
        self.row_preprocess_fn = row_preprocess_fn

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.row_preprocess_fn is not None:
            row = self.row_preprocess_fn(row)
        return self.template.encode(row, return_length=True)


def _strip_known_target_suffixes(content: str, suffixes: Sequence[str] = _KNOWN_TARGET_SUFFIXES) -> tuple[str, str]:
    stripped = content.rstrip()
    suffix = ''
    while True:
        matched = False
        for token in suffixes:
            if stripped.endswith(token):
                stripped = stripped[:-len(token)]
                suffix = token + suffix
                matched = True
                break
        if not matched:
            break
    return stripped, suffix


class TargetTripleShuffle:

    def __init__(self,
                 *,
                 enabled: bool = False,
                 separator: str = '$$',
                 inner_separator: str = '##',
                 random_state: Optional[Union[np.random.RandomState, int]] = None) -> None:
        self.enabled = enabled
        self.separator = separator
        self.inner_separator = inner_separator

        if isinstance(random_state, np.random.RandomState):
            seed = int(random_state.randint(0, np.iinfo(np.int32).max))
        else:
            seed = random_state
        self.seed = 42 if seed is None else int(seed)
        self._pid = None
        self._random_state = None

    def _get_random_state(self) -> np.random.RandomState:
        pid = os.getpid()
        if self._random_state is None or self._pid != pid:
            self._random_state = np.random.RandomState(self.seed + pid)
            self._pid = pid
        return self._random_state

    def __call__(self, row: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled:
            return row

        messages = row.get('messages')
        if not messages:
            return row
        last_message = messages[-1]
        if last_message.get('role') != 'assistant':
            return row

        content = last_message.get('content')
        if not isinstance(content, str) or self.separator not in content:
            return row

        body, suffix = _strip_known_target_suffixes(content)
        triples = [triple for triple in body.split(self.separator) if triple]
        if len(triples) <= 1:
            return row
        if not all(triple.count(self.inner_separator) >= 2 for triple in triples):
            return row

        perm = self._get_random_state().permutation(len(triples))
        shuffled = [triples[i] for i in perm.tolist()]
        if shuffled == triples:
            return row

        row = dict(row)
        messages = deepcopy(messages)
        messages[-1]['content'] = self.separator.join(shuffled) + suffix
        row['messages'] = messages
        return row


class AddLengthPreprocessor(EncodePreprocessor):

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        encoded = super().preprocess(row)
        row['lengths'] = encoded['lengths']
        return row


TEMP_DIR_POOL = {}


def get_temporary_cache_files_directory(prefix=None):
    if prefix is None:
        import datasets.config
        prefix = datasets.config.TEMP_CACHE_DIR_PREFIX
    if prefix in TEMP_DIR_POOL:
        TEMP_DIR = TEMP_DIR_POOL[prefix]
    else:
        tmp_dir = os.path.join(get_cache_dir(), 'tmp')
        os.makedirs(tmp_dir, exist_ok=True)
        kwargs = {}
        parameters = inspect.signature(tempfile.TemporaryDirectory.__init__).parameters
        if 'ignore_cleanup_errors' in parameters:
            kwargs['ignore_cleanup_errors'] = True
        TEMP_DIR = tempfile.TemporaryDirectory(prefix=prefix, dir=tmp_dir, **kwargs)
        logger.info(f'create tmp_dir: {TEMP_DIR.name}')
        TEMP_DIR_POOL[prefix] = TEMP_DIR

    return TEMP_DIR.name
