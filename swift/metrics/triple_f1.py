from typing import Dict, List, Optional, Sequence
import numpy as np
from transformers.trainer_utils import EvalPrediction
try:
    from swift.utils import Serializer
except Exception:
    class Serializer:  # type: ignore[no-redef]

        @staticmethod
        def from_tensor(tensor):
            return str(tensor)

try:
    from .base import EvalMetrics
except Exception:
    class EvalMetrics:  # type: ignore[no-redef]

        def __init__(self, args=None, trainer=None):
            self.args = args
            self.trainer = trainer


END_OF_TEXT = "<|endoftext|>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"
THINK_CLOSE = "</think>"


def _clean_text(text: Optional[str]) -> str:
    if text is None:
        text = ''
    return str(text).split(END_OF_TEXT)[0].strip()


def extract_answer_text(text: Optional[str]) -> str:
    text = _clean_text(text)
    start = text.rfind(ANSWER_OPEN)
    end = text.rfind(ANSWER_CLOSE)
    if start != -1 and end != -1 and end > start:
        return text[start + len(ANSWER_OPEN):end].strip()

    think_end = text.rfind(THINK_CLOSE)
    if think_end != -1:
        return text[think_end + len(THINK_CLOSE):].strip()

    return text


def text2rte(text: Optional[str]):
    final_ner, final_re, final_rte = [], [], []
    text = extract_answer_text(text)
    for re_item in text.split("$$"):
        re_item = re_item.strip()
        if re_item:
            final_rte.append(re_item)
            re_item_element = re_item.split("##")
            if len(re_item_element) == 3:
                final_ner.append(re_item_element[0])
                final_re.append(re_item_element[1])
                final_ner.append(re_item_element[2])
    return final_rte, final_ner, final_re


def batch_text2rte(batch_text: Sequence[Optional[str]]):
    batch_rte, batch_ner, batch_re = [], [], []
    for text_item in batch_text:
        final_rte, final_ner, final_re = text2rte(text_item)
        batch_rte.append(final_rte)
        batch_ner.append(final_ner)
        batch_re.append(final_re)
    return batch_rte, batch_ner, batch_re


def _normalize_items(items: Sequence[str]) -> List[str]:
    out = []
    for x in items:
        if x is None:
            continue
        x = str(x).strip()
        if not x:
            continue
        if x.lower() == 'none':
            continue
        out.append(x.lower())
    return out


def _safe_prf(correct: float, pred_total: float, gold_total: float):
    p = correct / pred_total if pred_total > 0.0 else 0.0
    r = correct / gold_total if gold_total > 0.0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0.0 else 0.0
    return p, r, f1


def compute_triple_f1_from_texts(preds: Sequence[Optional[str]],
                                 labels: Sequence[Optional[str]]) -> Dict[str, float]:
    """Compute the same aggregate triple F1 used by SFT predict_with_generate eval."""
    if len(preds) != len(labels):
        raise ValueError(f'preds and labels must have the same length, got {len(preds)} and {len(labels)}.')

    p_ner = r_ner = c_ner = 0.0
    p_re = r_re = c_re = 0.0
    p_rte = r_rte = c_rte = 0.0

    batch_rte_lab, batch_ner_lab, batch_re_lab = batch_text2rte(labels)
    batch_rte_gen, batch_ner_gen, batch_re_gen = batch_text2rte(preds)

    print("batch_rte_lab:", batch_rte_lab[0:2])
    print("batch_rte_gen:", batch_rte_gen[0:2])
    
    for lab, pred in zip(batch_rte_lab, batch_rte_gen):
        lab = _normalize_items(lab)
        pred = _normalize_items(pred)
        p_rte += len(set(pred))
        r_rte += len(set(lab))
        c_rte += len(set(pred) & set(lab))

    for lab, pred in zip(batch_ner_lab, batch_ner_gen):
        lab = _normalize_items(lab)
        pred = _normalize_items(pred)
        p_ner += len(set(pred))
        r_ner += len(set(lab))
        c_ner += len(set(pred) & set(lab))

    for lab, pred in zip(batch_re_lab, batch_re_gen):
        lab = _normalize_items(lab)
        pred = _normalize_items(pred)
        p_re += len(set(pred))
        r_re += len(set(lab))
        c_re += len(set(pred) & set(lab))

    p_ner_v, r_ner_v, f1_ner = _safe_prf(c_ner, p_ner, r_ner)
    p_re_v, r_re_v, f1_re = _safe_prf(c_re, p_re, r_re)
    p_rte_v, r_rte_v, f1_rte = _safe_prf(c_rte, p_rte, r_rte)
    return {
        'f1': f1_rte,
        'rte_p': p_rte_v,
        'rte_r': r_rte_v,
        'rte_f1': f1_rte,
        'ner_p': p_ner_v,
        'ner_r': r_ner_v,
        'ner_f1': f1_ner,
        're_p': p_re_v,
        're_r': r_re_v,
        're_f1': f1_re,
    }


class TripleF1Metrics(EvalMetrics):

    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.reset_metrics()

    def preprocess_logits_for_metrics(self, logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        if hasattr(logits, 'dim') and logits.dim() == 3:
            logits = logits.argmax(dim=-1)
        return logits

    def reset_metrics(self):
        self.P_NER = 0.0
        self.R_NER = 0.0
        self.C_NER = 0.0
        self.P_RE = 0.0
        self.R_RE = 0.0
        self.C_RE = 0.0
        self.P_RTE = 0.0
        self.R_RTE = 0.0
        self.C_RTE = 0.0

    def _get_tokenizer(self):
        processor = getattr(self.trainer, 'processing_class', None)
        if processor is not None:
            if hasattr(processor, 'tokenizer') and processor.tokenizer is not None:
                tokenizer = processor.tokenizer
            else:
                tokenizer = processor
        else:
            tokenizer = getattr(self.trainer, 'tokenizer', None)

        if tokenizer is None:
            raise ValueError('Cannot find tokenizer.')
        if not hasattr(tokenizer, 'batch_decode'):
            raise ValueError(f'Found object {type(tokenizer)}, but it has no batch_decode method.')
        return tokenizer

    def _safe_decode_batch(self, batch_ids) -> List[str]:
        if isinstance(batch_ids, tuple):
            batch_ids = batch_ids[0]

        batch_ids = np.array(batch_ids)

        # 如果是 logits，先转 token/index
        if batch_ids.ndim == 3:
            batch_ids = batch_ids.argmax(axis=-1)

        if batch_ids.ndim != 2:
            raise ValueError(f'Unexpected batch_ids shape for decode: {batch_ids.shape}')

        texts = []
        for i in range(len(batch_ids)):
            text = Serializer.from_tensor(batch_ids[i])
            texts.append(_clean_text(text))

        return texts

    def text2rte(self, text: str):
        return text2rte(text)

    def batch_text2rte(self, batch_text):
        return batch_text2rte(batch_text)

    def _normalize_items(self, items: List[str]) -> List[str]:
        return _normalize_items(items)

    def compute_metric_step_update_4_rte(self, batch_rte_lab, batch_rte_gen):
        for brl, brp in zip(batch_rte_lab, batch_rte_gen):
            brl = self._normalize_items(brl)
            brp = self._normalize_items(brp)
            self.P_RTE += len(set(brp))
            self.R_RTE += len(set(brl))
            self.C_RTE += len(set(brp) & set(brl))

    def compute_metric_step_update_4_ner(self, batch_ner_lab, batch_ner_gen):
        for brl, brp in zip(batch_ner_lab, batch_ner_gen):
            brl = self._normalize_items(brl)
            brp = self._normalize_items(brp)
            self.P_NER += len(set(brp))
            self.R_NER += len(set(brl))
            self.C_NER += len(set(brp) & set(brl))

    def compute_metric_step_update_4_re(self, batch_re_lab, batch_re_gen):
        for brl, brp in zip(batch_re_lab, batch_re_gen):
            brl = self._normalize_items(brl)
            brp = self._normalize_items(brp)
            self.P_RE += len(set(brp))
            self.R_RE += len(set(brl))
            self.C_RE += len(set(brp) & set(brl))

    def _safe_prf(self, correct: float, pred_total: float, gold_total: float):
        return _safe_prf(correct, pred_total, gold_total)

    def compute_final_metrics(self) -> Dict[str, float]:
        P_NER, R_NER, F1_NER = self._safe_prf(self.C_NER, self.P_NER, self.R_NER)
        P_RE, R_RE, F1_RE = self._safe_prf(self.C_RE, self.P_RE, self.R_RE)
        P_RTE, R_RTE, F1_RTE = self._safe_prf(self.C_RTE, self.P_RTE, self.R_RTE)
        return {
            'f1': F1_RTE,
            'rte_p': P_RTE, 'rte_r': R_RTE, 'rte_f1': F1_RTE,
            'ner_p': P_NER, 'ner_r': R_NER, 'ner_f1': F1_NER,
            're_p': P_RE, 're_r': R_RE, 're_f1': F1_RE,
        }

    def compute_metrics(self, eval_prediction: EvalPrediction) -> Dict[str, float]:
        self.reset_metrics()

        preds = eval_prediction.predictions
        labels = eval_prediction.label_ids
        # tokenizer = self._get_tokenizer()

        gen_text_batch = self._safe_decode_batch(preds)
        lab_text_batch = self._safe_decode_batch(labels)

        print('pred sample:', gen_text_batch[:2])
        print('label sample:', lab_text_batch[:2])

        return compute_triple_f1_from_texts(gen_text_batch, lab_text_batch)

def self_test():
    """Run basic self tests for triple F1 metric parsing and scoring."""

    labels = [
        "<answer>A##rel1##B$$C##rel2##D</answer>",
        "<answer>foo##rel3##bar</answer>",
        "<answer>none</answer>",
    ]

    preds = [
        "<answer>A##rel1##B$$X##rel2##Y</answer>",  # 1 triple correct, rel2 correct, A/B correct
        "<think>xxx</think>foo##rel3##bar",         # test </think> fallback
        "<answer></answer>",
    ]

    metrics = compute_triple_f1_from_texts(preds, labels)

    print(metrics)

    # RTE:
    # gold triples: 3
    # pred triples: 3
    # correct triples: 2
    assert abs(metrics["rte_p"] - 2 / 3) < 1e-8
    assert abs(metrics["rte_r"] - 2 / 3) < 1e-8
    assert abs(metrics["rte_f1"] - 2 / 3) < 1e-8

    # RE:
    # gold rels: rel1, rel2, rel3 => 3
    # pred rels: rel1, rel2, rel3 => 3
    # correct rels: 3
    assert metrics["re_p"] == 1.0
    assert metrics["re_r"] == 1.0
    assert metrics["re_f1"] == 1.0

    # NER:
    # gold ents: A,B,C,D,foo,bar => 6
    # pred ents: A,B,X,Y,foo,bar => 6
    # correct ents: A,B,foo,bar => 4
    assert abs(metrics["ner_p"] - 4 / 6) < 1e-8
    assert abs(metrics["ner_r"] - 4 / 6) < 1e-8
    assert abs(metrics["ner_f1"] - 4 / 6) < 1e-8

    # extract_answer_text tests
    assert extract_answer_text("xxx<answer>abc</answer>yyy") == "abc"
    assert extract_answer_text("<think>reason</think>final") == "final"
    assert extract_answer_text("raw answer") == "raw answer"

    # text2rte tests
    rte, ner, re = text2rte("<answer>A##r##B$$C##s##D</answer>")
    assert rte == ["A##r##B", "C##s##D"]
    assert ner == ["A", "B", "C", "D"]
    assert re == ["r", "s"]

    print("All self tests passed.")


if __name__ == "__main__":
    self_test()
