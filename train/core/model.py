"""Модель, декодирование окна, предсказание и сборка ответов (§4 ноутбука extraction(1).ipynb).

AutoModelForQuestionAnswering: в softmax допустимы только [CLS] и токены реплик покупателя —
и при обучении, и при декодировании. Диалог = окно с самым уверенным ответом (минимальным
p_none); спан переводится смещениями токенов в дословную подстроку исходного сообщения.
"""
import math

import numpy as np
import torch
from torch.utils.data import DataLoader

from train.core.config import DEVICE
from train.core.spans import span_raw_text
from train.core.windows import SpanDataset, make_collate_fn

# --- sync:begin extraction(1).ipynb forward_logits allowed_log_probs span_loss decode_window predict build_answers ---
def forward_logits(model, input_ids, attention_mask):
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    return out.start_logits.float(), out.end_logits.float()


def allowed_log_probs(logits, buyer):
    """log-softmax по допустимым позициям: [CLS] и токены реплик покупателя."""
    allowed = buyer.clone()
    allowed[:, 0] = True
    return torch.log_softmax(logits.masked_fill(~allowed, torch.finfo(logits.dtype).min), dim=-1)


def span_loss(start_logp, end_logp, start, end, serv=None):
    if serv is None:
        return (torch.nn.functional.nll_loss(start_logp, start)
                + torch.nn.functional.nll_loss(end_logp, end))
    # serv=(вес NONE, вес спана) по частоте классов в train: редкий спан весит больше,
    # ошибка на NONE слабее ошибки на цену
    w_none, w_span = serv
    is_none = (start == 0) & (end == 0)
    weights = torch.where(is_none,
                          start_logp.new_tensor(w_none), start_logp.new_tensor(w_span))
    per_example = (torch.nn.functional.nll_loss(start_logp, start, reduction='none')
                   + torch.nn.functional.nll_loss(end_logp, end, reduction='none'))
    return (per_example * weights).mean()


def decode_window(start_logp, end_logp, buyer_mask, max_span_tokens, top_starts=20):
    """Лучший спан окна и p_none. Возвращает (p_none, start, end) — позиции в окне;
    start=0 — допустимых позиций нет. Спан не пересекает разрывы допустимых позиций."""
    allowed = np.flatnonzero(buyer_mask)
    if not len(allowed):
        return 1.0, 0, 0
    cls_score = math.exp(float(start_logp[0]) + float(end_logp[0]))
    values = start_logp[allowed]
    order = np.argsort(values)[::-1][:top_starts]
    gaps = np.flatnonzero(np.diff(allowed) > 1)
    best_score, best_pair = 0.0, (0, 0)
    for rank in order:
        lo = int(rank)
        gap_idx = int(np.searchsorted(gaps, lo, side='left'))
        run_last = int(gaps[gap_idx]) if gap_idx < len(gaps) else len(allowed) - 1
        hi = min(run_last + 1, int(np.searchsorted(allowed, int(allowed[lo]) + max_span_tokens)))
        if hi <= lo:
            continue
        ends = allowed[lo:hi]
        end_pos = int(ends[int(np.argmax(end_logp[ends]))])
        score = math.exp(float(values[rank]) + float(end_logp[end_pos]))
        if score > best_score:
            best_score = score
            best_pair = (int(allowed[lo]), end_pos)
    p_none = cls_score / (cls_score + best_score)
    return p_none, best_pair[0], best_pair[1]


@torch.no_grad()
def predict(model, tokenizer, rows, cfg):
    """p_none и позиции спана в text для каждого диалога (окно с самым уверенным ответом)."""
    model.eval()
    dataset = SpanDataset(rows, tokenizer, cfg, mode='eval')
    loader = DataLoader(dataset, batch_size=cfg['eval_batch_size'], shuffle=False,
                        collate_fn=make_collate_fn(tokenizer.pad_token_id),
                        num_workers=cfg['num_workers'])
    best = {}
    cursor = 0
    for input_ids, attention_mask, buyer, _starts, _ends, row_ids in loader:
        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        buyer = buyer.to(DEVICE)
        start_logits, end_logits = forward_logits(model, input_ids, attention_mask)
        start_logp = allowed_log_probs(start_logits, buyer).cpu().numpy()
        end_logp = allowed_log_probs(end_logits, buyer).cpu().numpy()
        for k in range(len(row_ids)):
            item = dataset.windows[cursor]
            cursor += 1
            p_none, s, e = decode_window(start_logp[k], end_logp[k], item['buyer'],
                                         cfg['max_span_tokens'])
            row_idx = int(row_ids[k])
            if s == 0:
                if row_idx not in best:
                    best[row_idx] = (1.0, None, None)
            else:
                cs = int(item['offsets'][s][0])
                ce = int(item['offsets'][e][1])
                current = best.get(row_idx)
                if current is None or p_none < current[0]:
                    best[row_idx] = (float(p_none), cs, ce)
    results = []
    for row_idx in range(len(rows)):
        p_none, cs, ce = best.get(row_idx, (1.0, None, None))
        results.append({'p_none': float(p_none), 'cs': cs, 'ce': ce})
    return results


def build_answers(rows, predicts, threshold, gate=None, gate_threshold=None):
    """Ответы экстрактора: NONE при p_none >= threshold; спан — дословная подстрока текста.
    gate (p_none классификатора модели 1) >= gate_threshold отправляет диалог в NONE
    до экстрактора."""
    answers = []
    for idx, (row, record) in enumerate(zip(rows, predicts)):
        pred, p_none = 'NONE', float(record['p_none'])
        if gate is not None and gate[idx] >= gate_threshold:
            p_none = 1.0
        elif record['cs'] is not None and record['p_none'] < threshold:
            pred, _single = span_raw_text(row, record['cs'], record['ce'])
        answers.append({'chat_id': row['chat_id'], 'vertical': row['vertical'],
                        'target': row['target'], 'p_none': p_none, 'pred': pred})
    return answers

# --- sync:end ---
