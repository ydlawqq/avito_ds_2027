"""Токенизация, окна, датасет и батчинг (§3 ноутбука extraction(1).ipynb).

Окна инференса покрывают все токены (head+tail, скользящие с шагом stride, хвостовое).
Режим обучения train_windows='all' берёт те же окна, что соберёт predict(), и подписывает
метки: окно, где спан лежит целиком, — спан, остальные окна диалога — «нет ответа».
"""
import functools
import math
import random
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

# --- sync:begin extraction(1).ipynb token_positions token_at span_tokens head_tail span_window train_window eval_windows SpanDataset ---
def token_positions(row, tokenizer):
    """Токены text (без [CLS]/[SEP]), их смещения и маска «токен внутри реплики покупателя»."""
    encoded = tokenizer(row['text'], add_special_tokens=False, truncation=False,
                        return_offsets_mapping=True)
    offsets = np.array(encoded['offset_mapping'], dtype=np.int64).reshape(-1, 2)
    buyer_spans = np.array([(m['start'], m['end']) for m in row['messages'] if m['is_buyer']],
                           dtype=np.int64).reshape(-1, 2)
    buyer = ((offsets[:, None, 0] >= buyer_spans[None, :, 0])
             & (offsets[:, None, 1] <= buyer_spans[None, :, 1])).any(axis=1)
    return np.asarray(encoded['input_ids'], dtype=np.int64), offsets, buyer


def token_at(offsets, char):
    """Индекс токена, содержащего символ с позицией char; None, если не найден."""
    idx = int(np.searchsorted(offsets[:, 0], char, side='right')) - 1
    if idx < 0 or char >= offsets[idx, 1]:
        return None
    return idx


def span_tokens(row, offsets, buyer):
    """Позиции токенов начала/конца спана в text или (None, причина)."""
    span = row['span']
    start = token_at(offsets, span['start'])
    end = token_at(offsets, span['end'] - 1)
    if start is None or end is None or end < start:
        return None, 'span_misaligned'
    if not buyer[start] or not buyer[end]:
        return None, 'span_outside_buyer'
    return (int(start), int(end)), None


def head_tail(n, max_len, tail_tokens):
    """Усечение как в model_1: content = max_len-2 позиций ([CLS]/[SEP] добавит датасет — итого max_len)."""
    content = max_len - 2
    if n <= content:
        return list(range(n))
    return list(range(content - tail_tokens)) + list(range(n - tail_tokens, n))


def span_window(n, max_len, tail_tokens, start, end):
    """Окно, в котором спан [start, end) идёт перед хвостом из tail_tokens позиций."""
    content = max_len - 2
    stop = min(n, end + tail_tokens)
    return list(range(max(0, stop - content), stop))


def train_window(n, max_len, tail_tokens, start, end):
    """Одно окно обучения: head+tail, если спан целиком в нём, иначе окно со спаном."""
    content = max_len - 2
    window = head_tail(n, max_len, tail_tokens)
    if n <= content or end - 1 < content - tail_tokens or start >= n - tail_tokens:
        return window
    return span_window(n, max_len, tail_tokens, start, end)


def eval_windows(n, max_len, tail_tokens, stride):
    """Окна инференса: короткий диалог — одно; длинный — head+tail, скользящие и хвостовое."""
    content = max_len - 2
    if n <= content:
        return [list(range(n))]
    windows = [head_tail(n, max_len, tail_tokens)]
    begin = content - tail_tokens
    while begin < n - content:
        windows.append(list(range(begin, begin + content)))
        begin += stride
    windows.append(list(range(n - content, n)))
    return windows


class SpanDataset(Dataset):
    """Окна диалогов. mode='train' — одно окно на диалог (start/end; 0=[CLS] — «нет цены»);
    mode='eval' — все окна без меток. Позиции в координатах окна: 0 — [CLS], 1.. — токены."""

    def __init__(self, rows, tokenizer, cfg, mode):
        if not cfg['stride'] < cfg['max_len']:
            raise ValueError('stride должен быть меньше max_len')
        cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
        if cls_id is None or sep_id is None:
            raise ValueError(f'У токенизатора {cfg["model"]} нет cls/sep токенов')
        self.windows = []
        self.skipped = Counter()
        for row_idx, row in enumerate(rows):
            ids, offsets, buyer = token_positions(row, tokenizer)
            pair, drop_reason = None, None
            if mode == 'train' and row['span'] is not None:
                pair, drop_reason = span_tokens(row, offsets, buyer)
            if mode == 'train':
                if drop_reason is not None:
                    self.skipped[drop_reason] += 1
                    continue
                if pair is None:
                    window = head_tail(len(ids), cfg['max_len'], cfg['tail_tokens'])
                    start = end = 0
                else:
                    window = train_window(len(ids), cfg['max_len'], cfg['tail_tokens'],
                                          pair[0], pair[1])
                    if pair[0] not in window or pair[1] not in window:
                        self.skipped['span_window_fail'] += 1
                        continue
                    positions = {token: pos for pos, token in enumerate(window)}
                    start, end = positions[pair[0]] + 1, positions[pair[1]] + 1
                self.windows.append({
                    'row': row_idx,
                    'ids': np.concatenate([[cls_id], ids[window], [sep_id]]).astype(np.int64),
                    'offsets': np.concatenate([[[0, 0]], offsets[window], [[0, 0]]]).astype(np.int64),
                    'buyer': np.concatenate([[False], buyer[window], [False]]),
                    'start': start,
                    'end': end,
                })
            else:
                for window in eval_windows(len(ids), cfg['max_len'], cfg['tail_tokens'], cfg['stride']):
                    self.windows.append({
                        'row': row_idx,
                        'ids': np.concatenate([[cls_id], ids[window], [sep_id]]).astype(np.int64),
                        'offsets': np.concatenate([[[0, 0]], offsets[window], [[0, 0]]]).astype(np.int64),
                        'buyer': np.concatenate([[False], buyer[window], [False]]),
                    })

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return self.windows[idx]

# --- sync:end ---


def _collate(batch, pad_token_id):
    """Коллатор на уровне модуля: DataLoader с num_workers>0 пиклит его на Python >= 3.14
    (start-method forkserver), локальные замыкания не пиклируются."""
    width = max(len(item['ids']) for item in batch)
    input_ids = torch.full((len(batch), width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
    buyer = torch.zeros((len(batch), width), dtype=torch.bool)
    starts, ends, rows = [], [], []
    for i, item in enumerate(batch):
        n = len(item['ids'])
        input_ids[i, :n] = torch.from_numpy(item['ids'])
        attention_mask[i, :n] = 1
        buyer[i, :n] = torch.from_numpy(item['buyer'])
        starts.append(item.get('start', 0))
        ends.append(item.get('end', 0))
        rows.append(item['row'])
    return (input_ids, attention_mask, buyer,
            torch.tensor(starts, dtype=torch.long), torch.tensor(ends, dtype=torch.long),
            torch.tensor(rows, dtype=torch.long))


def make_collate_fn(pad_token_id):
    return functools.partial(_collate, pad_token_id=pad_token_id)


# --- sync:begin extraction(1).ipynb VerticalBatchSampler vertical_groups all_train_windows ---
class VerticalBatchSampler(Sampler):
    """batch_sampler: батчи однородны по вертикали. Эпоха покрывает те же окна, что и
    shuffle=True (каждое ровно один раз, drop_last=False) — A/B с бейзлайном честный;
    от эпохи к эпохе меняются порядок батчей и порядок окон внутри вертикалей.
    План детерминирован: семплеры с одним seed выдают одинаковые последовательности батчей.

    balanced=True — поровну батчей на вертикаль (вертикали видны градиентом одинаково часто):
    цель эпохи — средний размер вертикали; крупные подвыбираются, мелкие ресемплятся
    с возвращением. Длина эпохи та же, гарантия «каждое окно ровно один раз» снимается."""

    def __init__(self, group_ids, batch_size, seed, balanced=False):
        if batch_size < 1:
            raise ValueError('batch_size должен быть >= 1')
        self.batch_size, self.balanced = batch_size, balanced
        self._rng = random.Random(seed)
        self._groups = {}
        for idx, group in enumerate(group_ids):
            self._groups.setdefault(group, []).append(idx)
        self._target = math.ceil(len(group_ids) / len(self._groups)) if self._groups else 0

    def __len__(self):
        if not self.balanced:
            return sum(math.ceil(len(indices) / self.batch_size)
                       for indices in self._groups.values())
        return len(self._groups) * math.ceil(self._target / self.batch_size)

    def __iter__(self):
        batches = []
        for indices in self._groups.values():
            if self.balanced:
                drawn = indices[:]  # копия: хранилище не мутируем — полная группа нужна следующей эпохе
                self._rng.shuffle(drawn)
                while len(drawn) < self._target:
                    drawn.append(drawn[self._rng.randrange(len(drawn))])
                drawn = drawn[:self._target]
            else:
                self._rng.shuffle(indices)
                drawn = indices
            for begin in range(0, len(drawn), self.batch_size):
                batches.append(drawn[begin:begin + self.batch_size])
        self._rng.shuffle(batches)
        return iter(batches)


def vertical_groups(dataset, rows, by_price=False):
    """Вертикаль каждого окна датасета — по строке, из которой окно собрано ('row' окна).
    by_price=True — метка группы (вертикаль, есть ли цена): для балансировки «вертикаль × цена»."""
    verticals = [row['vertical'] for row in rows]
    if not by_price:
        return [verticals[item['row']] for item in dataset.windows]
    has_price = [row['has_price'] for row in rows]
    return [(verticals[item['row']], has_price[item['row']]) for item in dataset.windows]


def all_train_windows(rows, tokenizer, cfg):
    """Датасет обучения «все окна»: окна те же, что соберёт predict() (eval-режим SpanDataset);
    окно, где спан лежит целиком, получает метку спана, остальные окна диалога — «нет ответа»."""
    dataset = SpanDataset(rows, tokenizer, cfg, mode='eval')
    by_row = {}
    for index, item in enumerate(dataset.windows):
        by_row.setdefault(item['row'], []).append(index)
    kept, skipped = [], Counter()
    for row_idx, row in enumerate(rows):
        indices = by_row.get(row_idx, [])
        for index in indices:
            dataset.windows[index].update(start=0, end=0)
        if row['span'] is not None:
            ids, offsets, buyer = token_positions(row, tokenizer)
            pair, drop_reason = span_tokens(row, offsets, buyer)
            if drop_reason is not None:
                skipped[drop_reason] += 1
                continue
            windows = eval_windows(len(ids), cfg['max_len'], cfg['tail_tokens'], cfg['stride'])
            labeled = 0
            for index, window in zip(indices, windows):
                if pair[0] in window and pair[1] in window:
                    positions = {token: pos for pos, token in enumerate(window)}
                    dataset.windows[index].update(start=positions[pair[0]] + 1,
                                                  end=positions[pair[1]] + 1)
                    labeled += 1
            if not labeled:
                skipped['span_in_no_window'] += 1
                continue
        kept.extend(indices)
    dataset.windows = [dataset.windows[index] for index in kept]
    dataset.skipped = skipped
    return dataset

# --- sync:end ---
