"""Самопроверки пайплайна на синтетике (из ноутбука extraction(1).ipynb).

Ловят ошибки оффсетов, окон, меток, декодирования, скорера, калибровки порогов и FGM до
обучения. Запуск: make selftest (python -m train.selftest) — секунды, без GPU и данных.
"""
import math
import re
from collections import Counter

import numpy as np
import torch

from train.core.config import PERSON_RE, WHITESPACE_RE
from train.core.data import build_dialogue, normalize_with_map
from train.core.metrics import build_answers_vertical, calibrate_vertical_thresholds, vertical_f1
from train.core.model import decode_window
from train.core.spans import locate_span, raw_to_norm, span_raw_text
from train.stages.training import FGM
from train.core.windows import (
    SpanDataset,
    VerticalBatchSampler,
    all_train_windows,
    eval_windows,
    head_tail,
    make_collate_fn,
    train_window,
    vertical_groups,
)


def _self_test_helpers():
    # 1. normalize_with_map совпадает с нормализацией model_1; карта той же длины и неубывающая
    for raw in ['За 500 отдадите?', 'Добрый день, <PERSON_NAME-#3>! \nМогу дать 12  500.',
                '  <IMAGE>  ', 'пят\n\nтысяч', '', 'просто текст', '<PERSON_NAME-#1>\n']:
        text, raw_index = normalize_with_map(raw)
        expected = WHITESPACE_RE.sub(' ', PERSON_RE.sub('<PERSON_NAME>', raw)).strip()
        assert text == expected, (raw, text, expected)
        assert len(text) == len(raw_index)
        assert all(a <= b for a, b in zip(raw_index, raw_index[1:]))

    # 2. полный цикл разметки: цель с пробельной разницей находится flex-ом,
    #    спан в text нормализован, а карта возвращает исходный текст дословно
    messages = [
        {'side': True, 'text': 'Дорого. 13 тысяч.'},
        {'side': False, 'text': 'Добрый день! Могу дать 12  500.'},
    ]
    row = {'vertical': 'Goods', 'target': '12 500', 'has_price': True, **build_dialogue('Goods', messages)}
    message_idx, raw_start, raw_end, how = locate_span(row)
    assert how == 'flex', how
    message = row['messages'][message_idx]
    start, end = raw_to_norm(message, raw_start, raw_end)
    assert row['text'][start:end] == '12 500', row['text'][start:end]
    assert message['raw'][raw_start:raw_end] == '12  500', message['raw'][raw_start:raw_end]
    raw_back, single = span_raw_text(row, start, end)
    assert raw_back == '12  500' and single, (raw_back, single)

    # 3. границы по цифрам: цель не внутри другого числа, но склейка со словом валидна
    row2 = {'vertical': 'Goods', 'target': '000', 'has_price': True,
            **build_dialogue('Goods', [{'side': False, 'text': 'за 1000 отдаю'}])}
    assert locate_span(row2) is None
    row3 = {'vertical': 'Goods', 'target': '1000', 'has_price': True,
            **build_dialogue('Goods', [{'side': False, 'text': 'за 1000 отдаю'}])}
    assert locate_span(row3) is not None
    row4 = {'vertical': 'Goods', 'target': '6000', 'has_price': True,
            **build_dialogue('Goods', [{'side': False, 'text': 'машинка актуално | 6000заберу'}])}
    idx4, raw_start4, raw_end4, how4 = locate_span(row4)
    assert how4 == 'exact', how4
    message4 = row4['messages'][idx4]
    assert message4['raw'][raw_start4:raw_end4] == '6000', message4['raw'][raw_start4:raw_end4]
    # 4. цель с пробелом против склейки без пробелов — flex
    row5 = {'vertical': 'Goods', 'target': '12 тысяч', 'has_price': True,
            **build_dialogue('Goods', [{'side': False, 'text': 'ну 12тысяч максимум'}])}
    idx5, raw_start5, raw_end5, how5 = locate_span(row5)
    assert how5 == 'flex', how5
    assert row5['messages'][idx5]['raw'][raw_start5:raw_end5] == '12тысяч'
    print('Самопроверка вспомогательных функций: OK')


def _self_test_windows():
    # окна покрывают все позиции и не длиннее max_len-2 ([CLS]/[SEP] добавит датасет);
    # скользящие/хвостовое — непрерывные диапазоны, head+tail намеренно сшит (начало + конец диалога)
    for n in (0, 1, 10, 511, 512, 513, 600, 896, 897, 1280, 2000, 5000):
        covered = set()
        for window in eval_windows(n, 512, 128, 384):
            if window:
                assert len(window) <= 512 - 2, len(window)
                assert window == sorted(set(window)), window
                assert 0 <= window[0] and window[-1] < n, window
                if window != head_tail(n, 512, 128):
                    assert window == list(range(window[0], window[-1] + 1)), window
            covered.update(window)
        assert covered == set(range(n)), n
    # окно обучения содержит спан целиком (в т.ч. из отрезанной середины и через шов head/хвост)
    for n, start, end in [(600, 100, 103), (600, 400, 403), (900, 500, 510),
                          (1500, 700, 705), (300, 100, 103), (700, 650, 652),
                          (682, 553, 560), (600, 370, 390)]:
        window = train_window(n, 512, 128, start, end)
        assert len(window) <= 512 - 2, len(window)
        assert start in window and (end - 1) in window, (n, start, end, window)
    # спан в хвосте -> окно head+tail
    window = train_window(700, 512, 128, 640, 645)
    assert window == head_tail(700, 512, 128)
    print('Самопроверка окон: OK')


class _FakeTokenizer:
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def __call__(self, text, **_kwargs):
        tokens = list(re.finditer(r'\S+', text))
        return {'input_ids': [int.from_bytes(token.group().encode('utf-8')[:4], 'little') + 10
                              for token in tokens],
                'offset_mapping': [(token.start(), token.end()) for token in tokens]}


def _self_test_dataset():
    # метки обучения лежат в допустимых позициях: [CLS] для NONE, токены покупателя — для спана
    cfg = {'max_len': 512, 'tail_tokens': 128, 'stride': 384}

    def build_row(text, target):
        row = {'vertical': 'Goods', 'target': target, 'has_price': target is not None,
               **build_dialogue('Goods', [{'side': False, 'text': text}])}
        if target is None:
            row['span'] = None
            return row
        message_idx, raw_start, raw_end, _how = locate_span(row)
        start, end = raw_to_norm(row['messages'][message_idx], raw_start, raw_end)
        row['span'] = {'start': start, 'end': end}
        return row

    rows = [build_row('за 1000 отдаю', '1000'), build_row('ну 12 тысяч максимум', '12 тысяч'),
            build_row('добрый день, актуально?', None)]
    dataset = SpanDataset(rows, _FakeTokenizer(), cfg, mode='train')
    assert not dataset.skipped, dict(dataset.skipped)
    for item in dataset.windows:
        assert len(item['ids']) == len(item['buyer']) == len(item['offsets']) <= cfg['max_len']
        assert item['start'] == 0 or item['buyer'][item['start']], item['start']
        assert item['end'] == 0 or item['buyer'][item['end']], item['end']
    for item, row in zip(dataset.windows, rows[:2]):
        cs, ce = int(item['offsets'][item['start']][0]), int(item['offsets'][item['end']][1])
        assert row['span']['start'] <= cs < ce <= row['span']['end'], row['text'][cs:ce]
    assert dataset.windows[2]['start'] == 0 and dataset.windows[2]['end'] == 0
    print('Самопроверка датасета: OK')


def _self_test_sampler():
    # 22+17+8+3=50 окон: вертикали с некратными batch_size размерами, Services меньше батча
    group_ids = ['Goods'] * 22 + ['Transport'] * 17 + ['Realty'] * 8 + ['Services'] * 3
    sampler = VerticalBatchSampler(group_ids, 4, seed=42)
    assert len(sampler) == 14, len(sampler)  # 6+5+2+1 батчей
    epochs = [list(iter(sampler)) for _ in range(2)]
    for batches in epochs:
        flat = [idx for batch in batches for idx in batch]
        assert sorted(flat) == list(range(50))  # каждое окно ровно один раз, как при shuffle
        for batch in batches:
            assert 1 <= len(batch) <= 4
            assert len({group_ids[idx] for idx in batch}) == 1  # батч однороден по вертикали
    assert epochs[0] != epochs[1]  # порядок меняется от эпохи к эпохе
    replay = VerticalBatchSampler(group_ids, 4, seed=42)
    assert [list(iter(replay)) for _ in range(2)] == epochs  # детерминизм при том же seed

    # balanced: по 13 окон (средний размер) на вертикаль, 4 вертикали x ceil(13/4) = 16 батчей
    balanced = VerticalBatchSampler(group_ids, 4, seed=42, balanced=True)
    assert len(balanced) == 16, len(balanced)
    b_epochs = [list(iter(balanced)) for _ in range(2)]
    for batches in b_epochs:
        counts, per_vertical = Counter(), Counter()
        for batch in batches:
            assert 1 <= len(batch) <= 4
            assert len({group_ids[idx] for idx in batch}) == 1  # батч однороден по вертикали
            counts.update(batch)
            per_vertical.update(group_ids[idx] for idx in batch)
        assert set(per_vertical.values()) == {13}, per_vertical  # поровну окон на вертикаль
        # крупные вертикали (окна 0-38) — подвыбор без повторов, мелкие (39-49) — с повторами
        assert all(counts[idx] <= 1 for idx in range(39))
        assert max(counts[idx] for idx in range(39, 50)) >= 2
    assert b_epochs[0] != b_epochs[1]
    replay_b = VerticalBatchSampler(group_ids, 4, seed=42, balanced=True)
    assert [list(iter(replay_b)) for _ in range(2)] == b_epochs  # детерминизм при том же seed

    class _Rows:
        windows = [{'row': 1}, {'row': 0}, {'row': 1}]

    rows = [{'vertical': 'Goods', 'has_price': True}, {'vertical': 'Transport', 'has_price': False}]
    assert vertical_groups(_Rows(), rows) == ['Transport', 'Goods', 'Transport']
    assert vertical_groups(_Rows(), rows, by_price=True) == [
        ('Transport', False), ('Goods', True), ('Transport', False)]

    # метки-пары «вертикаль × цена» проходят через семплер как любые хешируемые метки
    pair_ids = [('Goods', True)] * 10 + [('Goods', False)] * 6 + [('Transport', True)] * 4
    pair_sampler = VerticalBatchSampler(pair_ids, 3, seed=42, balanced=True)
    assert len(pair_sampler) == 9, len(pair_sampler)  # 3 группы × ceil(7/3) батчей
    for batch in iter(pair_sampler):
        assert len({pair_ids[idx] for idx in batch}) == 1
    print('Самопроверка вертикального семплера: OK')


def _self_test_train_windows():
    # 3 токена заголовка + 700 слов = 703 токена -> два окна: сшитое head+tail и хвостовое [193..702];
    # окна обучения — в точности окна инференса, спан подписан в каждом окне, где лежит целиком
    cfg = {'max_len': 512, 'tail_tokens': 128, 'stride': 384}

    def build_row(n_words, price_word):
        words = [f'w{k}' for k in range(n_words)]
        if price_word is not None:
            words[price_word] = '1000'
        row = {'vertical': 'Goods', 'target': '1000', 'has_price': price_word is not None,
               **build_dialogue('Goods', [{'side': False, 'text': ' '.join(words)}])}
        if price_word is None:
            row['span'] = None
        else:
            message_idx, raw_start, raw_end, _how = locate_span(row)
            start, end = raw_to_norm(row['messages'][message_idx], raw_start, raw_end)
            row['span'] = {'start': start, 'end': end}
        return row

    rows = [build_row(700, 500), build_row(700, 300), build_row(700, None), build_row(5, 1)]
    dataset = all_train_windows(rows, _FakeTokenizer(), cfg)
    reference = SpanDataset(rows, _FakeTokenizer(), cfg, mode='eval')
    assert not dataset.skipped, dict(dataset.skipped)
    labeled = Counter()
    for item, ref in zip(dataset.windows, reference.windows):
        assert np.array_equal(item['ids'], ref['ids']) and np.array_equal(item['buyer'], ref['buyer'])
        if item['start']:
            labeled[item['row']] += 1
            cs, ce = int(item['offsets'][item['start']][0]), int(item['offsets'][item['end']][1])
            assert rows[item['row']]['text'][cs:ce] == '1000'
            assert item['buyer'][item['start']] and item['buyer'][item['end']]
    assert len(dataset.windows) == len(reference.windows) == 7
    assert labeled == {0: 1, 1: 2, 3: 1}, labeled  # спан в середине — 1 окно, в голове — оба, NONE — ни одного
    _ids, _mask, _buyer, starts, ends, _rows = make_collate_fn(0)(dataset.windows[:2])
    assert starts.tolist() == ends.tolist() == [0, 311]  # сшитое окно без спана, в хвостовом спан на 311

    seller = {'vertical': 'Goods', 'target': '1000', 'has_price': True,
              **build_dialogue('Goods', [{'side': True, 'text': '1000'}, {'side': False, 'text': 'дорого'}])}
    seller['span'] = {'start': seller['text'].index('1000'),
                      'end': seller['text'].index('1000') + 4}
    dropped = all_train_windows([seller], _FakeTokenizer(), cfg)
    assert not dropped.windows and dict(dropped.skipped) == {'span_outside_buyer': 1}
    print('Самопроверка окон обучения: OK')


def _self_test_decode():
    buyer = np.zeros(10, dtype=bool)
    buyer[2:6] = True
    start_logp = np.full(10, -5.0)
    end_logp = np.full(10, -5.0)
    start_logp[0] = end_logp[0] = -2.0
    start_logp[3] = -0.5
    end_logp[4] = -0.3
    p_none, s, e = decode_window(start_logp, end_logp, buyer, 24)
    assert (s, e) == (3, 4), (s, e)
    span_score = math.exp(-0.5 - 0.3)
    cls_score = math.exp(-4.0)
    assert abs(p_none - cls_score / (cls_score + span_score)) < 1e-9
    # спан не может перескочить разрыв допустимых позиций (текст продавца между репликами)
    buyer2 = np.zeros(10, dtype=bool)
    buyer2[2:4] = True
    buyer2[6:8] = True
    p2, s2, e2 = decode_window(start_logp, end_logp, buyer2, 24)
    assert s2 in (2, 3) and e2 < 4, (s2, e2)
    print('Самопроверка декодирования: OK')


def _self_test_scorer():
    # P=3, T=2, C=2 -> F1 = 4/5 = 0.8 (механика §6)
    answers = [
        {'vertical': 'Goods', 'target': '500', 'pred': '500'},
        {'vertical': 'Goods', 'target': '12 тысяч', 'pred': '12 тысяч'},
        {'vertical': 'Goods', 'target': 'NONE', 'pred': '500'},
        {'vertical': 'Goods', 'target': 'NONE', 'pred': 'NONE'},
    ]
    m = vertical_f1([a['target'] for a in answers], [a['pred'] for a in answers])
    assert (m['P'], m['T'], m['C']) == (3, 2, 2), m
    assert abs(m['F1'] - 0.8) < 1e-9
    # NONE==NONE не меняет счётчики
    answers2 = answers + [{'vertical': 'Goods', 'target': 'NONE', 'pred': 'NONE'}]
    m2 = vertical_f1([a['target'] for a in answers2], [a['pred'] for a in answers2])
    assert m2 == m
    print('Самопроверка скорера: OK')


def _self_test_thresholds():
    # у каждой вертикали свой оптимум: цена p_none=p, две ложные цены f1 < p < f2 —
    # максимум F1 на первом сеточном пороге выше p (цена ловится, вторая ложная отсекается)
    plan = {'Goods': (0.30, 0.20, 0.62), 'Transport': (0.55, 0.50, 0.77),
            'Realty': (0.42, 0.10, 0.47), 'Services': (0.80, 0.33, 0.85)}
    rows, predicts = [], []
    for vertical, (p, f1, f2) in plan.items():
        price_row = {'chat_id': vertical + '-p', 'vertical': vertical, 'target': '1000',
                     'has_price': True,
                     **build_dialogue(vertical, [{'side': False, 'text': 'дам 1000'}])}
        message_idx, raw_start, raw_end, _how = locate_span(price_row)
        cs, ce = raw_to_norm(price_row['messages'][message_idx], raw_start, raw_end)
        rows.append(price_row)
        predicts.append({'p_none': p, 'cs': cs, 'ce': ce})
        for name, p_none in (('f1', f1), ('f2', f2)):
            # ложная цена: NONE в эталоне, но экстрактор «видит» тот же спан
            rows.append({'chat_id': f'{vertical}-{name}', 'vertical': vertical, 'target': 'NONE',
                         'has_price': False,
                         **build_dialogue(vertical, [{'side': False, 'text': 'дам 1000'}])})
            predicts.append({'p_none': p_none, 'cs': cs, 'ce': ce})
    calibration = calibrate_vertical_thresholds(rows, predicts)
    expected = {'Goods': 0.35, 'Transport': 0.60, 'Realty': 0.45, 'Services': 0.85}
    for vertical, threshold in expected.items():
        assert calibration[vertical]['best']['threshold'] == threshold, (
            vertical, calibration[vertical]['best'])
    # цена + одна ложная цена: 2C/(P+T) = 2/3 — оптимум меняет ложное срабатывание на цену
    assert abs(calibration['Goods']['best']['F1'] - 2 / 3) < 1e-9
    answers = build_answers_vertical(rows, predicts, expected)
    assert [a['pred'] for a in answers if a['target'] == '1000'] == ['1000'] * 4
    assert [a['pred'] for a in answers if a['chat_id'].endswith('-f2')] == ['NONE'] * 4
    try:
        build_answers_vertical(rows, predicts, {'Goods': 0.5})
    except ValueError as e:
        assert 'Transport' in str(e), e
    else:
        raise AssertionError('ValueError про отсутствующий порог не поднялся')
    print('Самопроверка порогов по вертикалям: OK')


def _self_test_answer_thresholds():
    import contextlib
    import io
    import json
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    from train.core.metrics import load_vertical_thresholds
    from train.scripts.answer import resolve_thresholds

    thresholds = {'Goods': 0.35, 'Transport': 0.60, 'Realty': 0.45, 'Services': 0.85}
    with tempfile.TemporaryDirectory() as tmp:
        reports = Path(tmp)
        assert load_vertical_thresholds(reports) is None

        (reports / 'metrics.json').write_text(json.dumps({
            'per_vertical': {'thresholds': thresholds}}), encoding='utf-8')
        assert load_vertical_thresholds(reports) == thresholds

        # по умолчанию answer берёт пороги вертикалей из metrics.json
        args = SimpleNamespace(threshold=None, threshold_json=None, checkpoint=None)
        assert resolve_thresholds(args, {'threshold': 0.5}, reports) == thresholds

        # явный CLI-порог и словарь из config.yaml сильнее отчёта
        args = SimpleNamespace(threshold=0.4, threshold_json=None, checkpoint=None)
        assert resolve_thresholds(args, {'threshold': 0.4}, reports) == 0.4
        args = SimpleNamespace(threshold=None, threshold_json=None, checkpoint=None)
        assert resolve_thresholds(args, {'threshold': thresholds}, reports) == thresholds

        # кастомный чекпойнт и неполный metrics.json -> порог из конфига
        args = SimpleNamespace(threshold=None, threshold_json=None, checkpoint='custom/best')
        with contextlib.redirect_stdout(io.StringIO()):
            assert resolve_thresholds(args, {'threshold': 0.5}, reports) == 0.5
            (reports / 'metrics.json').write_text(json.dumps({
                'per_vertical': {'thresholds': {'Goods': 0.35}}}), encoding='utf-8')
            assert load_vertical_thresholds(reports) is None
    print('Самопроверка порогов answer: OK')


def _self_test_fgm():
    # у строк эмбеддинга с градиентом сдвиг имеет длину epsilon, у остальных — нулевой;
    # restore возвращает исходные веса
    class _Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.word_embeddings = torch.nn.Embedding(6, 4, padding_idx=0)
            self.head = torch.nn.Linear(4, 1)

        def forward(self, ids):
            return self.head(self.word_embeddings(ids))

    with torch.random.fork_rng(devices=[]):  # игрушечная модель детерминирована, глобальный RNG не трогаем
        torch.manual_seed(0)
        model = _Tiny()
        model(torch.tensor([[1, 2], [3, 0]])).sum().backward()
    before = model.word_embeddings.weight.data.clone()
    head_before = model.head.weight.data.clone()
    fgm = FGM(model, 0.5)
    fgm.attack()
    shift = model.word_embeddings.weight.data - before
    assert all(abs(shift[row].norm().item() - 0.5) < 1e-5 for row in (1, 2, 3))
    assert all(shift[row].abs().max().item() == 0 for row in (0, 4, 5))
    assert torch.equal(model.head.weight.data, head_before)
    fgm.restore()
    assert torch.equal(model.word_embeddings.weight.data, before)
    ids = torch.tensor([[1, 2], [3, 0]])
    model.zero_grad()
    model(ids).sum().backward()
    clean = model.word_embeddings.weight.grad.clone()
    fgm.attack()
    model.zero_grad()
    model(ids).sum().backward()
    adversarial = model.word_embeddings.weight.grad.clone()
    fgm.restore()
    model.zero_grad()
    model(ids).sum().backward()
    fgm.attack()
    model(ids).sum().backward()
    fgm.restore()
    assert torch.allclose(model.word_embeddings.weight.grad, clean + adversarial)
    assert torch.equal(model.word_embeddings.weight.data, before)
    print('Самопроверка FGM: OK')


TESTS = [
    _self_test_helpers,
    _self_test_windows,
    _self_test_dataset,
    _self_test_sampler,
    _self_test_train_windows,
    _self_test_decode,
    _self_test_scorer,
    _self_test_thresholds,
    _self_test_answer_thresholds,
    _self_test_fgm,
]


def main():
    passed = 0
    for test in TESTS:
        test()
        passed += 1
    print(f'Самопроверки пройдены: {passed}/{len(TESTS)}')


if __name__ == '__main__':
    main()
