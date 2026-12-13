"""Предсказание для test.csv -> answer.csv (§9 ноутбука extraction(1).ipynb).

Формат §5.3 ТЗ: колонки chat_id,target_price, ровно одна строка на тестовый диалог, chat_id
строкой, NONE заглавными, значения с запятыми экранируются стандартным CSV-writer'ом.
Конвейер: экстрактор; порог из конфига — число или словарь {вертикаль: порог}
из секции 2b оценки. make answer подставляет сюда лучшие пороги по вертикалям
из reports/metrics.json (--threshold / --threshold-json перекрывают их).
Если заданы classifier_dir и gate_threshold, перед экстрактором работает
затвор модели 1 (как в разделе 4 оценки).
"""
from pathlib import Path

import pandas as pd
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from train.core.config import DEVICE, OUTPUT_DIR
from train.core.data import build_rows, load_split, validate_split_df
from train.stages.evaluation import classifier_p_none
from train.core.metrics import build_answers_vertical
from train.core.model import build_answers, predict


def predict_test(cfg, checkpoint=None, data_dir='.', output_csv='answer.csv', classifier_dir=None):
    """Предсказания для test.csv -> answer.csv (формат §5.3 ТЗ)."""
    test_df = load_split(Path(data_dir) / 'test.csv')
    test_rows = build_rows(validate_split_df(test_df.assign(target='NONE'), 'test_df'))
    checkpoint = Path(checkpoint or OUTPUT_DIR / 'experiments' / cfg['name'] / 'checkpoints' / 'best')
    if not checkpoint.exists():
        raise FileNotFoundError(
            f'Чекпойнт не найден: {checkpoint} — сначала make train (или --checkpoint с путём)')
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(checkpoint).to(DEVICE)
    predicts = predict(model, tokenizer, test_rows, cfg)
    gate, gate_threshold = None, None
    if classifier_dir is not None and cfg.get('gate_threshold') is not None:
        gate = classifier_p_none(test_rows, classifier_dir)
        gate_threshold = cfg['gate_threshold']
        print(f'каскад с классификатором модели 1: порог затвора {gate_threshold}')
    if isinstance(cfg['threshold'], dict):
        print('пороги p_none по вертикалям:', cfg['threshold'])
        answers = build_answers_vertical(test_rows, predicts, cfg['threshold'],
                                         gate=gate,
                                         gate_threshold=gate_threshold)
    else:
        answers = build_answers(test_rows, predicts, cfg['threshold'],
                                gate=gate, gate_threshold=gate_threshold)
    frame = pd.DataFrame({'chat_id': [a['chat_id'] for a in answers],
                          'target_price': [a['pred'] for a in answers]})
    empty = frame['target_price'].astype(str).str.strip().eq('')
    frame.loc[empty, 'target_price'] = 'NONE'
    if empty.any():
        print(f'пустых ответов заменено на NONE: {int(empty.sum())}')
    frame.to_csv(output_csv, index=False, encoding='utf-8')

    # проверка формата §5.3
    assert list(frame.columns) == ['chat_id', 'target_price']
    assert len(frame) == len(test_df), (len(frame), len(test_df))
    assert frame['chat_id'].is_unique
    assert frame['target_price'].ne('NONE').any()
    print(f'{output_csv}: {len(frame):,} строк, '
          f'цен: {(frame["target_price"] != "NONE").sum():,}, NONE: '
          f'{(frame["target_price"] == "NONE").sum():,}')
    return frame
