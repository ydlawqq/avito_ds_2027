"""Оценка на val (§7 ноутбука extraction(1).ipynb): отчёт срезов, каскад с классификатором
модели 1, разбор ошибок по типам.

Срезы evaluate_model: экстрактор с таблицей порогов и порогами по вертикалям; оракул
извлечения; каскад с классификатором (если задан classifier_dir); ошибки (пропущенная
цена / неверный спан / ложная цена).
"""
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from train.core.config import DEVICE, OUTPUT_DIR, VERTS
from train.core.metrics import (
    build_answers_vertical,
    calibrate_vertical_thresholds,
    macro_f1,
    oracle_report,
    threshold_sweep,
)
from train.core.model import build_answers, predict
from train.core.spans import span_raw_text

# --- sync:begin extraction(1).ipynb classifier_p_none collect_errors describe_error ---
def classifier_p_none(rows, checkpoint_dir):
    """p_none NONE-классификатора (модель 1, один логит) на тех же диалогах:
    вход строится усечением head+tail ровно как в model_1 (на последовательности с [CLS]/[SEP])."""
    checkpoint_dir = Path(checkpoint_dir)
    config_path = checkpoint_dir / 'train_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    max_len = int(config.get('max_len', 512))
    tail_tokens = int(config.get('tail_tokens', 128))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(DEVICE)
    model.eval()
    if model.config.num_labels != 1:
        raise ValueError(f'Ожидался чекпойнт модели 1 с одним логитом (num_labels=1), '
                         f'получено num_labels={model.config.num_labels}')

    windows = []
    for row_idx, row in enumerate(rows):
        encoded = tokenizer(row['text'], add_special_tokens=True, truncation=False)['input_ids']
        if len(encoded) > max_len:
            encoded = encoded[:max_len - tail_tokens] + encoded[-tail_tokens:]
        windows.append({'row': row_idx, 'ids': encoded})

    def pad_collate(batch):
        width = max(len(item['ids']) for item in batch)
        ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, item in enumerate(batch):
            ids[i, :len(item['ids'])] = torch.tensor(item['ids'], dtype=torch.long)
            mask[i, :len(item['ids'])] = 1
        return ids, mask, torch.tensor([item['row'] for item in batch], dtype=torch.long)

    p_none = {}
    with torch.no_grad():
        for ids, mask, row_ids in DataLoader(windows, batch_size=64, shuffle=False,
                                             collate_fn=pad_collate):
            logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits
            probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
            for row_idx, p in zip(row_ids.tolist(), probs.tolist()):
                p_none[row_idx] = float(p)
    return [p_none[i] for i in range(len(rows))]


def collect_errors(rows, predicts, answers):
    """Ошибки по типам: пропущенная цена / неверный спан / ложная цена."""
    errors = {'missed': [], 'wrong': [], 'false_alarm': []}
    for row, record, answer in zip(rows, predicts, answers):
        if row['has_price'] and answer['pred'] == 'NONE':
            errors['missed'].append((answer['p_none'], row, record))
        elif row['has_price'] and answer['pred'] != row['target']:
            errors['wrong'].append((answer['p_none'], row, record))
        elif not row['has_price'] and answer['pred'] != 'NONE':
            errors['false_alarm'].append((answer['p_none'], row, record))
    return errors


def describe_error(row, record):
    pred_hint = ''
    if record is not None and record['cs'] is not None:
        raw_text, _single = span_raw_text(row, record['cs'], record['ce'])
        pred_hint = f" спан={raw_text!r} (у экстрактора p_none={record['p_none']:.3f})"
    else:
        pred_hint = ' спан=нет'
    return (f"{row['chat_id']} [{row['vertical']}] "
            f"target={row['target']!r}{pred_hint} | {row['text'][:300]}")

# --- sync:end ---


def evaluate_model(cfg, checkpoint=None, val_rows=None, output_dir=None, classifier_dir=None):
    """Отчёт на val (evaluate_model ноутбука): экстрактор, пороги (глобальные и по вертикалям),
    оракул, каскад с классификатором, ошибки."""
    output_dir = Path(output_dir or OUTPUT_DIR)
    checkpoint = Path(checkpoint or output_dir / 'experiments' / cfg['name'] / 'checkpoints' / 'best')
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(checkpoint).to(DEVICE)
    rows = val_rows
    predicts = predict(model, tokenizer, rows, cfg)
    print(f'Чекпойнт: {checkpoint.resolve()} | val {len(rows):,} диалогов\n')

    print(f'1. Экстрактор, порог {cfg["threshold"]}')
    answers = build_answers(rows, predicts, cfg['threshold'])
    score = macro_f1(answers)
    frame = pd.DataFrame(score['by_vertical']).T
    print(f'   macro-F1 {score["macro_f1"]:.4f}')
    print(frame.to_string())

    print('\n2. Подбор порога p_none')
    sweeps = threshold_sweep(rows, predicts)
    print(pd.DataFrame(sweeps).to_string(index=False))

    print('\n2b. Пороги p_none по вертикалям (каждый — по максимуму F1 вертикали)')
    calibration = calibrate_vertical_thresholds(rows, predicts)
    vertical_thresholds = {vertical: calibration[vertical]['best']['threshold']
                           for vertical in VERTS}
    for vertical in VERTS:
        print(f'   {vertical}: порог {vertical_thresholds[vertical]:.2f} '
              f'(F1 вертикали {calibration[vertical]["best"]["F1"]:.4f})')
    answers_vt = build_answers_vertical(rows, predicts, vertical_thresholds)
    score_vt = macro_f1(answers_vt)
    print(f'   macro-F1 {score_vt["macro_f1"]:.4f} '
          f'(при глобальном пороге {cfg["threshold"]}: {score["macro_f1"]:.4f})')

    print(f'\n3. Чистое извлечение (только золотые PRICE-ряды), порог {cfg["threshold"]}')
    oracle = oracle_report(rows, predicts, cfg['threshold'])
    print(f'   точных спанов {oracle["exact"]:,} из {oracle["price_rows"]:,} '
          f'({100 * oracle["exact_rate"]:.1f}%)')

    score_cl = None
    if classifier_dir is not None:
        print(f'\n4. Каскад «классификатор ({classifier_dir}) -> экстрактор»')
        gate = classifier_p_none(rows, classifier_dir)
        for cl_threshold in (0.3, 0.5, 0.7, 0.9):
            answers_cl = build_answers(rows, predicts, cfg['threshold'],
                                       gate=gate, gate_threshold=cl_threshold)
            score_cl = macro_f1(answers_cl)
            print(f'   порог классификатора {cl_threshold}: macro-F1 {score_cl["macro_f1"]:.4f}')

    errors = collect_errors(rows, predicts, answers)
    print(f'\n5. Ошибки (первые 5 каждого типа; по 30 — в errors.md)')
    ordered_by_type = {}
    for name, items in errors.items():
        # показательные ошибки: missed/wrong — уверенные (p_none высок), false_alarm — уверенные (низок)
        ordered_by_type[name] = sorted(items, key=lambda e: e[0], reverse=(name != 'false_alarm'))
        print(f'  {name}: {len(items):,}')
        for p_none, row, record in ordered_by_type[name][:5]:
            print(f'    p_none={p_none:.3f} ' + describe_error(row, record))

    reports_dir = output_dir / 'experiments' / cfg['name'] / 'reports'
    reports_dir.mkdir(parents=True, exist_ok=True)
    lines = ['# Ошибки модели 2 на val', '']
    titles = {'missed': '## Пропущенная цена (PRICE -> NONE)',
              'wrong': '## Неверный спан (цена найдена, текст не совпал)',
              'false_alarm': '## Ложная цена (NONE -> предсказана цена)'}
    for name, ordered in ordered_by_type.items():
        lines += [titles[name] + f' — {len(ordered)} примеров', '']
        lines += ['- p_none={:.3f} '.format(p_none) + describe_error(row, record)
                  for p_none, row, record in ordered[:30]]
        lines.append('')
    (reports_dir / 'errors.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    pd.DataFrame(answers).to_csv(reports_dir / 'val_predictions.csv', index=False)
    report = {
        'checkpoint': str(checkpoint.resolve()),
        'threshold': cfg['threshold'],
        'pipeline': score,
        'threshold_sweep': sweeps,
        'per_vertical': {
            'thresholds': vertical_thresholds,
            'pipeline': score_vt,
            'sweeps': {vertical: calibration[vertical]['sweep'] for vertical in VERTS},
        },
        'oracle': oracle,
        'cascade_with_classifier': score_cl,
    }
    (reports_dir / 'metrics.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nОтчёты: {reports_dir.resolve()}')
    return report
