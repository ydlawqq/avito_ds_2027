"""Метрика ТЗ (instruction.md §6), sweep порогов p_none и калибровка по вертикалям.

По каждой вертикали F1 = 2C/(P+T) (C — посимвольные совпадения), итог — macro-F1 по 4
вертикалям. Пустой знаменатель -> 0.0 (соглашение из ТЗ).
"""
import json
from pathlib import Path

import numpy as np

from train.core.config import VERTS
from train.core.model import build_answers
from train.core.spans import span_raw_text

# --- sync:begin extraction(1).ipynb vertical_f1 macro_f1 threshold_sweep calibrate_vertical_thresholds build_answers_vertical oracle_report ---
def vertical_f1(targets, preds):
    """F1 = 2C/(P+T) по вертикали (instruction.md §6). P+T=0 -> 0.0."""
    price_pred = sum(1 for p in preds if p != 'NONE')
    price_true = sum(1 for t in targets if t != 'NONE')
    correct = sum(1 for t, p in zip(targets, preds) if t == p and p != 'NONE')
    f1 = 2 * correct / (price_pred + price_true) if (price_pred + price_true) else 0.0
    return {'P': price_pred, 'T': price_true, 'C': correct, 'F1': f1}


def macro_f1(answers):
    """macro-F1 по четырём вертикалям + разбивка по вертикалям."""
    by_vertical = {}
    for vertical in VERTS:
        rows = [a for a in answers if a['vertical'] == vertical]
        by_vertical[vertical] = vertical_f1([a['target'] for a in rows], [a['pred'] for a in rows])
    overall = sum(m['F1'] for m in by_vertical.values()) / len(VERTS)
    return {'macro_f1': overall, 'by_vertical': by_vertical}


def threshold_sweep(rows, predicts, lo=0.05, hi=0.95, step=0.05):
    """macro-F1 экстрактора по порогу p_none."""
    sweeps = []
    for threshold in np.round(np.arange(lo, hi + step / 2, step), 2):
        answers = build_answers(rows, predicts, float(threshold), None, None)
        score = macro_f1(answers)
        sweeps.append({'threshold': float(threshold), 'macro_f1': round(score['macro_f1'], 4)})
    return sweeps


def calibrate_vertical_thresholds(rows, predicts, lo=0.05, hi=0.95, step=0.05):
    """Порог p_none для каждой вертикали отдельно — по максимуму F1 этой вертикали на val.
    F1 вертикали зависит только от её рядов, поэтому вертикали калибруются независимо."""
    calibration = {}
    for vertical in VERTS:
        v_rows = [row for row in rows if row['vertical'] == vertical]
        v_predicts = [p for row, p in zip(rows, predicts) if row['vertical'] == vertical]
        best_threshold, best_f1 = None, -1.0
        sweep = []
        for threshold in np.round(np.arange(lo, hi + step / 2, step), 2):
            answers = build_answers(v_rows, v_predicts, float(threshold), None, None)
            f1 = vertical_f1([a['target'] for a in answers], [a['pred'] for a in answers])['F1']
            sweep.append({'threshold': float(threshold), 'F1': round(f1, 4)})
            if f1 > best_f1:
                best_threshold, best_f1 = float(threshold), f1
        calibration[vertical] = {'best': {'threshold': best_threshold, 'F1': best_f1},
                                 'sweep': sweep}
    return calibration


def build_answers_vertical(rows, predicts, thresholds, gate=None,
                           gate_threshold=None):
    """build_answers с порогом p_none отдельным для каждой вертикали (поствалидация):
    thresholds — {вертикаль: порог}; ответы склеиваются в исходном порядке рядов."""
    missing = {row['vertical'] for row in rows} - set(thresholds)
    if missing:
        raise ValueError(f'Нет порога для вертикалей: {sorted(missing)}')
    answers = [None] * len(rows)
    for vertical, threshold in thresholds.items():
        idxs = [i for i, row in enumerate(rows) if row['vertical'] == vertical]
        if not idxs:
            continue
        v_gate = [gate[i] for i in idxs] if gate is not None else None
        part = build_answers([rows[i] for i in idxs], [predicts[i] for i in idxs],
                             threshold, v_gate, gate_threshold)
        for i, answer in zip(idxs, part):
            answers[i] = answer
    return answers


def oracle_report(rows, predicts, threshold):
    """Чистое извлечение: только ряды с ценой в эталоне — доля точных совпадений."""
    total = correct = 0
    for row, record in zip(rows, predicts):
        if not row['has_price']:
            continue
        total += 1
        if record['cs'] is not None and record['p_none'] < threshold:
            raw_text, _single = span_raw_text(row, record['cs'], record['ce'])
            if raw_text == row['target']:
                correct += 1
    return {'price_rows': total, 'exact': correct,
            'exact_rate': correct / total if total else 0.0}

# --- sync:end ---


def load_vertical_thresholds(reports_dir):
    """Лучшие пороги p_none по вертикалям из reports/metrics.json (секция 2b отчёта).

    Возвращает {вертикаль: порог} или None, если файла нет или пороги неполные/битые.
    """
    path = Path(reports_dir) / 'metrics.json'
    if not path.exists():
        return None
    try:
        report = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        print(f'Не удалось прочитать {path}: {exc}')
        return None
    if not isinstance(report, dict):
        return None
    thresholds = (report.get('per_vertical') or {}).get('thresholds')
    if not isinstance(thresholds, dict):
        return None
    missing = [vertical for vertical in VERTS if vertical not in thresholds]
    if missing:
        print(f'В {path} нет порогов для вертикалей: {missing}')
        return None
    try:
        values = {vertical: float(thresholds[vertical]) for vertical in VERTS}
    except (TypeError, ValueError):
        print(f'В {path} некорректные пороги: {thresholds}')
        return None
    if not all(0.0 <= value <= 1.0 for value in values.values()):
        print(f'В {path} пороги вне [0, 1]: {values}')
        return None
    return values
