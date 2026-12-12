"""Данные и сериализация диалога (§1 ноутбука extraction(1).ipynb).

`chat_id` читается строкой (ведущие нули). Диалог сериализуется так же, как видит модель 1
(`Категория` + `Покупатель:`/`Продавец:`), но с картой позиций в исходный текст (`raw_index`) —
через неё ответ модели вырезается из исходных сообщений дословно.
"""
import json
from pathlib import Path

import pandas as pd

from train.core.config import (
    NORMALIZE_RE,
    PANDAS_KWARGS,
    PLACEHOLDER_RE,
    REQUIRED_COLUMNS,
    VERT_RU,
)
from train.core.spans import attach_spans

# --- sync:begin extraction(1).ipynb validate_split_df dedup_train parse_messages is_buyer normalize_with_map build_dialogue build_rows ---
def validate_split_df(df, name):
    """Проверяет df перед сборкой; chat_id должен остаться строкой (ведущие нули)."""
    missing = {'chat_id', 'vertical', 'payload', 'target'} - set(df.columns)
    if missing:
        raise ValueError(f'В {name} нет колонок: {sorted(missing)}')
    if pd.api.types.is_numeric_dtype(df['chat_id']):
        raise ValueError(
            f'{name}: chat_id числовой ({df["chat_id"].dtype}) — ведущие нули потеряны при чтении. '
            'Перечитай df с dtype={"chat_id": str}.')
    return df[REQUIRED_COLUMNS]


def dedup_train(df):
    """Убирает полные дубли, а у chat_id с противоречивой разметкой — оба ряда (как в model_1)."""
    n_raw = len(df)
    df = df.drop_duplicates()
    n_after_exact = len(df)
    conflict_ids = df.loc[df['chat_id'].duplicated(keep=False), 'chat_id'].unique()
    df = df[~df['chat_id'].isin(conflict_ids)].reset_index(drop=True)
    info = {
        'rows_raw': n_raw,
        'exact_duplicates_removed': n_raw - n_after_exact,
        'conflicting_chat_ids_dropped': int(len(conflict_ids)),
        'conflicting_rows_removed': n_after_exact - len(df),
        'rows_after_dedup': len(df),
    }
    return df, info


def parse_messages(payload):
    return json.loads(payload)


def is_buyer(message):
    return message.get('side') is False


def normalize_with_map(raw):
    """Нормализация реплики как в model_1 (плейсхолдеры -> <PERSON_NAME>, пробельные
    последовательности -> один пробел, strip) + карта позиций в исходный текст.

    Возвращает (text, raw_index): raw_index[i] — позиция в raw символа text[i];
    символы свернутого плейсхолдера отображаются на его начало.
    """
    chars, index = [], []
    for match in NORMALIZE_RE.finditer(raw):
        piece = match.group()
        if piece[0].isspace():
            chars.append(' ')
            index.append(match.start())
        elif piece.startswith('<PERSON_NAME'):
            chars.extend('<PERSON_NAME>')
            index.extend([match.start()] * len('<PERSON_NAME>'))
        else:
            chars.append(piece)
            index.append(match.start())
    text = ''.join(chars)
    lead = len(text) - len(text.lstrip())
    keep = len(text) - (len(text) - len(text.rstrip()))
    return text[lead:keep], index[lead:keep]


def build_dialogue(vertical, messages):
    """Собирает вход модели. text — та же сериализация, что видит модель 1;
    messages — реплики с координатами их текста в text и картой позиций в исходный текст."""
    lines = ['Категория: {}.'.format(VERT_RU.get(vertical, vertical))]
    dialogue_messages = []
    offset = len(lines[0]) + 1
    for message in messages:
        raw = message.get('text') or ''
        text, raw_index = normalize_with_map(raw)
        if not text or PLACEHOLDER_RE.fullmatch(text):
            continue
        role = 'Покупатель' if is_buyer(message) else 'Продавец'
        line = '{}: {}'.format(role, text)
        lines.append(line)
        start = offset + len(role) + 2
        dialogue_messages.append({
            'is_buyer': is_buyer(message),
            'raw': raw,
            'raw_index': raw_index,
            'start': start,          # позиция текста реплики в text
            'end': start + len(text),
        })
        offset += len(line) + 1
    return {'text': '\n'.join(lines), 'messages': dialogue_messages}


def build_rows(df):
    rows = []
    for row in df.itertuples(index=False):
        if not isinstance(row.target, str):
            raise ValueError(f'Пустой target: {row.target!r} (chat_id {row.chat_id})')
        messages = parse_messages(row.payload)
        dialogue = build_dialogue(row.vertical, messages)
        dialogue.update({
            'chat_id': row.chat_id,
            'vertical': row.vertical,
            'target': row.target,
            'has_price': row.target.strip() != 'NONE',
        })
        rows.append(dialogue)
    return rows

# --- sync:end ---


def load_split(path):
    """Читает CSV выборки; chat_id обязательно строкой — могут быть ведущие нули."""
    return pd.read_csv(path, **PANDAS_KWARGS)


def prepare_dataset(data_dir):
    """train.csv и val.csv -> (train_rows_all, val_rows) со спан-разметкой (ячейки 1-2 ноутбука)."""
    data_dir = Path(data_dir)
    train_df = load_split(data_dir / 'train.csv')
    val_df = load_split(data_dir / 'val.csv')
    print(f'train_df: {len(train_df):,} строк | val_df: {len(val_df):,} строк | '
          f'chat_id dtype: {train_df["chat_id"].dtype}')

    train, dedup_info = dedup_train(validate_split_df(train_df, 'train_df'))
    val = validate_split_df(val_df, 'val_df')
    train_rows_all, val_rows = build_rows(train), build_rows(val)
    print(f'train: {dedup_info["rows_raw"]:,} строк, после дедупа {dedup_info["rows_after_dedup"]:,}; '
          f'val: {len(val_rows):,}')
    overlap = {r['chat_id'] for r in train_rows_all} & {r['chat_id'] for r in val_rows}
    if overlap:
        print(f'ВНИМАНИЕ: {len(overlap)} chat_id встречаются и в train, и в val')
    with_price = sum(r['has_price'] for r in train_rows_all)
    print(f'обучение на {len(train_rows_all):,} диалогах, из них с ценой {with_price:,}')

    # спаны навешиваем на все train-ряды, включая диалоги без цифр у покупателя
    attach_spans(train_rows_all, 'train')
    attach_spans(val_rows, 'val')
    return train_rows_all, val_rows
