"""Спан-разметка из target (§2 ноутбука extraction(1).ipynb).

Супервизия для start/end-голов берётся из `target` без ручной разметки: текст цели ищется
в репликах покупателя — сначала точным совпадением с границами по цифрам, затем с гибкими
пробелами. Статистику покрытия возвращает attach_spans — это гейт разметки.
"""
import re
from collections import Counter

# --- sync:begin extraction(1).ipynb bounded_pattern flex_pattern locate_span raw_to_norm span_raw_text attach_spans ---
def bounded_pattern(target):
    """Регэксп: число целиком — не примыкает к другим цифрам (склейка со словом допустима:
    «6000» найдётся и в «6000заберу», но не внутри «16000»)."""
    return re.compile(r'(?<!\d)' + re.escape(target) + r'(?!\d)')


def flex_pattern(target):
    """То же, но пробелы в цели могут отличаться от текста, включая отсутствие:
    «12 тысяч» найдётся и в «12  тысяч», и в «12тысяч»."""
    parts = [re.escape(part) for part in target.split()]
    return re.compile(r'(?<!\d)' + r'\s*'.join(parts) + r'(?!\d)')


def locate_span(row):
    """Ищет target в репликах покупателя: точное совпадение, затем с гибкими пробелами.
    Возвращает (message_idx, raw_start, raw_end, how) или None."""
    target = row['target'].strip()
    if not target:
        return None
    for pattern, how in ((bounded_pattern(target), 'exact'), (flex_pattern(target), 'flex')):
        for message_idx, message in enumerate(row['messages']):
            if not message['is_buyer']:
                continue
            match = pattern.search(message['raw'])
            if match:
                return message_idx, match.start(), match.end(), how
    return None


def raw_to_norm(message, raw_start, raw_end):
    """Смещения в исходной реплике -> смещения в text. None, если не отображаются."""
    position = {raw: i for i, raw in enumerate(message['raw_index'])}
    start = position.get(raw_start)
    end = position.get(raw_end - 1)
    if start is None or end is None:
        return None
    return message['start'] + start, message['start'] + end + 1


def span_raw_text(row, cs, ce):
    """Текст спана в исходных сообщениях. Если спан в одной реплике — точная подстрока raw
    (дословно); если пересекает реплики — нормализованный text[cs:ce]. Возвращает (текст, одна_ли)."""
    for message in row['messages']:
        if not message['is_buyer']:
            continue
        if message['start'] <= cs and ce <= message['end']:
            k0, k1 = cs - message['start'], ce - message['start']
            raw_start = message['raw_index'][k0]
            raw_end = message['raw_index'][k1 - 1] + 1
            return message['raw'][raw_start:raw_end], True
    return row['text'][cs:ce], False


def attach_spans(rows, name):
    """Вешает на ряды row['span'] = {'start','end','raw_start','raw_end','message','how'}
    для целей-цен; возвращает статистику покрытия."""
    stats = Counter()
    for row in rows:
        if not row['has_price']:
            row['span'] = None
            continue
        found = locate_span(row)
        if found is None:
            row['span'] = None
            stats['price_not_found'] += 1
            continue
        message_idx, raw_start, raw_end, how = found
        norm = raw_to_norm(row['messages'][message_idx], raw_start, raw_end)
        if norm is None:
            row['span'] = None
            stats['price_unmapped'] += 1
            continue
        start, end = norm
        row['span'] = {
            'start': start, 'end': end,
            'raw_start': raw_start, 'raw_end': raw_end,
            'message': message_idx, 'how': how,
        }
        stats['price_' + how] += 1
    return stats

# --- sync:end ---
