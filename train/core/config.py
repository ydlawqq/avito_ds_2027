"""Конфигурация и константы (§0 ноутбука extraction(1).ipynb)."""
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import random
import re
from pathlib import Path

import numpy as np
import torch
import yaml

# --- sync:begin extraction(1).ipynb KAGGLE_DATASET DEFAULT_CFG LOG_EVERY set_seed DEVICE ---
KAGGLE_DATASET = 'qwrtqq/train-av'  # тот же источник данных, что и в model_1


DEFAULT_CFG = {
    'model': 'deepvk/deberta-v1-distill',
    'epochs': 5,
    'batch_size': 16,
    'eval_batch_size': 32,
    'lr': 2e-5,
    'weight_decay': 0.01,
    'warmup_ratio': 0.1,
    'max_len': 512,
    'tail_tokens': 128,
    'stride': 384,          # шаг скользящих окон на инференсе (должен быть < max_len)
    'max_span_tokens': 24,
    'threshold': 0.5,       # p_none >= threshold -> NONE
    'gate_threshold': None,  # порог p_none модели 1 для каскада (с NONE_CLASSIFIER_DIR): >= порога -> NONE до экстрактора; None — без затвора
    'seed': 42,
    'num_workers': 2,
    'patience': 3,          # эпох без улучшения macro-F1 до ранней остановки; None — выключить
}


LOG_EVERY = 50


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- sync:end ---

# OUTPUT_DIR не синхронится с ноутбуком: у него свои артефакты, у CLI — 'outputs' от корня репозитория.
OUTPUT_DIR = Path('outputs')

DEFAULT_CONFIG_PATH = 'configs/config.yaml'

# режимы-override вне DEFAULT_CFG (§2-§6 ноутбука), разрешённые в configs/config.yaml
OVERRIDE_ONLY_KEYS = frozenset({
    'name', 'vertical_batches', 'vertical_balanced', 'balance_price',
    'train_windows', 'epoch_selection', 'fgm_epsilon',
})


def load_yaml_config(path):
    """Гиперпараметры из configs/config.yaml: слой поверх DEFAULT_CFG, ниже флагов CLI.
    Неизвестные ключи — ошибка: опечатка в yaml не должна молча игнорироваться."""
    yaml_path = Path(path)
    if not yaml_path.exists():
        raise FileNotFoundError(f'Конфиг не найден: {yaml_path}')
    values = yaml.safe_load(yaml_path.read_text(encoding='utf-8')) or {}
    unknown = set(values) - set(DEFAULT_CFG) - OVERRIDE_ONLY_KEYS
    if unknown:
        raise ValueError(f'В {yaml_path} неизвестные ключи: {sorted(unknown)}')
    return values


def resolve_yaml_overrides(config_arg=None):
    """Значения из configs/config.yaml; пусто, если файла нет и путь не задан явно."""
    config_path = config_arg or DEFAULT_CONFIG_PATH
    if Path(config_path).exists():
        print(f'Гиперпараметры из {config_path}')
        return load_yaml_config(config_path)
    if config_arg:
        raise SystemExit(f'Конфиг не найден: {config_arg}')
    print(f'{DEFAULT_CONFIG_PATH} не найден — значения по умолчанию из train.core.config')
    return {}

# --- sync:begin extraction(1).ipynb PANDAS_KWARGS VERT_RU VERTS REQUIRED_COLUMNS PERSON_RE WHITESPACE_RE PLACEHOLDER_RE NORMALIZE_RE ---
# chat_id обязательно строкой — могут быть ведущие нули.
PANDAS_KWARGS = {'dtype': {'chat_id': str}}


VERT_RU = {
    'Goods': 'Товары',
    'Transport': 'Транспорт',
    'Realty': 'Недвижимость',
    'Services': 'Услуги',
}


VERTS = list(VERT_RU)


REQUIRED_COLUMNS = ['chat_id', 'vertical', 'payload', 'target']


PERSON_RE = re.compile(r'<PERSON_NAME(?:-#\d+)?>')


WHITESPACE_RE = re.compile(r'\s+')


PLACEHOLDER_RE = re.compile(r'^<[A-Z_]+>$')


# любая последовательность в raw: пробелы | плейсхолдер | одиночный символ (перевод строки — в \s+)
NORMALIZE_RE = re.compile(r'\s+|<PERSON_NAME(?:-#\d+)?>|.')

# --- sync:end ---
