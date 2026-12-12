"""Дообучение экстрактора (§6), FGM и sanity-переобучение (§8 ноутбука extraction(1).ipynb).

AdamW + линейный warmup, grad clip 1.0, fp32 без mixed precision. Окна обучения — те же, что
на инференсе (train_windows='all'); лучшая эпоха — по максимуму macro-F1 на сетке порогов
p_none (epoch_selection='sweep'). Чекпойнт best сохраняется сразу при улучшении, last —
в конце каждой эпохи.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup

from train.core.config import (
    DEFAULT_CFG, DEVICE, LOG_EVERY, OUTPUT_DIR, set_seed,
)
from train.core.metrics import macro_f1, threshold_sweep
from train.core.model import allowed_log_probs, build_answers, forward_logits, predict, span_loss
from train.core.spans import span_raw_text
from train.core.windows import (
    SpanDataset, VerticalBatchSampler, all_train_windows, make_collate_fn, vertical_groups,
)

# --- sync:begin extraction(1).ipynb save_checkpoint val_metrics val_metrics_sweep FGM ---
def save_checkpoint(model, tokenizer, path, cfg, best_epoch):
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    config = {key: str(value) for key, value in cfg.items()}
    config['best_epoch'] = best_epoch
    (path / 'train_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                             encoding='utf-8')


def val_metrics(model, tokenizer, rows, cfg):
    """Метрики val для выбора эпохи: macro-F1 экстрактора на пороге 0.5."""
    predicts = predict(model, tokenizer, rows, cfg)
    answers = build_answers(rows, predicts, 0.5)
    score = macro_f1(answers)
    p_none = np.array([a['p_none'] for a in answers])
    has_price = np.array([r['has_price'] for r in rows])
    try:
        auc = float(roc_auc_score(has_price, -p_none))
    except ValueError:
        auc = float('nan')
    return {'macro_f1': score['macro_f1'], 'by_vertical': score['by_vertical'],
            'answer_auc': auc}


def val_metrics_sweep(model, tokenizer, rows, cfg):
    """val_metrics плюс сетка порогов p_none (та же, что в разделе 2 оценки): инференс по val один,
    остальное — на CPU. best_macro_f1 — максимум по сетке, им выбирается эпоха."""
    predicts = predict(model, tokenizer, rows, cfg)
    answers = build_answers(rows, predicts, 0.5)
    score = macro_f1(answers)
    p_none = np.array([a['p_none'] for a in answers])
    has_price = np.array([r['has_price'] for r in rows])
    try:
        auc = float(roc_auc_score(has_price, -p_none))
    except ValueError:
        auc = float('nan')
    sweeps = threshold_sweep(rows, predicts)
    best = max(sweeps, key=lambda sweep: sweep['macro_f1'])
    return {'macro_f1': score['macro_f1'], 'by_vertical': score['by_vertical'], 'answer_auc': auc,
            'best_threshold': best['threshold'], 'best_macro_f1': best['macro_f1'],
            'sweep': sweeps}


class FGM:
    """Fast Gradient Method: adversarial-возмущение эмбеддингов слов. attack() сдвигает каждую
    строку таблицы эмбеддингов, у которой есть градиент, на вектор длины epsilon вдоль градиента
    (норма L2); restore() возвращает исходные веса. Неиспользованные строки не трогаются."""

    def __init__(self, model, epsilon):
        self.model, self.epsilon, self.backup = model, epsilon, []

    def attack(self, emb_name='word_embeddings'):
        self.backup = []
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name and param.grad is not None:
                self.backup.append((param, param.data.clone()))
                norm = param.grad.norm(dim=-1, keepdim=True)
                param.data.add_(self.epsilon * param.grad / (norm + 1e-12))

    def restore(self):
        for param, data in self.backup:
            param.data = data

# --- sync:end ---


def train_model(cfg, train_rows, val_rows, output_dir=None):
    """Дообучение (train_model ноутбука). train_rows — все train-диалоги после дедупа
    со спан-разметкой; val_rows — весь val со спанами."""
    output_dir = Path(output_dir or OUTPUT_DIR)
    set_seed(cfg['seed'])
    tokenizer = AutoTokenizer.from_pretrained(cfg['model'], use_fast=True)
    if tokenizer.pad_token_id is None:
        raise ValueError(f'У токенизатора {cfg["model"]} нет pad_token_id')
    model = AutoModelForQuestionAnswering.from_pretrained(cfg['model']).to(DEVICE)

    windows_mode = cfg.get('train_windows', 'all')
    if windows_mode == 'all':
        train_ds = all_train_windows(train_rows, tokenizer, cfg)
    elif windows_mode == 'single':
        train_ds = SpanDataset(train_rows, tokenizer, cfg, mode='train')
    else:
        raise ValueError(f'Неизвестный train_windows: {windows_mode!r} (ожидалось all или single)')
    if train_ds.skipped:
        print('Пропущено при сборке train-датасета:', dict(train_ds.skipped))
    services_windows = [w for w in train_ds.windows
                        if train_rows[w['row']]['vertical'] == 'Services']
    services_span = sum(w['start'] > 0 for w in services_windows)
    services_none = len(services_windows) - services_span
    if services_span and services_none:
        # обратные частоты классов Services (средний вес = 1): NONE в Services частый, спан редкий
        serv_weights = (len(services_windows) / (2 * services_none),
                        len(services_windows) / (2 * services_span))
        print(f'Services: NONE {services_none:,} окон '
              f'({100 * services_none / len(services_windows):.0f}%), спан {services_span:,} '
              f'({100 * services_span / len(services_windows):.0f}%) — веса лосса none/span '
              f'{serv_weights[0]:.2f}/{serv_weights[1]:.2f}')
    else:
        serv_weights = None  # один класс в Services — балансировать нечем
    collate = make_collate_fn(tokenizer.pad_token_id)
    if cfg.get('vertical_balanced') and not cfg.get('vertical_batches'):
        raise ValueError('vertical_balanced требует vertical_batches=True')
    if cfg.get('balance_price') and not cfg.get('vertical_batches'):
        raise ValueError('balance_price требует vertical_batches=True')
    if cfg.get('vertical_batches'):
        groups = vertical_groups(train_ds, train_rows, by_price=cfg.get('balance_price'))
        batch_sampler = VerticalBatchSampler(groups, cfg['batch_size'], cfg['seed'],
                                             balanced=cfg.get('vertical_balanced'))
        train_loader = DataLoader(train_ds, batch_sampler=batch_sampler,
                                  collate_fn=collate, num_workers=cfg['num_workers'])
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True,
                              collate_fn=collate, num_workers=cfg['num_workers'])

    fgm = FGM(model, cfg['fgm_epsilon']) if cfg.get('fgm_epsilon') else None
    selection_mode = cfg.get('epoch_selection', 'sweep')
    if selection_mode not in ('sweep', 'fixed'):
        raise ValueError(f'Неизвестный epoch_selection: {selection_mode!r} (ожидалось sweep или fixed)')

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg['epochs']
    warmup_steps = int(round(cfg['warmup_ratio'] * total_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    exp_dir = output_dir / 'experiments' / cfg['name']
    checkpoints_dir = exp_dir / 'checkpoints'
    history = []
    best_score, best_epoch, epochs_without_improvement = float('-inf'), None, 0
    best_fixed = 0.0
    started = time.time()
    batching = ''
    if cfg.get('vertical_batches'):
        batching = ' | батчи по вертикалям'
        if cfg.get('balance_price'):
            batching = ' | батчи по вертикаль × цена'
        if cfg.get('vertical_balanced'):
            batching += ', сбалансированы'
    windows_note = 'все окна инференса' if windows_mode == 'all' else 'одно окно на диалог'
    selection_note = 'максимум по сетке порогов' if selection_mode == 'sweep' else 'порог 0.5'
    fgm_note = f' | FGM eps {fgm.epsilon}' if fgm is not None else ''
    print(f'Устройство: {DEVICE} (fp32) | модель: {cfg["model"]} | train {len(train_ds):,} окон '
          f'({windows_note}) | val {len(val_rows):,} | max_len {cfg["max_len"]}{batching} | '
          f'выбор эпохи: {selection_note}{fgm_note}')

    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        epoch_started, running_loss, running_n, epoch_loss_sum, epoch_loss_n = (
            time.time(), 0.0, 0, 0.0, 0)
        for step, (input_ids, attention_mask, buyer, start, end, _rows) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            buyer = buyer.to(DEVICE)
            start = start.to(DEVICE)
            end = end.to(DEVICE)
            start_logits, end_logits = forward_logits(model, input_ids, attention_mask)
            batch_verticals = {train_rows[int(i)]['vertical'] for i in _rows.tolist()}
            serv = serv_weights if batch_verticals == {'Services'} else None
            loss = span_loss(allowed_log_probs(start_logits, buyer),
                             allowed_log_probs(end_logits, buyer), start, end, serv=serv)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if fgm is not None:
                fgm.attack()
                start_logits, end_logits = forward_logits(model, input_ids, attention_mask)
                span_loss(allowed_log_probs(start_logits, buyer),
                          allowed_log_probs(end_logits, buyer), start, end, serv=serv).backward()
                fgm.restore()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * len(start)
            running_n += len(start)
            epoch_loss_sum += loss.item() * len(start)
            epoch_loss_n += len(start)
            if step % LOG_EVERY == 0 or step == steps_per_epoch:
                print(f'  эпоха {epoch}/{cfg["epochs"]} шаг {step}/{steps_per_epoch} '
                      f'loss {running_loss / running_n:.4f} lr {scheduler.get_last_lr()[0]:.2e}',
                      flush=True)
                running_loss, running_n = 0.0, 0

        val_fn = val_metrics_sweep if selection_mode == 'sweep' else val_metrics
        metrics = val_fn(model, tokenizer, val_rows, cfg)
        metrics['epoch'] = epoch
        metrics['train_loss'] = epoch_loss_sum / max(epoch_loss_n, 1)
        metrics['epoch_seconds'] = round(time.time() - epoch_started)
        history.append(metrics)
        bv = metrics['by_vertical']
        swept = (f' | по сетке порогов {metrics["best_macro_f1"]:.4f} при пороге '
                 f'{metrics["best_threshold"]:.2f}') if 'best_macro_f1' in metrics else ''
        print(f'Эпоха {epoch}: train_loss {metrics["train_loss"]:.4f} '
              f'val macro-F1 {metrics["macro_f1"]:.4f} '
              f'(Goods {bv["Goods"]["F1"]:.3f} Transport {bv["Transport"]["F1"]:.3f} '
              f'Realty {bv["Realty"]["F1"]:.3f} Services {bv["Services"]["F1"]:.3f}) '
              f'auc {metrics["answer_auc"]:.4f}{swept} | {metrics["epoch_seconds"]} с', flush=True)
        selection = metrics.get('best_macro_f1', metrics['macro_f1'])
        if selection > best_score:
            best_score, best_epoch = selection, epoch
            best_fixed = metrics['macro_f1']
            epochs_without_improvement = 0
            save_checkpoint(model, tokenizer, checkpoints_dir / 'best', cfg, best_epoch)
        else:
            epochs_without_improvement += 1
            if cfg['patience'] is not None and epochs_without_improvement >= cfg['patience']:
                print(f'Ранняя остановка: {epochs_without_improvement} эпох без улучшения macro-F1')
                break
        save_checkpoint(model, tokenizer, checkpoints_dir / 'last', cfg, best_epoch)

    if best_epoch is None:
        best_score = 0.0
        save_checkpoint(model, tokenizer, checkpoints_dir / 'best', cfg, None)
    report = {
        'cfg': {key: str(value) for key, value in cfg.items()},
        'device': str(DEVICE),
        'precision': 'fp32',
        'train_windows': len(train_ds),
        'train_windows_mode': windows_mode,
        'epoch_selection': selection_mode,
        'fgm_epsilon': cfg.get('fgm_epsilon'),
        'train_skipped': dict(train_ds.skipped),
        'val_rows': len(val_rows),
        'warmup_steps': warmup_steps,
        'total_steps': total_steps,
        'history': history,
        'best_epoch': best_epoch,
        'best_macro_f1': best_score,
        'best_fixed_macro_f1': best_fixed,
        'total_seconds': round(time.time() - started),
    }
    reports_dir = exp_dir / 'reports'
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / 'train_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    score_note = ' по сетке порогов' if selection_mode == 'sweep' else ''
    print(f'Готово за {report["total_seconds"] // 60} мин. Лучшая эпоха {best_epoch} '
          f'(macro-F1 {best_score:.4f}{score_note}; при пороге 0.5 — {best_fixed:.4f}). '
          f'Чекпойнты: {checkpoints_dir.resolve()}')

    return {
        'cfg': cfg,
        'checkpoint': checkpoints_dir / 'best',
        'best_epoch': best_epoch,
        'best_macro_f1': best_score,
        'history': history,
        'params_m': round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        'seconds': report['total_seconds'],
    }


def sanity_overfit(train_rows, n_rows=64, steps=200, lr=5e-5):
    """Быстрая проверка пайплайна переобучением: на 64 диалогах (с ценой и без) модель обязана
    почти идеально выучить и спаны, и NONE. Если нет — баг разметки/оффситов/меток."""
    cfg = {'name': 'sanity', 'model': DEFAULT_CFG['model'], 'max_len': 512, 'tail_tokens': 128,
           'stride': 384, 'max_span_tokens': 24, 'eval_batch_size': 32, 'seed': 42,
           'num_workers': 0}
    with_price = [r for r in train_rows if r['span'] is not None][:n_rows // 2]
    without_price = [r for r in train_rows if r['span'] is None][:n_rows - n_rows // 2]
    rows = with_price + without_price
    tokenizer = AutoTokenizer.from_pretrained(cfg['model'], use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(cfg['model']).to(DEVICE)
    dataset = SpanDataset(rows, tokenizer, cfg, mode='train')
    loader = DataLoader(dataset, batch_size=8, shuffle=True,
                        collate_fn=make_collate_fn(tokenizer.pad_token_id), num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    iterator = iter(loader)
    for _step in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        input_ids, attention_mask, buyer, start, end, _rows = batch
        start_logits, end_logits = forward_logits(model, input_ids.to(DEVICE),
                                                  attention_mask.to(DEVICE))
        loss = span_loss(allowed_log_probs(start_logits, buyer.to(DEVICE)),
                         allowed_log_probs(end_logits, buyer.to(DEVICE)),
                         start.to(DEVICE), end.to(DEVICE))
        if not torch.isfinite(loss):
            raise RuntimeError(f'sanity_overfit: loss не конечен ({loss.item():g}) '
                               f'на шаге {_step + 1}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    predicts = predict(model, tokenizer, rows, cfg)
    exact = 0
    for row, record in zip(with_price, predicts):
        if record['cs'] is not None and record['p_none'] < 0.9:
            raw_text, _single = span_raw_text(row, record['cs'], record['ce'])
            if raw_text == row['target']:
                exact += 1
    none_hits = sum(1 for record in predicts[len(with_price):] if record['p_none'] >= 0.9)
    share_price, share_none = exact / len(with_price), none_hits / len(without_price)
    print(f'overfit sanity: точных спанов {exact}/{len(with_price)} ({100 * share_price:.0f}%), '
          f'NONE распознано {none_hits}/{len(without_price)} ({100 * share_none:.0f}%) — '
          'ожидаем ~100%')
    return share_price, share_none
