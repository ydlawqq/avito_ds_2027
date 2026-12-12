"""make train: данные -> дообучение экстрактора на всех диалогах -> отчёт на val.

Чекпойнт best: <output-dir>/experiments/<name>/checkpoints/best; отчёты (train_report.json,
metrics.json, errors.md, val_predictions.csv) — в <output-dir>/experiments/<name>/reports/.
--log-file дублирует весь вывод (stdout и stderr) в файл.
"""
import argparse
import sys
from pathlib import Path

from train.core.config import DEFAULT_CFG, resolve_yaml_overrides
from train.core.data import prepare_dataset
from train.stages.evaluation import evaluate_model
from train.stages.training import train_model


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def __getattr__(self, name):
        # isatty/fileno и прочее — у реального stdout, сюда приходят чужие проверки потока
        return getattr(self.streams[0], name)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Дообучение экстрактора максимальной цены.')
    parser.add_argument('--data-dir', default='candidate_data',
                        help='каталог с train.csv и val.csv')
    parser.add_argument('--log-file', default=None,
                        help='файл, в который дублируется весь вывод обучения (каталог создаётся)')
    parser.add_argument('--config', default=None,
                        help='yaml с гиперпараметрами (по умолчанию configs/config.yaml; флаги CLI сильнее)')
    parser.add_argument('--name', default=None,
                        help='имя эксперимента (подкаталог outputs; по умолчанию из config.yaml или extractor)')
    parser.add_argument('--output-dir', default=None, help='корень отчётов и чекпойнтов (по умолчанию outputs)')
    parser.add_argument('--model', default=None, help='HF-модель или путь')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--eval-batch-size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight-decay', type=float, default=None)
    parser.add_argument('--warmup-ratio', type=float, default=None)
    parser.add_argument('--max-len', type=int, default=None)
    parser.add_argument('--tail-tokens', type=int, default=None)
    parser.add_argument('--stride', type=int, default=None)
    parser.add_argument('--max-span-tokens', type=int, default=None)
    parser.add_argument('--threshold', type=float, default=None,
                        help='порог p_none для конвейера в отчёте (порог для answer выбирает make answer)')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--patience', type=int, default=None,
                        help='эпох без улучшения до ранней остановки (0 — выключить)')
    parser.add_argument('--vertical-batches', action='store_true',
                        help='батчи однородны по вертикали')
    parser.add_argument('--vertical-balanced', action='store_true',
                        help='поровну батчей на вертикаль (требует --vertical-batches)')
    parser.add_argument('--balance-price', action='store_true',
                        help='группы «вертикаль × наличие цены» (требует --vertical-batches)')
    parser.add_argument('--train-windows', choices=('all', 'single'), default=None,
                        help='all — окна обучения совпадают с окнами инференса; single — одно окно на диалог')
    parser.add_argument('--epoch-selection', choices=('sweep', 'fixed'), default=None,
                        help='sweep — эпоха по максимуму macro-F1 на сетке порогов; fixed — по порогу 0.5')
    parser.add_argument('--fgm-epsilon', type=float, default=None,
                        help='включить adversarial-обучение FGM с шагом eps')
    parser.add_argument('--classifier-dir', default=None,
                        help='чекпойнт best модели 1 (NONE-классификатор) для каскада в отчёте')
    return parser.parse_args(argv)


def build_cfg(args, yaml_overrides):
    cfg = dict(DEFAULT_CFG)
    cfg.update(yaml_overrides)
    cfg['name'] = args.name or cfg.get('name') or 'extractor'
    overrides = {
        'model': args.model, 'epochs': args.epochs, 'batch_size': args.batch_size,
        'eval_batch_size': args.eval_batch_size, 'lr': args.lr,
        'weight_decay': args.weight_decay, 'warmup_ratio': args.warmup_ratio,
        'max_len': args.max_len, 'tail_tokens': args.tail_tokens, 'stride': args.stride,
        'max_span_tokens': args.max_span_tokens, 'threshold': args.threshold,
        'seed': args.seed, 'num_workers': args.num_workers, 'patience': args.patience,
        'train_windows': args.train_windows,
        'epoch_selection': args.epoch_selection, 'fgm_epsilon': args.fgm_epsilon,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    if args.patience == 0:
        cfg['patience'] = None
    for flag in ('vertical_batches', 'vertical_balanced', 'balance_price'):
        if getattr(args, flag):
            cfg[flag] = True
    return cfg


def main(argv=None):
    args = parse_args(argv)
    cfg = build_cfg(args, resolve_yaml_overrides(args.config))
    log_file = None
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open('w', encoding='utf-8', buffering=1)
        sys.stdout = _Tee(sys.__stdout__, log_file)
        sys.stderr = _Tee(sys.__stderr__, log_file)
    try:
        train_rows, val_rows = prepare_dataset(args.data_dir)

        print(f'=== Эксперимент «{cfg["name"]}»: {cfg["model"]} ===\n')
        trained = train_model(cfg, train_rows, val_rows, output_dir=args.output_dir)
        report = evaluate_model(cfg, trained['checkpoint'], val_rows,
                                output_dir=args.output_dir, classifier_dir=args.classifier_dir)

        score = report['pipeline']
        bv = score['by_vertical']
        best_sweep = max(report['threshold_sweep'], key=lambda sweep: sweep['macro_f1'])
        print('\n=== Итог ===')
        print(f'macro-F1 {score["macro_f1"]:.4f} '
              f'(Goods {bv["Goods"]["F1"]:.3f} Transport {bv["Transport"]["F1"]:.3f} '
              f'Realty {bv["Realty"]["F1"]:.3f} Services {bv["Services"]["F1"]:.3f})')
        print(f'максимум по сетке порогов: {best_sweep["macro_f1"]} при пороге {best_sweep["threshold"]}')
        print(f'macro-F1 с порогами по вертикалям: {report["per_vertical"]["pipeline"]["macro_f1"]:.4f} '
              f'({report["per_vertical"]["thresholds"]})')
        print(f'чекпойнт: {trained["checkpoint"]}')
        return trained, report
    finally:
        if log_file is not None:
            log_file.flush()
            log_file.close()
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__


if __name__ == '__main__':
    main()
