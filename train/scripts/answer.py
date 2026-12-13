"""make answer: чекпойнт best -> test.csv -> answer.csv (формат §5.3 ТЗ).

Чекпойнт по умолчанию — <output-dir>/experiments/<name>/checkpoints/best, то есть результат
make train; путь можно задать явно (--checkpoint, см. CHECKPOINT в Makefile).
Пороги p_none по умолчанию берутся из reports/metrics.json (секция 2b отчёта make train);
--threshold / --threshold-json перекрывают их, а для кастомного --checkpoint автоподхват
отключён (отчёт может относиться к другому чекпойнту).
"""
import argparse
import json
from pathlib import Path

from train.core.config import DEFAULT_CONFIG_PATH, DEFAULT_CFG, OUTPUT_DIR, resolve_yaml_overrides
from train.core.metrics import load_vertical_thresholds
from train.stages.predict import predict_test


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='answer.csv из чекпойнта экстрактора.')
    parser.add_argument('--config', default=None,
                        help='yaml с гиперпараметрами (по умолчанию configs/config.yaml; флаги CLI сильнее)')
    parser.add_argument('--data-dir', default='candidate_data', help='каталог с test.csv')
    parser.add_argument('--name', default=None,
                        help='имя эксперимента (по умолчанию из config.yaml или extractor)')
    parser.add_argument('--output-dir', default=None,
                        help='корень чекпойнтов (по умолчанию outputs)')
    parser.add_argument('--checkpoint', default=None,
                        help='путь к чекпойнту best (по умолчанию <output-dir>/experiments/<name>/checkpoints/best)')
    parser.add_argument('--output', default='answer.csv', help='путь итогового answer.csv')
    parser.add_argument('--threshold', type=float, default=None,
                        help='глобальный порог p_none; перекрывает пороги по вертикалям из metrics.json')
    parser.add_argument('--threshold-json', default=None,
                        help='пороги p_none по вертикалям JSON-словарём, например \'{"Goods": 0.35, ...}\' '
                             '(перекрывает metrics.json; взаимоисключимо с --threshold)')
    parser.add_argument('--gate-threshold', type=float, default=None,
                        help='порог затвора модели 1 (требует --classifier-dir)')
    parser.add_argument('--classifier-dir', default=None,
                        help='чекпойнт best модели 1 (NONE-классификатор) для каскада')
    return parser.parse_args(argv)


def build_cfg(args, yaml_overrides):
    cfg = dict(DEFAULT_CFG)
    cfg.update(yaml_overrides)
    cfg['name'] = args.name or cfg.get('name') or 'extractor'
    if args.threshold is not None and args.threshold_json is not None:
        raise SystemExit('--threshold и --threshold-json взаимоисключающие')
    if args.threshold_json is not None:
        cfg['threshold'] = json.loads(args.threshold_json)
    elif args.threshold is not None:
        cfg['threshold'] = args.threshold
    if args.gate_threshold is not None:
        cfg['gate_threshold'] = args.gate_threshold
    return cfg


def resolve_thresholds(args, cfg, reports_dir):
    """Порог(ы) p_none для answer: явный CLI > metrics.json (2b) > config.yaml.

    Автоподхват отчёта не делается для кастомного --checkpoint: metrics.json относится
    к чекпойнту best этого эксперимента и может не соответствовать другому чекпойнту.
    """
    if args.threshold is not None or args.threshold_json is not None:
        return cfg['threshold']
    if isinstance(cfg['threshold'], dict):
        return cfg['threshold']
    if args.checkpoint:
        print('--checkpoint задан вручную: пороги из metrics.json не применяю '
              '(для порогов по вертикалям передай --threshold-json)')
        return cfg['threshold']
    thresholds = load_vertical_thresholds(reports_dir)
    if thresholds is None:
        print(f'Пороги по вертикалям не найдены в {reports_dir / "metrics.json"} — '
              f'использую порог {cfg["threshold"]}')
        return cfg['threshold']
    print(f'пороги p_none по вертикалям из {reports_dir / "metrics.json"}')
    return thresholds


def resolve_checkpoint(args, name):
    if args.checkpoint:
        return Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else None
    return (output_dir or OUTPUT_DIR) / 'experiments' / name / 'checkpoints' / 'best'


def main(argv=None):
    args = parse_args(argv)
    cfg = build_cfg(args, resolve_yaml_overrides(args.config))
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    cfg['threshold'] = resolve_thresholds(
        args, cfg, output_dir / 'experiments' / cfg['name'] / 'reports')
    checkpoint = resolve_checkpoint(args, cfg['name'])
    frame = predict_test(cfg, checkpoint, data_dir=args.data_dir, output_csv=args.output,
                         classifier_dir=args.classifier_dir)
    return frame


if __name__ == '__main__':
    main()
