# Пайплайн экстрактора максимальной цены покупателя (из extraction(1).ipynb). Запуск из корня: make help
# Гиперпараметры по умолчанию — в configs/config.yaml. Одноимённые make-переменные ниже
# передаются в CLI только когда заданы явно (make train LR=1e-5) и тогда перекрывают yaml.
PYTHON ?= python3
CONFIG ?= configs/config.yaml
DATA_DIR ?= candidate_data
OUTPUT_DIR ?= outputs
OUTPUT_CSV ?= answer.csv
NAME ?=
MODEL ?=
EPOCHS ?=
BATCH_SIZE ?=
LR ?=
MAX_LEN ?=
SEED ?=
THRESHOLD ?=
CHECKPOINT ?=
CLASSIFIER_DIR ?=
GATE_THRESHOLD ?=
FGM_EPSILON ?=
LOG_FILE ?=
EXTRA_TRAIN ?=

TRAIN_ARGS = --config "$(CONFIG)" --data-dir "$(DATA_DIR)" --output-dir "$(OUTPUT_DIR)"
ANSWER_ARGS = --config "$(CONFIG)" --data-dir "$(DATA_DIR)" --output-dir "$(OUTPUT_DIR)" \
              --output "$(OUTPUT_CSV)"

ifneq ($(NAME),)
TRAIN_ARGS += --name "$(NAME)"
ANSWER_ARGS += --name "$(NAME)"
endif
ifneq ($(MODEL),)
TRAIN_ARGS += --model "$(MODEL)"
endif
ifneq ($(EPOCHS),)
TRAIN_ARGS += --epochs $(EPOCHS)
endif
ifneq ($(BATCH_SIZE),)
TRAIN_ARGS += --batch-size $(BATCH_SIZE)
endif
ifneq ($(LR),)
TRAIN_ARGS += --lr $(LR)
endif
ifneq ($(MAX_LEN),)
TRAIN_ARGS += --max-len $(MAX_LEN)
endif
ifneq ($(SEED),)
TRAIN_ARGS += --seed $(SEED)
endif
ifneq ($(THRESHOLD),)
TRAIN_ARGS += --threshold $(THRESHOLD)
ANSWER_ARGS += --threshold $(THRESHOLD)
endif
ifneq ($(CHECKPOINT),)
ANSWER_ARGS += --checkpoint "$(CHECKPOINT)"
endif
ifneq ($(CLASSIFIER_DIR),)
TRAIN_ARGS += --classifier-dir "$(CLASSIFIER_DIR)"
ANSWER_ARGS += --classifier-dir "$(CLASSIFIER_DIR)"
endif
ifneq ($(GATE_THRESHOLD),)
ANSWER_ARGS += --gate-threshold $(GATE_THRESHOLD)
endif
ifneq ($(FGM_EPSILON),)
TRAIN_ARGS += --fgm-epsilon $(FGM_EPSILON)
endif
ifneq ($(LOG_FILE),)
TRAIN_ARGS += --log-file "$(LOG_FILE)"
endif
TRAIN_ARGS += $(EXTRA_TRAIN)

export TOKENIZERS_PARALLELISM := false

.PHONY: help all train answer selftest sync-check clean
.NOTPARALLEL:

all: train answer

help:
	@echo "make train       обучение экстрактора -> $(OUTPUT_DIR)/experiments/<name>/checkpoints/best + отчёты на val (пороги: reports/metrics.json)"
	@echo "make train LOG_FILE=logs/train.log   ... и весь вывод обучения дублируется в файл"
	@echo "make answer      чекпойнт best -> test -> $(OUTPUT_CSV) (пороги p_none по вертикалям из metrics.json)"
	@echo "make all         обучение и answer подряд"
	@echo "make selftest    самопроверки на синтетике (секунды, без GPU и данных)"
	@echo "make sync-check  модули train/ не разъехались с extraction(1).ipynb"
	@echo "make clean       удалить $(OUTPUT_DIR)/ и $(OUTPUT_CSV)"
	@echo "Гиперпараметры: $(CONFIG) (по умолчанию); NAME= MODEL= EPOCHS= BATCH_SIZE= LR= MAX_LEN= SEED= THRESHOLD="
	@echo "  передаются флагом CLI только когда заданы явно и тогда перекрывают конфиг, напр. make train LR=3e-5 NAME=lr3e5"
	@echo "Переменные: CONFIG= DATA_DIR= OUTPUT_DIR= OUTPUT_CSV= \\"
	@echo "            CHECKPOINT= CLASSIFIER_DIR= GATE_THRESHOLD= FGM_EPSILON= LOG_FILE= \\"
	@echo "            EXTRA_TRAIN=\"--tail-tokens 192 --stride 256 ...\" (любые флаги python3 -m train.scripts.train --help)"

train:
	$(PYTHON) -m train.scripts.train $(TRAIN_ARGS)

answer:
	$(PYTHON) -m train.scripts.answer $(ANSWER_ARGS)

selftest:
	$(PYTHON) -m train.scripts.selftest

sync-check:
	$(PYTHON) tools/sync_from_notebooks.py --check

clean:
	rm -rf "$(OUTPUT_DIR)" "$(OUTPUT_CSV)"
