# Пайплайн экстрактора максимальной цены покупателя (из extraction(1).ipynb). Запуск из корня: make help
PYTHON ?= python3
CONFIG ?= configs/config.yaml
DATA_DIR ?= candidate_data
OUTPUT_DIR ?= outputs
OUTPUT_CSV ?= answer.csv
NAME ?= extractor
MODEL ?= deepvk/deberta-v1-distill
EPOCHS ?= 5
BATCH_SIZE ?= 16
LR ?= 2e-5
MAX_LEN ?= 512
SEED ?= 42
THRESHOLD ?= 0.5
CHECKPOINT ?=
CLASSIFIER_DIR ?=
GATE_THRESHOLD ?=
FGM_EPSILON ?=
LOG_FILE ?=
EXTRA_TRAIN ?=

TRAIN_ARGS = --config "$(CONFIG)" --data-dir "$(DATA_DIR)" --name "$(NAME)" --output-dir "$(OUTPUT_DIR)" \
             --model "$(MODEL)" --epochs $(EPOCHS) --batch-size $(BATCH_SIZE) --lr $(LR) \
             --max-len $(MAX_LEN) --seed $(SEED) --threshold $(THRESHOLD)
ANSWER_ARGS = --config "$(CONFIG)" --data-dir "$(DATA_DIR)" --name "$(NAME)" --output-dir "$(OUTPUT_DIR)" \
              --threshold $(THRESHOLD) --output "$(OUTPUT_CSV)"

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
	@echo "make train       обучение экстрактора -> $(OUTPUT_DIR)/experiments/$(NAME)/checkpoints/best + отчёты на val (пороги: reports/metrics.json)"
	@echo "make train LOG_FILE=logs/train.log   ... и весь вывод обучения дублируется в файл"
	@echo "make answer      чекпойнт best -> test -> $(OUTPUT_CSV) (формат §5.3 ТЗ)"
	@echo "make all         обучение и answer подряд"
	@echo "make selftest    самопроверки на синтетике (секунды, без GPU и данных)"
	@echo "make sync-check  модули train/ не разъехались с extraction(1).ipynb"
	@echo "make clean       удалить $(OUTPUT_DIR)/ и $(OUTPUT_CSV)"
	@echo "Гиперпараметры: configs/config.yaml; приоритет — конфиг кода < yaml < флаги CLI"
	@echo "Переменные: CONFIG= DATA_DIR= NAME= MODEL= EPOCHS= BATCH_SIZE= LR= MAX_LEN= SEED= THRESHOLD= \\"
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
