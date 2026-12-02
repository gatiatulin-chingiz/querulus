# Querulus monitoring pipeline (contour / BUU-style Airflow pod)
#
# Airflow K8s DAG calls targets one-by-one (separate pods / Airflow tasks):
#   make venv | test | errors | datadrift | fin_effect | alert_email
# Local one-shot still works:
#   make automl   # all stages; Mon (or ALERT_FORCE=1) -> alert_email
#
# Что трогает диск:
#   make venv   — СОЗДАЁТ ./venv (поверх, если уже есть — python -m venv обновит)
#   make clean  — УДАЛЯЕТ ./venv, .pytest_cache, __pycache__
#   этапы       — только читают код/venv и пишут в БД Motor (локально файлы не чистят)
# Каталог clone на PVC стирает НЕ Makefile, а таска prepare в DAG (rm -rf).

# Standalone clone (querulus_monitoring.git): PIPE=repo root (flat).
# Nested in monorepo: PIPE/.. = monitoring/ (пакет pipeline), ../../src = querulus.
# Импорты ``pipeline.*`` на контуре поднимает _bootstrap_path.py.
PIPE := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
export PYTHONPATH := $(PIPE):$(PIPE)/..:$(PIPE)/src:$(PIPE)/../..:$(PIPE)/../../src:$(PYTHONPATH)

# PIP_* — длинный timeout: repo.vsk.ru иногда рвёт большие wheel (nvidia-nccl и т.п.)
export PIP_DEFAULT_TIMEOUT ?= 300
PIP_EXTRA := --extra-index-url https://repo.vsk.ru/repository/pipdiligence/simple --trusted-host repo.vsk.ru --default-timeout=$(PIP_DEFAULT_TIMEOUT)

# Создать виртуальное окружение и поставить зависимости с VSK PyPI
venv:
	echo $@ processing...
	python3 -m venv ./venv
	venv/bin/python3 -m pip config set global.index-url 'http://repo.vsk.ru/repository/pypi.org/simple'
	venv/bin/python3 -m pip config set global.extra-index-url 'https://repo.vsk.ru/repository/pipdiligence/simple'
	venv/bin/python3 -m pip config set global.trusted-host 'repo.vsk.ru'
	# 1) pip + setuptools (pkg_resources)
	venv/bin/python3 -m pip install --upgrade pip setuptools wheel
	# 2) pyarrow ТОЛЬКО wheel
	./venv/bin/pip3 install $(PIP_EXTRA) --only-binary=pyarrow "pyarrow>=14.0,<20"
	# 3) лёгкие зависимости без outboxml
	./venv/bin/pip3 install $(PIP_EXTRA) -r requirements.txt
	# 4) outboxml без transitive CUDA/torch (nvidia-nccl ~GB, timeout на контуре)
	./venv/bin/pip3 install $(PIP_EXTRA) --no-deps "outboxml>=0.10.1"
	# 5) mldataworker — прежнее имя библиотеки; нужен только дрифту
	#    (DRIFT_ENGINE=mldataworker). prepare/unpickle остаются на outboxml.
	./venv/bin/pip3 install $(PIP_EXTRA) --no-deps "mldataworker"

# Заглушка под BUU-контракт (у нас данные не из git-fetch)
fetch:
	@echo "No fetch step - sources: OISUU + Oracle RTDM + Hive reference"

# Быстрая проверка синтаксиса без хождения в БД
test:
	@echo "Running syntax checks..."
	./venv/bin/python3 -m py_compile _bootstrap_path.py config.py settings.py db.py hadoop_extractor.py write_sql.py ensure_tables.py errors.py datadrift.py fin_effect.py alert_email.py check_mldataworker_parity.py
	@echo "Syntax checks passed."

# Создать Querulus_* таблицы на Motor (IF NOT EXISTS; БД/schema не трогаем)
tables:
	@echo "=== ensure Motor.agrafana tables ==="
	./venv/bin/python3 ensure_tables.py

# --- этапы пайплайна (каждая цель = отдельная Airflow-таска на контуре) -------

# Ошибки модели: MatemModelsLogs (MSSQL) -> Motor.agrafana
errors:
	@echo "=== errors ==="
	./venv/bin/python3 errors.py

# DataDrift: Oracle prod + Hive train -> PSI/метрики в Motor
datadrift:
	@echo "=== datadrift ==="
	./venv/bin/python3 datadrift.py

# Разовая диагностика: prepare_dataset настоящим mldataworker vs outboxml
# на одном маршруте (pickle + Hive). В БД не пишет; exit 2 = есть расхождения.
# Аргументы: PARITY_ARGS="--slot main --limit 20000" make parity
parity:
	@echo "=== parity (prepare_dataset: mldataworker vs outboxml) ==="
	./venv/bin/python3 check_mldataworker_parity.py $(PARITY_ARGS)

# Фин.эффект: OISUU-витрина + Hive train (main) как retro -> Motor
fin_effect:
	@echo "=== fin_effect ==="
	./venv/bin/python3 fin_effect.py

# Еженедельное письмо (DAG сам решает, звать ли цель — ShortCircuit в понедельник)
alert_email:
	@echo "=== alert_email ==="
	./venv/bin/python3 alert_email.py

# Локальный one-shot: все метрики подряд; письмо — только пн / ALERT_FORCE
automl: errors datadrift fin_effect
	@dow=$$(date +%u); \
	if [ "$$dow" = "1" ] || [ "$${ALERT_FORCE}" = "1" ] || [ "$${ALERT_FORCE}" = "true" ]; then \
		echo "Weekly alert (Monday or ALERT_FORCE)..."; \
		$(MAKE) alert_email; \
	else \
		echo "Skip alert_email (weekday=$$dow, ALERT_FORCE=$${ALERT_FORCE:-})"; \
	fi

# Заглушка под BUU-контракт (результаты уже в Motor, отдельного push нет)
push:
	@echo "No push step - results written to MSSQL agrafana"

# УДАЛЯЕТ локальный venv и кэши Python. На контуре обычно не зовётся:
# prepare в DAG делает rm -rf всего workdir целиком перед новым clone.
clean:
	@echo "Cleaning up..."
	rm -rf venv
	rm -rf .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@echo "Done."
