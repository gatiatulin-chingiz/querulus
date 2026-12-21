# AGENTS.md — Querulus

Контракт для любого агента (Qoder, Cursor, opencode, Codex). Прочитай файл
целиком до первой правки. Не копируй его правила в другие файлы — ссылайся.

## 1. Карта репозитория

- `src/querulus/` — библиотека: подготовка данных, модели, `fin_effect`.
- `monitoring/pipeline/` — пайплайн мониторинга; на контуре это **корень**
  отдельного репозитория `querulus_monitoring`, поэтому `pipeline.*` —
  пакет первого уровня (`_bootstrap_path.py` поднимает пути).
- `monitoring/pipeline/querulus/` — вендорная копия библиотеки для контура.
- `monitoring/dags/` — Airflow DAG: `prepare → errors | datadrift |
  fin_effect → is_monday_alert → alert_email`.
- `monitoring/local/synthetic/` — локальные smoke-прогоны без БД.
- `tests/` — unittest; `tests/_mldataworker_shim.py` — только для тестов.
- `lawyer_service/`, `notebooks/`, `integration/`, `archive/` — не часть
  мониторинга, не трогать без явного запроса.

## 2. Окружение и команды

Локальный Python — только `outboxml/.venv`, глобальный не использовать.
Контур — Python >= 3.10: синтаксис 3.11+ (`tomllib`, `StrEnum` и т.п.)
запрещён.

Тесты (из `examples/querulus`):

```bash
PYTHONPATH=tests ../../.venv/Scripts/python.exe -m unittest discover -s tests -t .
```

`PYTHONPATH=tests` обязателен: иначе `test_datadrift_engine` и
`test_datadrift_mappings` падают на `_mldataworker_shim`.

Стиль (root venv, Ruff):

```bash
../../.venv/Scripts/ruff.exe check --isolated \
  --config 'lint.isort.known-first-party=["pipeline","querulus"]' \
  --select E,F,I --line-length 79 monitoring src tests
../../.venv/Scripts/ruff.exe format --line-length 79 --check monitoring src tests
```

Мониторинг на контуре: `cd monitoring/pipeline && make venv`, затем
`make test | errors | datadrift | fin_effect | alert_email`. `make test` —
только `py_compile`, не тесты. Локальный one-shot — `make automl`.

## 3. Инварианты домена (менять только по явному запросу)

- Схема БД, имена таблиц и колонок Motor `agrafana` не меняются.
- Guard-ключи записи:
  - drift — `date / model_name / track`;
  - errors — `run_date / stem / slot / model_version / error_fingerprint`;
  - fin_effect — `week_start / stem / slot / filial`.
- Фильтры домена — код-константы, не настройки: маршруты `_DRIFT_ROUTES`,
  исключение ГИБДД, белый список `FILIALS`, колонка филиала.
- `FORCE_ALERT = True` в DAG — намеренно.
- Запись drift/errors только добавляет новые ключи (`write_append_guarded`):
  прошлые даты и ошибочные строки автоматически не исправляются. Backfill —
  отдельная операция, только по запросу.
- fin_effect пересчитывает всё окно `pilot_start…as_of` на дату пересчёта
  (снимок) и перезаписывает только строки этой даты
  (`write_replace_weeks`); прошлые даты не трогает.
- Окно ретро-приоров `RETRO_AS_OF_DEFAULT` (2025-06-30) общее для пайплайна,
  HTML-отчёта и ноутбуков; переопределение — `FIN_EFFECT_RETRO_AS_OF`.
- Формулы и константы финэффекта (`ITT/Yult`, residual 0.07, ставка 12%,
  `FORMULA_VERSION`, bootstrap=0 в пайплайне) не меняются. Соглашение
  закрывается сразу либо никогда; выплаты без соглашения нет;
  `compliance_100` — гипотетическая оценка, не факт кассы.
- `mldataworker` — имя пакета на контуре и контракт импорта в pickle.
  Пикли со старым `outboxml.*` резолвятся алиасом на `mldataworker.*`;
  переименование ломает загрузку моделей.
- Вендорная копия `monitoring/pipeline/querulus/` синхронизируется с
  `src/querulus/` побайтово (6 модулей; `__init__.py` намеренно разный).
- `config.py` — только параметры, которые реально варьируются. Маршруты,
  фильтры и структура — код.

## 4. Правила изменения кода

- Источник правды — `src/`; после правки синхронизировать вендор.
- Логи фильтров обязаны показывать `rows N → M` и `shape=(rows, cols)`.
- Не менять методику расчёта под видом рефакторинга. Если меняется
  поведение — это отдельный пункт в отчёте и CHANGELOG.
- Не добавлять глобальные кеши и скрытое состояние между прогонами.
- Удалять мёртвый код, а не комментировать.
- Неиспользуемые аргументы/обёртки не оставлять «на будущее».

## 5. Git и выкладка

- `examples/querulus` — вложенный git-репозиторий (GitHub). Контурный
  GitLab `querulus_monitoring` обновляется отдельно.
- Коммит и пуш — только по команде «пушим». Без неё правки остаются
  локальными.
- Каждый фикс — запись в `monitoring/CHANGELOG.md` (файл в gitignore, но
  ведётся).
- Стиль сообщений: `fix(drift): ...`, `refactor(monitoring): ...`.
- Не коммитить: чужие незавершённые изменения (`lawyer_service`),
  untracked-артефакты, логи, отчёты, секреты.
- «Готово» без проверки на контуре — только «локально проверено»:
  реальные Oracle/Hive/Motor/SMTP/Airflow здесь недоступны.

## 6. Чего не трогать без запроса

- `monitoring/archive/`, историю в БД, схему, права.
- Персональные скрипты, логи, `error (N).json`, HTML-отчёты.
- `FORCE_ALERT`, guard-ключи, фильтры и формулы — даже если кажется
  «ошибкой». Сначала отчёт с цифрами, потом решение пользователя.

## 7. Бриф задачи

Перед нетривиальной работой (и всегда перед запуском субагентов) заполни
`docs/brief.template.md` → `docs/brief.md` и передай путь исполнителю.
Субагент не видит диалог: всё, что не в брифе и не в этом файле, для него
не существует. Отчёт пользователю — по-русски.
