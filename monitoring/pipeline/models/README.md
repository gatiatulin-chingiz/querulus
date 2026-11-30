# Pickle моделей для DataDrift

Train: Hive raw → `train_filter` → `prepare_dataset` (clf+rg), как у сервиса.
Для **rg** дополнительно `column_target > 0` (обычно `TARGET_SEV`, как
`data_filter_condition` при обучении). Clf и rg для PSI считаются раздельно.

Prod — маршруты `_DRIFT_ROUTES` (`pipeline/datadrift.py`), каждый = свой
`track` в `Querulus_DataDrift`:

- **input** (`kind=input`) — сырой JSON запроса ОИСУУ → `prepare_dataset` тем же
  encoding из pickle (сопоставимая плоскость с train, без вырожденных PSI);
- **model_output** (`kind=model`) — уже закодированный `df.output` /
  `output_outboxml` из Oracle; фильтр `FILIAL` сравнивается с названиями
  после decode code→label по pickle. GIBDD-заявки отсекаются в коде
  (`datadrift._GIBDD_*`), как и на input.

Список филиалов — `FILIALS` в `config.py` (общий с train-фильтром);
колонки, ГИБДД и маршруты зашиты в `datadrift` (`_FILIAL_COL`, `_GIBDD_*`,
`_DRIFT_ROUTES`). От slot/stem
код маршрутов не зависит: своп main/second = замена `slot`/`stem`/`hive`/`pickle`
у моделей.

- **PSI/KL/JS** — на закодированной плоскости (train≈prod).
- **`dif_*` / `mode_*`** — человекочитаемые лейблы: code→label по
  `feature.replace` из pickle (`strip` + `casefold`).

## Куда класть

Рядом с этим README, имя = stem из `pipeline/config.py` → `DEFAULT_DRIFT_MODELS`:

```text
monitoring/pipeline/models/
  querulus_ansamble_2026_04_18_v1.pickle
  UU_querulus_2026_11_05_12_44_24.pickle
```

Формат как у сервиса: один файл `{stem}.pickle` = `[clf, rg]`
(тот же артефакт, что в querulus-registry / `integration/results/`).

Datadrift читает pickle **config-only** (без catboost/patsy): нужен
`model_config` для `prepare_dataset` и обратного `replace`.

## Контур (Airflow → GitLab clone)

Pod клонирует `querulus_monitoring.git` в `/tmp`. Положите pickle **в этот
GitLab-репозиторий** в каталог `models/` (корень clone = содержимое `pipeline/`).

Альтернатива: каталог на шаре / PVC и env:

```text
DRIFT_MODELS_DIR=/path/to/pickles
```

Опционально в `DEFAULT_DRIFT_MODELS` у модели ключ `"pickle": "relative/or/abs.pickle"`.

## GitHub monorepo

`*.pickle` в `.gitignore` — в github не коммитятся. Для контура используйте
GitLab `querulus_monitoring` или внешний `DRIFT_MODELS_DIR`.
