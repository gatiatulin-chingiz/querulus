# Local Querulus monitoring stack

1:1 с контуром: **Airflow → MSSQL (`Motor.agrafana`) → Grafana**.  
Дашборд — **ручной Import JSON** (не auto-provision).

**Боевой контур:**
- [`../dags/`](../dags/) — DAG в Airflow (по умолчанию **K8s + git clone**, как BUU)
- [`../pipeline/`](../pipeline/) — `.py` + `Makefile` + `.env` + JSON; код подтягивается clone’ом

**Локально:** `QUERULUS_DAG_MODE=bash` в compose; DAG из `../dags/`, скрипты volume.  
**Legacy:** [`../archive/`](../archive/) (gitignored).

**Pipeline:**
- `pipeline/errors.py` → `Querulus_errors`
- `pipeline/datadrift.py` → `Querulus_DataDrift` (OutBoxML)
- `pipeline/fin_effect.py` → `Querulus_FinEffect` (wide: `week_start, stem, slot, filial`)
- `pipeline/stream_check.py` → те же строки со `slot = 'stream'` (зовётся из `fin_effect`)
  - окна сбоя ручейка вырезаются из витрины до расчёта (`VITRINA_EXCLUDE_RANGES`, по умолчанию `2026-11-25..2026-12-27`) — в них не было `control` (`РезультатПроверки = −100`), ITT на таком окне не А/Б
- `pipeline/alert_email.py` → weekly mail + вложение `Querulus_DataDrift_<date>.xlsx` (та же таблица дрифта; DAG: пн 09:00 после metrics; локально `ALERT_DRY_RUN=1`, файлы в `ALERT_RESULTS_DIR`)

DAG: еженедельно по понедельникам `0 9 * * 1`; письмо в день запуска (`is_monday_alert`, FORCE_ALERT).

**FinEffect:** расчёт в `examples/querulus/src/querulus/fin_effect/`.  
В таблице: `filial='(все)'` — ITT/annual; `filial=<имя>` — coverage/paths/attn.

## Quick start

```bash
cd examples/querulus/monitoring/local
cp .env.example .env   # заполни пароли (motor_* + MSSQL_SA_PASSWORD)
docker compose up -d --build
```

Логины/пароли только в `.env` (не в compose/config/yaml).  
UI: порты и users — из `.env` (`GF_SECURITY_ADMIN_*`, `_AIRFLOW_WWW_USER_*`).

После `airflow-init` синтетика уже сгенерирована. В Airflow UI: DAG `querulus_monitoring` → Trigger.

**Дашборд:** Grafana → Dashboards → Import → файл  
`../pipeline/querulus_monitoring.json` → datasource **Querulus MSSQL**.

Фильтры:
- **Модель** — multi: main_* и second_* (весь дашборд, кроме «Ручейка»)
- **Филиал** — «Ручеёк» + gap

«Ручеёк: доля model по неделям заявления» — панель блока 3: `slot = 'stream'`,
точка = ISO-неделя заявления, значение = `coverage` (как во всех остальных
панелях); коридор 15–85% — обе руки в неделе живы, 100% — control нет (авария),
0% — модели нет. Жирная голубая линия — «сеть» (она и есть индикатор: в спокойные недели
46–67%), тонкие — филиалы: на ~20 инцидентах в неделю прыжок к 100% для филиала
рядовое явление (19% недель вне аварии проходят без control), а филиал всё время
на 100% — значит ручеёк в нём не настроен. Накопительная доля потока осталась
только в таблице «Сводка финэффекта» (`доля в model`).

Финэффект в данных только для stem в слоте main (second в фильтре есть, на финэффекте пусто).

## Без Docker (smoke)

Нужен доступный MSSQL (`Motor` + schema `agrafana`) и ODBC Driver 18:

```bash
export SOURCE_MODE=synthetic
export motor_host=localhost
export motor_name=Motor
export motor_user_name=sa
export motor_user_pass='...'
export SYNTHETIC_DATA_DIR="$(pwd)/synthetic/data"
export PYTHONPATH="$(pwd)/.."

python synthetic/generate.py
python ../pipeline/errors.py
python ../pipeline/datadrift.py
python ../pipeline/fin_effect.py     # включает проверку ручейка
```

Проверку ручейка можно прогнать отдельно и без записи в Motor (витрина —
локальная копия, `Motor` не трогается):

```bash
export FIN_EFFECT_MONITORING_PATH="$(pwd)/synthetic/data/fin_effect_monitoring.csv"
export STREAM_CHECK_DRY_RUN=1
python ../pipeline/stream_check.py
# в логе: stream check incidents / window / summary, STREAM DEAD если control нет
```

## Env

| Variable | Meaning |
|----------|---------|
| `motor_host` / `motor_name` / `motor_user_name` / `motor_user_pass` | Motor для pipeline (стиль BUU) |
| `MSSQL_*` | только Docker-образ MSSQL + Grafana datasource |
| `database_*` | OISUU (errors / fin_effect) |
| `SERVER_PROD8` / `USER_PROD8` / … | Oracle RTDM (datadrift) |
| `GF_SECURITY_ADMIN_USER` / `GF_SECURITY_ADMIN_PASSWORD` | Grafana UI |
| `_AIRFLOW_WWW_USER_USERNAME` / `_AIRFLOW_WWW_USER_PASSWORD` | Airflow UI |
| `SOURCE_MODE` | `synthetic` / `prod` |
| `FIN_EFFECT_VITRINA_EXCLUDE_RANGES` | окна сбоя, исключаемые из витрины (`ГГГГ-ММ-ДД..ГГГГ-ММ-ДД`, через запятую); пусто = не исключать |
| `STREAM_CHECK_WEEKS` | глубина недельного сплита ручейка (26) |
| `STREAM_CHECK_MIN_CONTROL_SHARE` | сетевая доля control ниже — «низкая» (0.05) |
| `STREAM_CHECK_STALE_DAYS` | витрина без свежих заявлений (21) |
| `STREAM_CHECK_DRY_RUN` | `1` — считать без записи в Motor |
| `STREAM_ALERT_WEEKS` | сколько недель ручейка показывать в письме (8) |

## Tables (`Motor.agrafana`)

- `Querulus_errors` — replace
- `Querulus_DataDrift` — append (guard `date+model_name+track`)
- `Querulus_FinEffect` — replace, grain `(week_start, stem, slot, filial)`;
  `slot = 'main'` — финэффект, `slot = 'stream'` — недельное деление потока
  (`stream_check`), только `n_incidents / n_model / n_control / coverage`

## Notes

- Airflow meta: **SQLite** (`SequentialExecutor`), не Postgres.
- Image: ODBC Driver 18 + `pyodbc` ([`requirements-airflow.txt`](../pipeline/requirements-airflow.txt)).
- В бой тащить только `monitoring/pipeline/`.
