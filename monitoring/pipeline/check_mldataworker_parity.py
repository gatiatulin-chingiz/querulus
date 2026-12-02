"""Контурная проверка: prepare_dataset(mldataworker) vs prepare_dataset(outboxml).

Запуск в том же venv, что и ``make datadrift`` (нужны настоящий
mldataworker + outboxml + доступ к Hive):

    make parity                                   # slot main, все строки
    PARITY_ARGS="--limit 20000" make parity       # быстрый прогон
    venv/bin/python check_mldataworker_parity.py --slot main --tracks clf

Скрипт ничего не пишет в БД: читает pickle + Hive-train одним маршрутом,
готовит данные clf/rg обеими библиотеками и печатает таблицу расхождений.
Код подготовки повторяет ``pipeline/datadrift.py``
(``apply_train_filter`` → ``_filter_target_range`` → ``prepare_dataset``
→ ``_rename_rg_shared_columns``), меняется только источник модели.
В Airflow — опциональная таска ``parity_check`` (ShortCircuit, env
``PARITY_CHECK=1``), см. ``monitoring/dags/querulus_monitoring.py``.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import logging
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent
if (_ROOT.parent / "pipeline" / "settings.py").is_file():
    _PIPELINE = _ROOT.parent / "pipeline"  # monorepo: monitoring/pipeline/
elif (_ROOT / "pipeline" / "settings.py").is_file():
    _PIPELINE = _ROOT / "pipeline"  # скрипт на уровень выше pipeline/
else:
    _PIPELINE = _ROOT  # плоский clone на контуре: pipeline-файлы в корне
if str(_PIPELINE) not in sys.path:
    sys.path.insert(0, str(_PIPELINE))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("parity")

_TOL = 1e-9


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stem", default="", help="stem модели (по умолчанию slot main)")
    p.add_argument("--slot", default="main", help="slot из DEFAULT_DRIFT_MODELS")
    p.add_argument("--pickle", default="", help="явный путь к pickle (override)")
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="обрезать train до N строк после фильтров (0 = все)",
    )
    p.add_argument(
        "--tracks",
        default="clf,rg",
        help="какие треки проверять: clf,rg|clf|rg",
    )
    return p.parse_args(argv)


def _pick_model(models: tuple[dict, ...], args: argparse.Namespace) -> dict:
    if args.stem:
        for m in models:
            if m.get("stem") == args.stem:
                return m
        raise SystemExit(f"stem={args.stem} нет в DEFAULT_DRIFT_MODELS")
    for m in models:
        if m.get("slot") == args.slot:
            return m
    raise SystemExit(f"slot={args.slot} нет в DEFAULT_DRIFT_MODELS")


def _raw_config(item: object, label: str) -> dict:
    """model_config из unpickle-результата как обычный dict."""
    cfg = item.get("model_config") if isinstance(item, dict) else getattr(
        item, "model_config", None
    )
    if cfg is None:
        raise SystemExit(
            f"{label}: не извлечён model_config из {type(item).__name__}"
        )
    if hasattr(cfg, "model_dump"):
        cfg = cfg.model_dump(mode="python")
    if not isinstance(cfg, dict):
        raise SystemExit(f"{label}: model_config не dict ({type(cfg).__name__})")
    return copy.deepcopy(cfg)


def _upper_replace_keys(cfg: dict) -> dict:
    """Повтор ``_normalize_categorical_replace_keys`` на уровне dict.

    prepare() апперкейсит значения, поэтому ключи ``replace`` должны быть
    UPPER — иначе категориальный PSI маскируется (см. datadrift.py).
    """
    for feat in cfg.get("features") or []:
        replace = feat.get("replace")
        if isinstance(replace, dict):
            feat["replace"] = {
                k.upper() if isinstance(k, str) else k: v
                for k, v in replace.items()
            }
    return cfg


def _library_handles() -> list[tuple[str, object, type, str]]:
    """[(lib, prepare_dataset, ModelConfig, version)] — настоящий mldataworker."""
    try:
        import mldataworker
        import outboxml
    except ImportError as exc:
        raise SystemExit(
            f"импорт mldataworker/outboxml: {exc}. Нужен venv контура "
            "(make venv ставит оба пакета)"
        ) from exc
    if str(getattr(mldataworker, "__name__", "")) != "mldataworker":
        raise SystemExit(
            f"mldataworker подменён пакетом {mldataworker.__name__!r}"
        )
    handles = []
    for name, mod in (("mldataworker", mldataworker), ("outboxml", outboxml)):
        prep_mod = importlib.import_module(f"{name}.core.data_prepare")
        cfg_mod = importlib.import_module(f"{name}.core.pydantic_models")
        logger.info(
            "%s || version=%s || prepare=%s",
            name,
            getattr(mod, "__version__", "?"),
            prep_mod.__file__,
        )
        handles.append(
            (name, prep_mod.prepare_dataset, cfg_mod.ModelConfig,
             str(getattr(mod, "__version__", "?")))
        )
    return handles


def _prepare(
    lib: str,
    prepare_dataset: object,
    cfg_cls: type,
    cfg: dict,
    data: pd.DataFrame,
    *,
    stem: str,
    stage: str,
) -> pd.DataFrame:
    model_config = cfg_cls.model_validate(copy.deepcopy(cfg))
    out = prepare_dataset(
        group_name=stem,
        data=data.copy(),
        train_ind=None,
        test_ind=None,
        model_config=model_config,
        check_prepared=False,
        calc_corr=False,
        save_data=False,
        log=True,
        raise_on_encoding_error=False,
    ).data
    logger.info(
        "prepare || lib=%s || stage=%s || shape=%s", lib, stage, tuple(out.shape)
    )
    return out


def _as_numeric(s: pd.Series) -> pd.Series | None:
    """Series → float, если все непустые значения конвертируются."""
    num = pd.to_numeric(s, errors="coerce")
    if (num.isna() != s.isna()).any():
        return None
    return num


def _compare(a: pd.DataFrame, b: pd.DataFrame, label: str) -> bool:
    print(f"\n=== {label}: mldataworker (A) vs outboxml (B) ===")
    print(f"shape A={tuple(a.shape)}  B={tuple(b.shape)}")
    same_shape = a.shape == b.shape
    n = min(len(a), len(b))
    aa = a.iloc[:n].reset_index(drop=True)
    bb = b.iloc[:n].reset_index(drop=True)

    only_a = [c for c in aa.columns if c not in bb.columns]
    only_b = [c for c in bb.columns if c not in aa.columns]
    common = [c for c in aa.columns if c in bb.columns]
    order_equal = list(aa.columns) == list(bb.columns)
    print(f"columns: A={len(aa.columns)}  B={len(bb.columns)}  "
          f"common={len(common)}  order={'equal' if order_equal else 'DIFFERS'}")
    if only_a:
        print(f"  only in A ({len(only_a)}): {only_a[:15]}")
    if only_b:
        print(f"  only in B ({len(only_b)}): {only_b[:15]}")
    print(f"rows compared: {n}")

    rows: list[tuple[str, int, float, int, str]] = []
    dtype_diffs: list[str] = []
    for col in common:
        x, y = aa[col], bb[col]
        dtypes = f"{x.dtype} vs {y.dtype}"
        if str(x.dtype) != str(y.dtype):
            dtype_diffs.append(f"{col}: {dtypes}")
        xn, yn = _as_numeric(x), _as_numeric(y)
        if xn is not None and yn is not None:
            nan_mismatch = int((x.isna() != y.isna()).sum())
            diff = (xn - yn).abs()
            n_diff = int((diff > _TOL).sum())
            max_diff = float(diff.max()) if diff.notna().any() else 0.0
            kind = "num"
        else:
            nan_mismatch = int((x.isna() != y.isna()).sum())
            xs = x.astype("string").fillna("<NA>")
            ys = y.astype("string").fillna("<NA>")
            n_diff = int((xs != ys).sum())
            max_diff = float("nan")
            kind = "str"
        if n_diff or nan_mismatch:
            rows.append((col, n_diff, max_diff, nan_mismatch, kind))

    if dtype_diffs:
        print(f"dtype differs ({len(dtype_diffs)} cols), first 10:")
        for line in dtype_diffs[:10]:
            print(f"  {line}")

    if rows:
        rows.sort(key=lambda r: (r[1], r[2] if r[2] == r[2] else 0.0), reverse=True)
        print(f"columns with value diffs: {len(rows)} of {len(common)}")
        print(f"  {'column':<36} {'n_diff':>8} {'max_abs':>14} {'nan_mism':>8}  kind")
        for col, n_diff, max_diff, nan_mismatch, kind in rows[:20]:
            print(f"  {col:<36} {n_diff:>8} {max_diff:>14.6g} "
                  f"{nan_mismatch:>8}  {kind}")
    else:
        print(f"columns with value diffs: 0 of {len(common)}")

    identical = (
        same_shape and not only_a and not only_b and order_equal and not rows
    )
    print(f"verdict: {'IDENTICAL' if identical else 'DIFFERENT'}")
    return identical


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    tracks = tuple(
        t.strip().lower() for t in args.tracks.split(",") if t.strip()
    )
    bad = set(tracks) - {"clf", "rg"}
    if bad:
        raise SystemExit(f"неизвестные треки: {sorted(bad)} (clf, rg)")

    import _bootstrap_path  # noqa: F401 — monorepo + standalone clone

    from pipeline.settings import load_settings
    from pipeline.datadrift import (
        _filter_target_range,
        _rename_rg_shared_columns,
        apply_train_filter,
        load_model_pair,
        load_reference_dataset,
    )

    settings = load_settings()
    entry = _pick_model(settings.drift_models, args)
    stem = str(entry["stem"])
    logger.info("model || slot=%s || stem=%s || hive=%s",
                entry.get("slot"), stem, entry.get("hive"))

    clf, rg = load_model_pair(stem, pickle_override=args.pickle)
    clf_cfg = _upper_replace_keys(_raw_config(clf, "clf"))
    rg_cfg = _upper_replace_keys(_raw_config(rg, "rg"))

    raw = load_reference_dataset(settings, hive_table=str(entry.get("hive", "")))
    logger.info("hive raw || rows=%s || shape=%s", len(raw), tuple(raw.shape))
    train = apply_train_filter(raw, entry.get("train_filter"), stem=stem)
    logger.info("after train_filter || rows=%s || shape=%s",
                len(train), tuple(train.shape))
    if args.limit and len(train) > args.limit:
        n0 = len(train)
        train = train.head(args.limit).copy()
        logger.info("limit || rows %s → %s || shape=%s",
                    n0, len(train), tuple(train.shape))

    handles = _library_handles()

    for lib, prepare_dataset, cfg_cls, _ver in handles:
        frames: dict[str, pd.DataFrame] = {}
        frames["clf"] = _prepare(
            lib, prepare_dataset, cfg_cls, clf_cfg, train,
            stem=stem, stage="train:clf",
        )
        rg_base = train
        if "rg" in tracks:
            target_col = str(rg_cfg.get("column_target") or "TARGET_SEV")
            sev_range = (entry.get("train_filter") or {}).get("sev_target_range")
            rg_base = _filter_target_range(
                train, target_col=target_col, value_range=sev_range, stem=stem,
            )
            if rg_base.empty:
                logger.warning("rg train empty после target-фильтра || col=%s || range=%s",
                               target_col, sev_range or "> 0")
            rg_prep = _prepare(
                lib, prepare_dataset, cfg_cls, rg_cfg, rg_base,
                stem=stem, stage="train:rg",
            )
            frames["rg"] = _rename_rg_shared_columns(frames["clf"].columns, rg_prep)
        if lib == "mldataworker":
            mdw_frames = frames
        else:
            ox_frames = frames

    all_identical = True
    for track in tracks:
        a = mdw_frames[track]
        b = ox_frames[track]
        all_identical &= _compare(a, b, track)

    print("\nИТОГ:", "IDENTICAL — можно переходить на один mldataworker"
          if all_identical else "DIFFERENT — prepare_dataset расходится, "
          "оставляем outboxml для prepare/unpickle")
    return 0 if all_identical else 2


if __name__ == "__main__":
    raise SystemExit(main())
