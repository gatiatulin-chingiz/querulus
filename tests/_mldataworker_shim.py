"""Локальный шим ``mldataworker`` → ``outboxml`` (только тесты).

На контуре стоит настоящий ``mldataworker``; на машине разработчика VSK
PyPI недоступен, поэтому тесты регистрируют модули ``mldataworker.*``
ссылками на уже установленный ``outboxml``. Пайплайн этот шим не использует.
"""
from __future__ import annotations

import importlib
import sys
import types

_SUBMODULES = (
    "core",
    "core.data_prepare",
    "core.enums",
    "core.pydantic_models",
    "datadrift",
    "monitoring_result",
)


def ensure() -> bool:
    """True, если ``mldataworker.*`` резолвится (настоящий пакет или шим)."""
    try:
        from mldataworker.datadrift import DataDrift  # noqa: F401
        return True
    except ImportError:
        pass
    try:
        import outboxml  # noqa: F401
    except ImportError:
        return False
    pkg = types.ModuleType("mldataworker")
    pkg.__path__ = []  # type: ignore[attr-defined] — подмодули = явные алиасы
    sys.modules.setdefault("mldataworker", pkg)
    for name in _SUBMODULES:
        try:
            mod = importlib.import_module(f"outboxml.{name}")
        except ImportError:
            continue
        sys.modules.setdefault(f"mldataworker.{name}", mod)
    return True
