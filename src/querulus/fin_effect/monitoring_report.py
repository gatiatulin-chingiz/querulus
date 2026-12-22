"""Три HTML по финансовому эффекту: план, расчёт, заключение."""

from __future__ import annotations

import base64
import io
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]

from querulus.fin_effect.excel_monitoring import (
    AgreementInstrumentsResult,
    MonitoringEffectResult,
    format_money,
)

PLAN_FILENAME = "fin_effect_plan.html"
REPORT_FILENAME = "fin_effect_report.html"
CONCLUSION_FILENAME = "fin_effect_conclusion.html"
INSTRUMENTS_FILENAME = "fin_effect_agreement_instruments.html"
FORMULA_VERSION = "ITT-U-2026-10-14-v20-observed-psr"


def report_export_stamp(
    when: datetime | pd.Timestamp | str | None = None,
) -> str:
    """Метка выгрузки для папки прогона: YYYY-MM-DD_HHMM."""
    ts = pd.Timestamp(when) if when is not None else pd.Timestamp.now()
    return ts.strftime("%Y-%m-%d_%H%M")


def export_run_dir(
    data_dir: str | Path,
    stamp: str | None = None,
) -> Path:
    """Папка прогона: ``data_dir/<stamp>/`` (создать при необходимости)."""
    export_stamp = stamp or report_export_stamp()
    path = Path(data_dir) / export_stamp
    path.mkdir(parents=True, exist_ok=True)
    return path


def dated_artifact_names(stamp: str | None = None) -> dict[str, str]:
    """Имена артефактов одного прогона внутри ``data/<stamp>/``.

    Общие файлы (snapshots, weekly HTML) лежат в корне ``data/``
    и сюда не входят.
    Аргумент ``stamp`` сохранён для совместимости и на имена не влияет.
    """
    _ = stamp
    return {
        "plan": PLAN_FILENAME,
        "report": REPORT_FILENAME,
        "conclusion": CONCLUSION_FILENAME,
        "audit": "fin_effect_audit.xlsx",
        "error": "fin_effect_error.html",
    }


_CSS = """
:root {
  --bg:#f5f3ee; --surface:#fff; --ink:#1d2526; --muted:#5f696a;
  --line:#d9d4c9; --accent:#075f66; --soft:#e7f3f4; --warn:#fff4da;
  --model:#0b5f66; --control:#6b5b4b; --save:#2f6b3a;
}
* { box-sizing:border-box; }
body {
  margin:0; color:var(--ink); background:var(--bg);
  font:15px/1.48 "Segoe UI", Arial, sans-serif;
}
.page { max-width:1240px; margin:auto; padding:1.2rem 1rem 2.5rem; }
h1 { color:var(--accent); margin:0 0 .25rem; font-size:1.55rem; }
h2 { color:var(--accent); margin:1.4rem 0 .45rem; font-size:1.18rem; }
h3 { color:#244f53; margin:1rem 0 .35rem; font-size:1rem; }
p { margin:.35rem 0; }
.sub,.muted { color:var(--muted); }
.card {
  background:var(--surface); border:1px solid var(--line);
  border-radius:9px; padding:.85rem 1rem; margin:.45rem 0;
}
.grid {
  display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr));
  gap:.5rem; margin:.55rem 0;
}
.charts {
  display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr));
  gap:.75rem; margin:.55rem 0;
}
.chart {
  background:#fff; border:1px solid var(--line); border-radius:8px;
  padding:.55rem .65rem;
}
.chart img { width:100%; height:auto; display:block; }
.chart .cap { color:var(--muted); font-size:.8rem; margin-top:.35rem; }
.stat { background:#fbfbf9; border:1px solid var(--line); padding:.6rem; border-radius:7px; }
.stat span { display:block; color:var(--muted); font-size:.78rem; }
.stat b { font-size:1.05rem; font-variant-numeric:tabular-nums; }
.stat small { display:block; color:var(--muted); margin-top:.2rem; }
.formula {
  background:linear-gradient(135deg,var(--soft),#f7fbfb);
  border:1px solid #c7dfe1; border-left:4px solid var(--accent);
  border-radius:0 8px 8px 0; padding:.7rem .85rem; margin:.5rem 0;
  overflow-x:auto;
}
.formula b { color:var(--accent); }
.eq { font:1.02rem/1.65 Cambria, "Times New Roman", serif; white-space:nowrap; }
.eq-hint {
  color:var(--muted); font-size:.82rem; line-height:1.4;
  margin:.05rem 0 .55rem .1rem; white-space:normal;
}
.formula .symbols {
  margin:.45rem 0 0; padding:.4rem 0 0; border-top:1px solid #d4e6e7;
  color:var(--muted); font-size:.82rem; line-height:1.4;
}
.formula .symbols ul { margin:.2rem 0 .1rem 1.1rem; }
.formula .symbols li { margin:.1rem 0; }
.note { color:var(--muted); border-top:1px solid #d4e6e7; margin-top:.35rem; padding-top:.35rem; }
.warning {
  background:var(--warn); border:1px solid #e5c66e; border-left:4px solid #9b7100;
  border-radius:0 8px 8px 0; padding:.65rem .8rem; margin:.4rem 0;
}
.scroll { overflow-x:auto; }
table { width:100%; border-collapse:collapse; font-size:.82rem; background:#fff; }
th,td { border:1px solid var(--line); padding:.35rem .45rem; text-align:left; vertical-align:top; }
th { background:var(--soft); color:var(--accent); position:sticky; top:0; }
code { background:#efede7; padding:.05rem .2rem; border-radius:3px; font-family:Consolas,monospace; }
ul,ol { margin:.3rem 0 .3rem 1.25rem; padding:0; }
li { margin:.18rem 0; }
.good { color:#20612d; } .bad { color:#8a2d21; }
.flow {
  display:grid; gap:.55rem;
  grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  margin:.6rem 0;
}
.flow-step {
  background:#fff; border:1px solid var(--line); border-top:4px solid var(--accent);
  border-radius:8px; padding:.65rem .7rem; min-height:7.2rem;
}
.flow-step .num {
  color:var(--accent); font-size:.72rem; font-weight:700; letter-spacing:.04em;
  text-transform:uppercase;
}
.flow-step h4 { margin:.15rem 0 .25rem; font-size:.95rem; }
.flow-step p { margin:0; color:var(--muted); font-size:.84rem; }
.compare {
  display:grid; grid-template-columns:1fr auto 1fr; gap:.7rem; align-items:stretch;
  margin:.7rem 0;
}
.compare .box {
  border:1px solid var(--line); border-radius:8px; padding:.7rem .8rem; background:#fff;
}
.compare .box.model { border-top:4px solid var(--model); }
.compare .box.control { border-top:4px solid var(--control); }
.compare .mid {
  display:flex; align-items:center; justify-content:center;
  font-weight:700; color:var(--save); min-width:3rem;
}
.nav { display:flex; flex-wrap:wrap; gap:.45rem; margin:.5rem 0 1rem; }
.nav a {
  text-decoration:none; color:var(--accent); border:1px solid #b7d4d7;
  background:var(--soft); border-radius:999px; padding:.25rem .7rem; font-size:.86rem;
}
.legend {
  background:#fbfbf9; border:1px solid var(--line); border-radius:7px;
  padding:.55rem .7rem; margin:.35rem 0 .7rem; font-size:.84rem;
}
.legend h4 { margin:0 0 .3rem; color:#244f53; font-size:.9rem; }
.legend ul { margin:.15rem 0 .15rem 1.1rem; }
.legend li { margin:.12rem 0; color:var(--muted); }
.legend code { font-size:.82rem; }
.scenario-stack { display:grid; gap:.75rem; margin:.55rem 0; }
.scenario-card {
  background:#fbfbf9; border:1px solid var(--line); border-radius:9px;
  padding:.7rem .85rem; border-top:3px solid var(--accent);
}
.scenario-card.alt { border-top-color:#9b7100; }
.scenario-card h4 { margin:0 0 .35rem; color:#244f53; font-size:.98rem; }
.scenario-card .why { color:var(--muted); font-size:.86rem; margin:0 0 .5rem; }
.scenario-card table.kv { margin:.2rem 0; }
.scenario-card .diff-note {
  background:#fff8e6; border:1px solid #e5c66e; border-left:3px solid #9b7100;
  border-radius:0 6px 6px 0; padding:.45rem .6rem; margin:.45rem 0 0; font-size:.86rem;
}
mark.mark-new,
.mark-new {
  background: #fff3bf;
  box-shadow: inset 0 0 0 2px #e6b800;
  border-radius: 4px;
}
.fx-tree { margin:.4rem 0; }
.fx-node {
  border:1px solid var(--line); border-radius:8px; background:#fff;
  padding:.65rem .75rem; margin:.45rem 0;
}
.fx-node.main {
  border-left:4px solid var(--accent);
  background:linear-gradient(180deg,#f7fbfb 0%,#fff 48%);
}
.fx-node.sub {
  border-left:3px solid #9bb9bc;
  background:#fbfbf9;
}
.fx-head {
  display:flex; flex-wrap:wrap; align-items:baseline; gap:.45rem;
  margin:0 0 .35rem; font-weight:600; color:#244f53;
}
.fx-tag {
  display:inline-block; font-size:.68rem; font-weight:700;
  letter-spacing:.03em; text-transform:uppercase;
  border-radius:999px; padding:.12rem .45rem;
}
.fx-tag.main {
  color:#fff; background:var(--accent);
}
.fx-tag.sub {
  color:#35565a; background:#e7f0f1; border:1px solid #c7d9db;
}
.fx-need {
  margin:.45rem 0 .2rem; color:var(--muted); font-size:.86rem;
}
.fx-kids {
  margin:.35rem 0 0 .35rem; padding-left:.55rem;
  border-left:2px dashed #c9d8d9;
}
.kv { width:100%; border-collapse:collapse; margin:.35rem 0 .7rem; font-size:.92rem; }
.kv th, .kv td { border:none; border-bottom:1px solid var(--line); padding:.4rem .35rem; vertical-align:top; }
.kv th { width:34%; color:var(--accent); background:transparent; font-weight:600; position:static; }
.kv td { color:var(--ink); }
.million { font-size:1.35rem; font-weight:700; color:var(--save); }
@media (max-width:820px) {
  .compare { grid-template-columns:1fr; }
  .compare .mid { min-height:auto; }
  .eq { white-space:normal; }
  .kv th { width:40%; }
}
"""  # noqa: E501


def _fmt_number(value: Any) -> str:
    """Число без научной нотации."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    ):
        return f"{int(value):,}".replace(",", " ")
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if abs(number) >= 1 or number == 0:
            return f"{number:,.2f}".replace(",", " ")
        return f"{number:.8f}".rstrip("0").rstrip(".").replace(",", " ")
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def _fig_to_img(fig: Any, *, alt: str, caption: str = "") -> str:
    buffer = io.BytesIO()
    fig.savefig(
        buffer, format="png", dpi=120, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    cap = f'<div class="cap">{escape(caption)}</div>' if caption else ""
    return (
        f'<div class="chart"><img alt="{escape(alt)}" '
        f'src="data:image/png;base64,{encoded}"/>{cap}</div>'
    )


def _style_axes(ax: Any) -> None:
    ax.set_facecolor("#fbfbf9")
    ax.grid(True, axis="y", color="#d9d4c9", linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#5f696a", labelsize=8)


def _chart_bootstrap_hist(
    samples: pd.DataFrame,
    effects: pd.DataFrame,
    *,
    title: str,
) -> str:
    if samples is None or samples.empty:
        return ""
    horizons = [
        h for h in ("ult",) if h in set(samples["horizon"].astype(str))
    ]
    if not horizons:
        return ""
    effect_idx = effects.set_index("horizon") if not effects.empty else None
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(5.2 * len(horizons), 3.4)
    )
    if len(horizons) == 1:
        axes = [axes]
    for ax, horizon in zip(axes, horizons):
        part = samples.loc[
            samples["horizon"].astype(str).eq(horizon), "effect_per_case"
        ]
        values = (
            pd.to_numeric(part, errors="coerce").dropna().to_numpy(dtype=float)
        )
        if values.size == 0:
            ax.set_visible(False)
            continue
        ax.hist(
            values,
            bins=min(40, max(10, values.size // 20)),
            color="#075f66",
            alpha=0.72,
            edgecolor="white",
            linewidth=0.4,
        )
        ax.axvline(
            0.0, color="#8a2d21", linestyle="--", linewidth=1.2, label="0"
        )
        if effect_idx is not None and horizon in effect_idx.index:
            point = float(effect_idx.loc[horizon, "effect_per_case"])
            low = float(effect_idx.loc[horizon, "ci_low"])
            high = float(effect_idx.loc[horizon, "ci_high"])
            ax.axvline(point, color="#2f6b3a", linewidth=1.6, label="point")
            if pd.notna(low):
                ax.axvline(
                    low,
                    color="#6b5b4b",
                    linestyle=":",
                    linewidth=1.2,
                    label="CI",
                )
            if pd.notna(high):
                ax.axvline(high, color="#6b5b4b", linestyle=":", linewidth=1.2)
        ax.set_title(f"Y{horizon}", color="#075f66", fontsize=10)
        ax.set_xlabel("effect_per_case, ₽")
        ax.set_ylabel("число bootstrap")
        _style_axes(ax)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(title, color="#075f66", fontsize=11, y=1.02)
    fig.tight_layout()
    return _fig_to_img(
        fig,
        alt=title,
        caption="Гистограмма bootstrap effect_per_case; пунктир — 0, "
        "зелёная линия — точечная оценка, коричневые — границы 95% CI.",
    )


def _chart_filial_effects(filial_effects: pd.DataFrame) -> str:
    if filial_effects is None or filial_effects.empty:
        return ""
    part = filial_effects.loc[
        filial_effects["horizon"].astype(str).eq("ult")
    ].copy()
    if part.empty:
        return ""
    part = part.sort_values("effect_control_minus_model")
    fig, ax = plt.subplots(figsize=(7.2, max(3.2, 0.32 * len(part) + 1.2)))
    colors = [
        "#2f6b3a" if float(v) >= 0 else "#8a2d21"
        for v in part["effect_control_minus_model"]
    ]
    ax.barh(
        part["filial"].astype(str),
        part["effect_control_minus_model"].astype(float),
        color=colors,
        alpha=0.85,
    )
    ax.axvline(0.0, color="#5f696a", linewidth=1.0)
    horizon = str(part["horizon"].iloc[0])
    ax.set_title(f"ITT по филиалам, Y{horizon}", color="#075f66", fontsize=11)
    ax.set_xlabel("effect control − model, ₽")
    _style_axes(ax)
    fig.tight_layout()
    return _fig_to_img(
        fig,
        alt="ITT по филиалам",
        caption=(
            "Зелёный — экономия (control дороже model), "
            "красный — model дороже."
        ),
    )


def _chart_path_shares(path_shares: pd.DataFrame) -> str:
    if path_shares is None or path_shares.empty:
        return ""
    metrics = [
        ("agreement_share", "Соглашения"),
        ("pretension_share", "Претензии"),
        ("fu_incident_share", "ФУ"),
        ("court_incident_share", "Суд"),
    ]
    base = path_shares.loc[
        path_shares["segment"].astype(str).isin(["control", "model"])
    ].copy()
    if base.empty:
        return ""
    labels = [label for _, label in metrics]
    control_vals = []
    model_vals = []
    for col, _ in metrics:
        control_vals.append(
            float(
                pd.to_numeric(
                    base.loc[base["segment"].eq("control"), col],
                    errors="coerce",
                ).iloc[0]
            )
            if base["segment"].eq("control").any() and col in base.columns
            else 0.0
        )
        model_vals.append(
            float(
                pd.to_numeric(
                    base.loc[base["segment"].eq("model"), col], errors="coerce"
                ).iloc[0]
            )
            if base["segment"].eq("model").any() and col in base.columns
            else 0.0
        )
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(
        x - width / 2, control_vals, width, label="control", color="#6b5b4b"
    )
    ax.bar(x + width / 2, model_vals, width, label="model", color="#0b5f66")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("%")
    ax.set_title("Доли путей: control vs model", color="#075f66", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style_axes(ax)
    fig.tight_layout()
    return _fig_to_img(
        fig,
        alt="Доли путей",
        caption="Доли соглашений / претензий / ФУ / суда в ITT-выборке.",
    )


def _chart_group_means(group_summary: pd.DataFrame) -> str:
    if group_summary is None or group_summary.empty:
        return ""
    horizons = [
        h for h in ("ult",) if h in set(group_summary["horizon"].astype(str))
    ]
    if not horizons:
        return ""
    control = []
    model = []
    for horizon in horizons:
        part = group_summary.loc[
            group_summary["horizon"].astype(str).eq(horizon)
        ]
        control.append(
            float(part.loc[part["group"].eq("control"), "mean_cost"].iloc[0])
            if part["group"].eq("control").any()
            else np.nan
        )
        model.append(
            float(part.loc[part["group"].eq("model"), "mean_cost"].iloc[0])
            if part["group"].eq("model").any()
            else np.nan
        )
    x = np.arange(len(horizons))
    width = 0.36
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.bar(x - width / 2, control, width, label="control", color="#6b5b4b")
    ax.bar(x + width / 2, model, width, label="model", color="#0b5f66")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Y{h}" for h in horizons])
    ax.set_ylabel("mean cost, ₽")
    ax.set_title(
        "Средний расход control / model", color="#075f66", fontsize=11
    )
    ax.legend(frameon=False, fontsize=8)
    _style_axes(ax)
    fig.tight_layout()
    return _fig_to_img(
        fig,
        alt="Средний расход",
        caption="Сравнение среднего YH: сначала control, затем model.",
    )


def _chart_annual_ci(annual_summary: pd.DataFrame) -> str:
    if annual_summary is None or annual_summary.empty:
        return ""
    part = annual_summary.loc[annual_summary["horizon"].astype(str).eq("ult")]
    if part.empty:
        part = annual_summary.iloc[[0]]
    row = part.iloc[0]
    point = float(row["annual_network_full"])
    low = float(row.get("annual_network_full_ci_low", np.nan))
    high = float(row.get("annual_network_full_ci_high", np.nan))
    fig, ax = plt.subplots(figsize=(5.8, 2.8))
    if pd.notna(low) and pd.notna(high):
        ax.errorbar(
            [point],
            [0],
            xerr=[[max(0.0, point - low)], [max(0.0, high - point)]],
            fmt="o",
            color="#075f66",
            ecolor="#6b5b4b",
            elinewidth=2,
            capsize=6,
            markersize=8,
        )
    else:
        ax.plot([point], [0], "o", color="#075f66", markersize=8)
    ax.axvline(0.0, color="#8a2d21", linestyle="--", linewidth=1.1)
    ax.set_yticks([])
    ax.set_xlabel("₽ / год")
    ax.set_title(
        f"Годовой эффект сети, Y{row['horizon']}",
        color="#075f66",
        fontsize=11,
    )
    _style_axes(ax)
    fig.tight_layout()
    return _fig_to_img(
        fig,
        alt="Годовой эффект сети",
        caption=(
            "Точка — annual_network_full; усы — 95% CI "
            "(линейный перенос с /убыток)."
        ),
    )


def _chart_feature_distributions(frame: pd.DataFrame) -> str:
    """Гистограммы control vs model по ключевым полям финэффекта."""

    if frame is None or frame.empty or "_group" not in frame.columns:
        return ""

    remaining_col = (
        "_remaining_nominal"
        if "_remaining_nominal" in frame.columns
        else "_remaining_nominal_100"
        if "_remaining_nominal_100" in frame.columns
        else None
    )
    yult_col = (
        "Yult"
        if "Yult" in frame.columns
        else ("Yult_100" if "Yult_100" in frame.columns else None)
    )
    specs: list[tuple[str, str, bool]] = [
        ("_paid_to_date", "СуммаПлатежа", False),
        ("_od", "OD (заявлено)", False),
        ("_model_payout_amount", "Иные затраты", True),
        ("_observed_psr", "observed PSR", True),
        ("_expected_open_psr", "expected open PSR", False),
        ("_age_days", "age, дни", False),
    ]
    if remaining_col:
        specs.append((remaining_col, "remaining (NPV-хвост)", True))
    if yult_col:
        specs.append((yult_col, "Yult", False))

    control = frame.loc[frame["_group"].eq("control")]
    model = frame.loc[frame["_group"].eq("model")]
    n_plots = len(specs)
    ncols = 3
    nrows = int(np.ceil(n_plots / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.1 * nrows), squeeze=False
    )
    for idx, (column, title, positive_only) in enumerate(specs):
        ax = axes[idx // ncols][idx % ncols]
        if column not in frame.columns:
            ax.set_visible(False)
            continue
        c_vals = pd.to_numeric(control[column], errors="coerce").dropna()
        m_vals = pd.to_numeric(model[column], errors="coerce").dropna()
        if positive_only:
            c_vals = c_vals.loc[c_vals.gt(0)]
            m_vals = m_vals.loc[m_vals.gt(0)]
        if c_vals.empty and m_vals.empty:
            ax.text(
                0.5,
                0.5,
                "нет данных",
                ha="center",
                va="center",
                color="#5f696a",
            )
            ax.set_axis_off()
            continue
        combined = pd.concat([c_vals, m_vals], ignore_index=True)
        low = float(combined.quantile(0.01))
        high = float(combined.quantile(0.99))
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            low = float(combined.min())
            high = float(combined.max())
        if low >= high:
            high = low + 1.0
        bins = np.linspace(low, high, 28)
        if not c_vals.empty:
            ax.hist(
                c_vals.clip(low, high),
                bins=bins,
                alpha=0.55,
                color="#6b5b4b",
                label="control",
                density=True,
            )
        if not m_vals.empty:
            ax.hist(
                m_vals.clip(low, high),
                bins=bins,
                alpha=0.55,
                color="#0b5f66",
                label="model",
                density=True,
            )
        ax.set_title(title, color="#075f66", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
        _style_axes(ax)
    for idx in range(n_plots, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)
    fig.suptitle(
        "Распределения control vs model (плотность; хвосты 1–99%)",
        color="#075f66",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    return _fig_to_img(
        fig,
        alt="Распределения признаков",
        caption=(
            "Гистограммы плотности: control (коричневый) и model (бирюзовый). "
            "Для Иные затраты / observed PSR / remaining — "
            "только значения > 0."
        ),
    )


def _charts_section(result: MonitoringEffectResult) -> str:
    if matplotlib is None or plt is None:
        return (
            "<p class='muted'>Графики пропущены: "
            "пакет <code>matplotlib</code> "
            "не установлен в окружении.</p>"
        )
    try:
        blocks = [
            _chart_bootstrap_hist(
                result.bootstrap_samples,
                result.effect_summary,
                title="Распределение bootstrap ITT",
            ),
            _chart_bootstrap_hist(
                result.bootstrap_compliance_samples,
                result.compliance_b,
                title="Распределение bootstrap: 100% compliance",
            ),
            _chart_filial_effects(result.filial_effects),
            _chart_path_shares(result.path_shares),
            _chart_group_means(result.group_summary),
            _chart_annual_ci(result.annual_summary),
        ]
    except Exception as exc:  # noqa: BLE001
        return (
            f"<p class='muted'>Графики не построены: "
            f"{escape(type(exc).__name__)}: {escape(str(exc))}</p>"
        )
    blocks = [block for block in blocks if block]
    if not blocks:
        return (
            "<p class='muted'>Графики недоступны: "
            "нет данных для отрисовки.</p>"
        )
    return '<div class="charts">' + "".join(blocks) + "</div>"


def _safe_feature_distributions(frame: pd.DataFrame) -> str:
    if matplotlib is None or plt is None:
        return (
            "<p class='muted'>Распределения пропущены: "
            "нет <code>matplotlib</code>.</p>"
        )
    try:
        block = _chart_feature_distributions(frame)
    except Exception as exc:  # noqa: BLE001
        return (
            f"<p class='muted'>Распределения не построены: "
            f"{escape(type(exc).__name__)}: {escape(str(exc))}</p>"
        )
    return block or "<p class='muted'>Нет данных для распределений.</p>"


def _c(title: str, desc: str, formula: str = "") -> tuple[str, str, str]:
    """Краткий заголовок, описание и формула колонки для ``_table``."""
    return (title, desc, formula)


def _parse_col_spec(name: str, spec: Any) -> tuple[str, str, str]:
    """Нормализовать спецификацию колонки → (title, desc, formula).

    - ``str`` → заголовок = код колонки, описание = строка
    - ``(title, desc)`` → без формулы
    - ``(title, desc, formula)`` → полный вариант (также результат ``_c``)
    """
    if isinstance(spec, tuple):
        if len(spec) >= 3:
            return str(spec[0]), str(spec[1]), str(spec[2])
        if len(spec) == 2:
            return str(spec[0]), str(spec[1]), ""
        if len(spec) == 1:
            return str(name), str(spec[0]), ""
    return str(name), str(spec), ""


def _table(
    frame: pd.DataFrame | None,
    *,
    columns: dict[str, Any] | None = None,
    rows: list[str] | None = None,
    formulas: list[str] | None = None,
    notes: list[str] | None = None,
) -> str:
    """Таблица с краткими заголовками + легенда только по реальным колонкам.

    В шапке — короткий ``title`` (или код колонки). Внизу для каждой колонки
    таблицы: ``код`` — описание и формула, если задана.
    Ключи из ``columns``, которых нет в DataFrame, в легенду не попадают.
    Колонки DataFrame без записи в ``columns`` остаются в таблице и в легенде
    помечаются как без описания.
    ``formulas`` / ``notes`` — общие пояснения ко всей таблице.
    """
    if frame is None or frame.empty:
        return "<p class='muted'>(нет данных)</p>"
    shown = frame.copy()
    for col in shown.columns:
        series = shown[col]

        def _cell(value: Any) -> Any:
            if pd.isna(value):
                return ""
            if isinstance(value, (bool, np.bool_)):
                return "true" if bool(value) else "false"
            if isinstance(
                value, (int, float, np.integer, np.floating)
            ) and not isinstance(value, (bool, np.bool_)):
                return _fmt_number(value)
            return value

        shown[col] = series.map(_cell)

    present = [str(c) for c in shown.columns]
    present_set = set(present)
    specs: dict[str, tuple[str, str, str]] = {}
    if columns:
        for name, spec in columns.items():
            key = str(name)
            if key in present_set:
                specs[key] = _parse_col_spec(key, spec)
    for key in present:
        if key not in specs:
            specs[key] = (key, "(нет описания в легенде)", "")

    ordered = [name for name in (columns or {}) if str(name) in present_set]
    ordered_set = set(ordered)
    rest = [c for c in present if c not in ordered_set]
    display_order = ordered + rest
    shown = shown.loc[:, display_order]
    rename = {name: specs[name][0] for name in display_order}
    shown = shown.rename(columns=rename)

    legend_parts: list[str] = []
    items: list[str] = []
    for name in display_order:
        title, desc, formula = specs[name]
        head = f"<code>{escape(name)}</code>"
        if title and title != name:
            head += f" → <b>{escape(title)}</b>"
        block = f"<li>{head} — {escape(desc)}"
        if formula:
            block += f'<div class="eq">{escape(formula)}</div>'
        block += "</li>"
        items.append(block)
    legend_parts.append(f"<h4>Колонки</h4><ul>{''.join(items)}</ul>")

    html = (
        '<div class="scroll">'
        + shown.to_html(index=False, border=0, escape=True)
        + "</div>"
    )
    if rows:
        row_items = "".join(f"<li>{escape(item)}</li>" for item in rows)
        legend_parts.append(f"<h4>Строки</h4><ul>{row_items}</ul>")
    if formulas:
        eqs = "".join(
            f'<div class="eq">{equation}</div>' for equation in formulas
        )
        legend_parts.append(f"<h4>Как считается</h4>{eqs}")
    if notes:
        note_items = "".join(f"<li>{escape(item)}</li>" for item in notes)
        legend_parts.append(f"<h4>Пояснения</h4><ul>{note_items}</ul>")
    html += '<div class="legend">' + "".join(legend_parts) + "</div>"
    return html


def _formula(
    title: str,
    equations: list[str | tuple[str, str]],
    note: str = "",
    *,
    symbols: list[tuple[str, str]] | None = None,
) -> str:
    """Блок формулы: уравнения с подсказками и словарём символов."""
    parts: list[str] = []
    for item in equations:
        if isinstance(item, tuple):
            equation, hint = item
            parts.append(f'<div class="eq">{equation}</div>')
            if hint:
                parts.append(f'<div class="eq-hint">{hint}</div>')
        else:
            parts.append(f'<div class="eq">{item}</div>')
    body = "".join(parts)
    symbols_html = ""
    if symbols:
        items = "".join(
            f"<li><b>{symbol}</b> — {meaning}</li>"
            for symbol, meaning in symbols
        )
        symbols_html = (
            f'<div class="symbols"><b>Обозначения</b><ul>{items}</ul></div>'
        )
    note_html = f'<div class="note">{note}</div>' if note else ""
    return (
        f'<div class="formula"><b>{title}</b>{body}'
        f"{symbols_html}{note_html}</div>"
    )


def _warnings(items: list[str]) -> str:
    if not items:
        return (
            "<p class='good'>Расчёт завершён "
            "без методологических предупреждений.</p>"
        )
    return "".join(
        f"<div class='warning'>{escape(item)}</div>" for item in items
    )


def _nav(
    active: str,
    *,
    plan_name: str = PLAN_FILENAME,
    report_name: str = REPORT_FILENAME,
    conclusion_name: str = CONCLUSION_FILENAME,
    weekly_name: str = "fin_effect_weekly.html",
) -> str:
    _ = plan_name  # план больше не в наборе артефактов
    items = (
        (report_name, "1. Расчёт"),
        (conclusion_name, "2. Заключение"),
        (weekly_name, "3. Еженедельный"),
    )
    links = []
    for filename, label in items:
        if filename == active:
            links.append(
                f'<a href="{escape(filename)}" style="font-weight:700">'
                f"{escape(label)}</a>"
            )
        else:
            links.append(f'<a href="{escape(filename)}">{escape(label)}</a>')
    return f'<div class="nav">{"".join(links)}</div>'


def _business_schema() -> str:
    return """
  <div class="card">
  <h3>Как читается финансовый эффект</h3>
  <p>Сравниваем два случайных потока убытков внутри филиала:
  <b>model</b> (модель работала) и <b>control</b> (модель не работала).</p>
  <div class="compare">
    <div class="box control">
      <h4>Control</h4>
      <p>Обычный процесс урегулирования <b>без рекомендаций модели</b>,
      с применением действующих бизнес-правил (в т.ч. доплата из лимита
      директора филиала, ЕМР +20% и пр.).       Считаем средний расход на один
      инцидент (см. определение ниже).</p>
      </div>
    <div class="mid">−</div>
    <div class="box model">
      <h4>Model</h4>
      <p>Тот же тип убытков, но с <b>назначением в модель</b>
      (<code>РезультатПроверки ∈ {0,1}</code>). В среднее входят и случаи,
      где рекомендацию не выполнили (ITT).</p>
      </div>
      </div>

  <h3>Средний расход на один инцидент</h3>
  <ul>
    <li><b>Единица</b> — инцидент после схлопывания строк убытка (суммы по
    строкам) и убытков: форма денежная / ремонт / соглашение;
    автотранспорт; пилотные филиалы <b>без</b> Марийского и
    Архангельского. В выборку входят только урегулированные убытки
    (заполнена <code>ДатаУрегулирования</code>). Списанные по форме
    возмещения в схлопывание не входят. Ремонтные убытки — отдельная
    категория: их Разница_СТОА_ЕМР входит в Доплату (как и в Выплату), но не
    в классы инструментов; остаток ПСР для ремонта равен 0.
    Статус убытка — не фильтр: убыток без первичной строки остаётся.</li>
    <li><b>Result</b>: если у части убытков инцидента Result пустой, а у одного
    −100 (или 0/1) — на весь инцидент берём это значение.</li>
    <li><b>paid</b> = сумма <code>СуммаПлатежа</code> по убыткам инцидента
    (касса на дату отчёта).</li>
    <li><b>observed_PSR</b> = Σ выплат по претензии / ФУ / суду по
    <b>всем</b> убыткам инцидента. Входит в расход целиком.</li>
    <li><b>Yult</b> = paid + observed_PSR + NPV(ещё несозревший хвост ПСР по
    ретро; хвост = max(q×expected − observed_PSR, 0)).</li>
  </ul>

  <h3>Формула эффекта</h3>
    <div class="formula">
    <div class="eq">effect = Σ<sub>f</sub> w<sub>f</sub> ·
    (Ȳ<sub>ult</sub>(control, f) − Ȳ<sub>ult</sub>(model, f))</div>
    <div class="eq">w<sub>f</sub> = N<sub>f</sub> / Σ<sub>g</sub> N<sub>g</sub>,
    N<sub>f</sub> = число eligible-инцидентов филиала f (control + model)</div>
    <div class="note">Плюс = control дороже model = экономия.
    Исход — только Yult. Непростая разность глобальных средних: стратификация
    по филиалу сохраняет дизайн рандомизации.</div>
      </div>
  <p><b>Число инцидентов</b> — сумма N<sub>f</sub> по пилотным филиалам
  (в отчёте control / model отдельно). Марийский и Архангельский в ITT не
  входят (там модель ~100%, нет честного control).</p>

  <h3>ITT (intention-to-treat)</h3>
  <p>Главный результат — эффект <b>назначения</b> в model-поток, а не
  «эффект идеального исполнения». В model остаются и complied, и
  not_complied; соглашения / non-compliance строки не выкидывают
  (это post-treatment). Сценарий «если бы всегда исполняли» — отдельно
  (compliance B), это уже не ITT.</p>

  <div class="flow">
    <div class="flow-step">
      <div class="num">Шаг 1</div>
      <h4>Кого сравниваем</h4>
      <p>Model и control в пилотных филиалах. Соглашения и исполнение
      рекомендаций не выкидывают строки из ITT.</p>
      </div>
    <div class="flow-step">
      <div class="num">Шаг 2</div>
      <h4>Что уже заплатили</h4>
      <p><code>paid</code> = <code>СуммаПлатежа</code> по убыткам
      инцидента. Плюс уже выплаченный ПСР (претензия / ФУ / суд по всему
      инциденту).</p>
      </div>
    <div class="flow-step">
      <div class="num">Шаг 3</div>
      <h4>Что ещё может прийти</h4>
      <p>Хвост = ретро (p_U, k_U, m_U, e_U) минус уже выплаченный ПСР.
      После соглашения от ретро берётся 7%, не вместо факта; для ремонта
      остаток равен 0 (суды и ФУ по ремонту не прогнозируются).</p>
      </div>
    <div class="flow-step">
      <div class="num">Шаг 4</div>
      <h4>Исход Yult</h4>
      <p><code>Yult</code> = касса + факт ПСР + NPV оставшегося хвоста.</p>
    </div>
    <div class="flow-step">
      <div class="num">Шаг 5</div>
      <h4>Неопределённость</h4>
      <p>95% CI. Если интервал через 0 — эффект статистически не подтверждён.</p>
      </div>
    <div class="flow-step">
      <div class="num">Шаг 6</div>
      <h4>На год и сеть</h4>
      <p>Эффект/убыток × годовой поток пилота × множитель сети — сценарий.</p>
    </div>
      </div>
    </div>
    """  # noqa: E501


def _plan_glossary() -> str:
    """Словарь терминов в начале plan (по-русски, без full rollout)."""
    return """
  <h2>Словарь: что есть что</h2>
  <div class="card">
    <table class="kv">
      <tr>
        <th>Пилот</th>
        <td>Филиалы, где идёт эксперимент с моделью (примерно 50/50 ручеек и модель).
        Без Марийского и Архангельского — там нет честного ручейка.</td>
      </tr>
      <tr>
        <th>Ручеек</th>
        <td>Control: <code>РезультатПроверки = −100</code>. Обычный процесс без модели.</td>
      </tr>
      <tr>
        <th>Модель</th>
        <td>Поток с назначением в модель: <code>РезультатПроверки ∈ {0,1}</code>.
        В среднее входят и случаи, где рекомендацию не исполнили.</td>
      </tr>
      <tr>
        <th>Инцидент</th>
        <td>Единица расчёта: после удаления дублей убытка и схлопывания убытков
        одного номера инцидента в одну строку.</td>
      </tr>
      <tr>
        <th>Отобранные (eligible)</th>
        <td>Инциденты, которые прошли фильтры и имеют Result ∈ {0,1,−100} —
        входят в сравнение ручеек vs модель.</td>
      </tr>
      <tr>
        <th>Yult</th>
        <td>Касса (<code>СуммаПлатежа</code>) плюс NPV ещё не дозревшего хвоста ПСР
        (lifetime).</td>
      </tr>
      <tr>
        <th>ITT</th>
        <td>Эффект назначения: насколько ручеек в среднем дороже модели
        (со стратификацией по филиалам). Плюс = экономия.</td>
      </tr>
      <tr>
        <th>Окно пилота</th>
        <td>Фактический период наблюдений в текущей выгрузке (не полный год).</td>
      </tr>
      <tr>
        <th>Год на тех же филиалах</th>
        <td>Экстраполяция эффекта пилота на типичный год (сезонная поправка),
        филиалы те же.</td>
      </tr>
      <tr>
        <th>Шарим на все филиалы</th>
        <td>Сценарий: тот же эффект на инцидент переносим на nonpilot через
        множитель сети (объём × относительная тяжесть ПСР).</td>
      </tr>
      <tr>
        <th>~50% потока</th>
        <td>Сохраняем текущую долю model (~ручеек/модель). Масштаб =
        ITT × share_model × N_year (× множитель сети для всей сети).</td>
      </tr>
      <tr>
        <th>100% потока в model</th>
        <td>Все eligible в рукав model (ручейка нет). Не путать с
        «без участия людей» (100% compliance: исполнение Result=1).</td>
      </tr>
      <tr>
        <th>Без участия людей</th>
        <td>Вся сеть, 100% потока в model и всегда исполнять рекомендацию
        (ITT_100). Механический сценарий, не фактический ITT.</td>
      </tr>
      <tr>
        <th>ПСР</th>
        <td>Постстраховые расходы / взыскания (претензии, ФУ, суд): уже выплаченные
        входят в Yult целиком, ещё не случившиеся — в хвосте по ретро.</td>
      </tr>
    </table>
    </div>
    """  # noqa: E501


def _plan_calculation_steps() -> str:
    """Дерево формул: главные сверху, под ними — что нужно посчитать."""
    return f"""
  <h2>Формулы финансового эффекта</h2>
  <div class="card fx-tree">
    <p>Сверху — <b>главные</b> формулы финреза (то, что уходит в заключение).
    Под каждой — блок <b>«чтобы посчитать»</b>: второстепенные формулы,
    и так дальше по вложенности. <b>Ручеек</b> = Result=−100,
    <b>модель</b> = Result∈{{0,1}}.</p>

    <!-- ========== 1. Окно ========== -->
    <div class="fx-node main">
      <div class="fx-head">
        <span class="fx-tag main">главная</span>
        1. Эффект за период работы модели (50/50)
      </div>
      <div class="formula">
        <div class="eq">Финрез₁ = ITT(Yult) × N<sub>model,obs</sub></div>
        <div class="note">N<sub>model,obs</sub> — только инциденты рукава model
        в окне. 95% CI = [ci_low, ci_high] × N<sub>model,obs</sub>.
        Не умножаем на весь N<sub>obs</sub> (ручеек + модель).</div>
      </div>
      <p class="fx-need">Чтобы посчитать Финрез₁:</p>
      <div class="fx-kids">
        {_fx_itt_branch()}
        <div class="fx-node sub">
          <div class="fx-head">
            <span class="fx-tag sub">второстепенная</span>
            N<sub>model,obs</sub> — model в окне
          </div>
          <div class="formula">
            <div class="eq">N<sub>model,obs</sub> = count(eligible ∩ model в окне)</div>
            <div class="eq">N<sub>obs</sub> = N<sub>model,obs</sub> + N<sub>control,obs</sub>
            (нужен для share и N<sub>year</sub>)</div>
          </div>
          <p class="fx-need">Чтобы получить eligible:</p>
          <div class="fx-kids">
            {_fx_eligible_branch()}
          </div>
        </div>
      </div>
    </div>

    <!-- ========== 2. Год, те же филиалы ========== -->
    <div class="fx-node main">
      <div class="fx-head">
        <span class="fx-tag main">главная</span>
        2. Годовой эффект на пилоте 50/50
      </div>
      <div class="formula">
        <div class="eq">Финрез₂ = ITT(365) × N<sub>model,year,cur</sub></div>
        <div class="note">Экстраполяция окна на типичный год при текущей
        доле модели (~50/50). Не измеренный факт.</div>
      </div>
      <p class="fx-need">Чтобы посчитать Финрез₂:</p>
      <div class="fx-kids">
        {_fx_itt_branch(compact=True)}
        <div class="fx-node sub">
          <div class="fx-head">
            <span class="fx-tag sub">второстепенная</span>
            N<sub>model,year,cur</sub>
          </div>
          <div class="formula">
            <div class="eq">N<sub>model,year,cur</sub> =
            share<sub>model</sub> × N<sub>year</sub></div>
            <div class="eq">share<sub>model</sub> =
            N<sub>model,obs</sub> / N<sub>obs</sub></div>
          </div>
          <p class="fx-need">Чтобы посчитать N<sub>year</sub>:</p>
          <div class="fx-kids">
            {_fx_n_year_branch()}
          </div>
        </div>
      </div>
    </div>

    <!-- ========== 3. Все филиалы, доля как сейчас ========== -->
    <div class="fx-node main">
      <div class="fx-head">
        <span class="fx-tag main">главная</span>
        3. Годовой эффект все филиалы (50/50)
      </div>
      <div class="formula">
        <div class="eq">Финрез₃ = Финрез₂ × множитель<sub>сети</sub>
        = ITT × N<sub>model,year,cur</sub> × множитель<sub>сети</sub></div>
        <div class="note">Годовой эффект все филиалы (50/50).
        В отчёте: <code>annual_network_current</code>.</div>
      </div>
      <p class="fx-need">Чтобы посчитать Финрез₃:</p>
      <div class="fx-kids">
        <div class="fx-node sub">
          <div class="fx-head">
            <span class="fx-tag sub">второстепенная</span>
            Финрез₂ — см. пункт 2 выше
          </div>
        </div>
        {_fx_network_multiplier_branch()}
      </div>
    </div>

    <!-- ========== 4. Все филиалы + весь поток ========== -->
    <div class="fx-node main">
      <div class="fx-head">
        <span class="fx-tag main">главная</span>
        4. Годовой эффект все филиалы (100%)
      </div>
      <div class="formula">
        <div class="eq">Финрез₄ = ITT(365) × N<sub>year</sub> ×
        множитель<sub>сети</sub></div>
        <div class="note">= (ITT × N<sub>year</sub>) × множитель<sub>сети</sub>
        — сценарий «вся сеть, все eligible в модель».</div>
      </div>
      <p class="fx-need">Чтобы посчитать Финрез₄:</p>
      <div class="fx-kids">
        {_fx_itt_branch(compact=True)}
        {_fx_n_year_branch()}
        {_fx_network_multiplier_branch()}
      </div>
    </div>

    <div class="fx-node sub">
      <div class="fx-head">
        <span class="fx-tag sub">не финрез</span>
        Доплаты (описание, не входят в Финрез₁…₄)
      </div>
      <p class="muted" style="margin:0">Σ Доплат
      (<code>Иные затраты</code> + <code>Разница_СТОА_ЕМР</code>). Не рекомендация и не ITT.</p>
    </div>
    </div>
    """  # noqa: E501


def _fx_itt_branch(*, compact: bool = False) -> str:
    """Ветка ITT (+ вложенные Y / ретро / группы)."""
    if compact:
        return """
        <div class="fx-node sub">
          <div class="fx-head">
            <span class="fx-tag sub">второстепенная</span>
            ITT(365) — см. развёртку в пункте 1
          </div>
        </div>
"""
    return f"""
        <div class="fx-node sub">
          <div class="fx-head">
            <span class="fx-tag sub">второстепенная</span>
            ITT(H) — эффект на инцидент
          </div>
          <div class="formula">
            <div class="eq">ITT = Σ<sub>f</sub> w<sub>f</sub> · effect<sub>f</sub></div>
            <div class="eq">effect<sub>f</sub> =
            mean(Yult|ручеек,f) − mean(Yult|модель,f)</div>
            <div class="eq">w<sub>f</sub> = N<sub>f</sub> / Σ<sub>g</sub> N<sub>g</sub></div>
            <div class="note">Исход — Yult. Плюс = ручеек дороже модели =
            экономия. 95% CI — квантили bootstrap по пересчёту ITT.</div>
          </div>
          <p class="fx-need">Чтобы посчитать ITT:</p>
          <div class="fx-kids">
            {_fx_y_branch()}
            <div class="fx-node sub">
              <div class="fx-head">
                <span class="fx-tag sub">второстепенная</span>
                Группы: ручеек и модель
              </div>
              <div class="formula">
                <div class="eq">ручеек ⇔ Result = −100</div>
                <div class="eq">модель ⇔ Result ∈ {{0, 1}}</div>
              </div>
    <div class="legend">
                <ul>
                  <li>Соглашение и исполнение рекомендации строки не выкидывают
                  (post-treatment). ITT = эффект назначения.</li>
                </ul>
              </div>
              <p class="fx-need">Чтобы получить Result на инциденте:</p>
              <div class="fx-kids">
                {_fx_eligible_branch()}
              </div>
            </div>
          </div>
    </div>
    """  # noqa: E501


def _fx_y_branch() -> str:
    """Yult и всё, что под ним."""
    return f"""
            <div class="fx-node sub">
              <div class="fx-head">
                <span class="fx-tag sub">второстепенная</span>
                Yult — расход на инцидент
              </div>
              <div class="formula">
                <div class="eq">paid<sub>i</sub> = Σ СуммаПлатежа по убыткам
                инцидента i</div>
                <div class="eq">Yult<sub>i</sub> = paid<sub>i</sub> +
                observed_PSR<sub>i</sub> +
                remaining<sub>i</sub> / (1+r)<sup>midpoint<sub>i</sub>/365</sup></div>
              </div>
              <p class="fx-need">Чтобы посчитать Yult:</p>
              <div class="fx-kids">
                <div class="fx-node sub">
                  <div class="fx-head">
                    <span class="fx-tag sub">второстепенная</span>
                    remaining — NPV-хвост ПСР
                  </div>
                  <div class="formula">
                    <div class="eq">remaining<sub>i</sub> =
                    max(q<sub>i</sub>×expected_open<sub>i</sub> −
                    observed_PSR<sub>i</sub>, 0)</div>
                    <div class="eq">expected_open<sub>i</sub> =
                    p<sub>U</sub> × (ultimate_base<sub>i</sub> + e<sub>U</sub>)</div>
                    <div class="eq">ultimate_base<sub>i</sub> =
                    OD<sub>i</sub>×k<sub>U</sub> если OD&gt;0, иначе m<sub>U</sub></div>
                    <div class="eq">q<sub>i</sub> = 0.07 при соглашении, иначе 1
                    (режет только ещё не выплаченный хвост)</div>
                    <div class="eq">age<sub>i</sub> = t_calc − t0<sub>i</sub> (дни)</div>
                    <div class="eq">midpoint<sub>i</sub> =
                    max(1095 − age<sub>i</sub>, 0) / 2</div>
                  </div>
                  <div class="legend">
                    <ul>
                      <li><code>observed_PSR</code> — Σ претензия+ФУ+суд по всем убыткам
                      инцидента; входит в Yult и вычитается из хвоста.</li>
                      <li><code>r</code> — ставка дисконта (обычно 12%); деление —
                      обычный NPV, не «обратная ставка».</li>
                    </ul>
                  </div>
                  <p class="fx-need">Чтобы посчитать p<sub>U</sub>, k<sub>U</sub>,
                  m<sub>U</sub>, e<sub>U</sub>:</p>
                  <div class="fx-kids">
                    {_fx_retro_branch()}
                  </div>
                </div>
              </div>
  </div>
"""  # noqa: E501


def _fx_retro_branch() -> str:
    return """
                    <div class="fx-node sub">
                      <div class="fx-head">
                        <span class="fx-tag sub">второстепенная</span>
                        Ретро-коэффициенты ПСР (пилот)
                      </div>
                      <div class="formula">
                        <div class="eq">p<sub>U</sub> = доля строк с ПСР &gt; 0</div>
                        <div class="eq">k<sub>U</sub> = Σ ПСР / Σ OD
                        на делах с ПСР и OD &gt; 0</div>
                        <div class="eq">m<sub>U</sub> = mean(ПСР | ПСР &gt; 0)</div>
                        <div class="eq">e<sub>U</sub> =
                        p(FU|PSR)×100 000 + p(court|PSR)×15 000</div>
                      </div>
                      <div class="legend">
                        <ul>
                          <li>Один пакет на весь пилот, не пофилиально.</li>
                          <li>Источник — зрелый ретро-кадр (не текущее окно пилота).</li>
                        </ul>
                      </div>
                    </div>
"""  # noqa: E501


def _fx_eligible_branch() -> str:
    return """
                <div class="fx-node sub">
                  <div class="fx-head">
                    <span class="fx-tag sub">второстепенная</span>
                    Eligible и схлоп на инцидент
      </div>
                  <div class="formula">
                    <div class="eq">eligible = фильтры ∧ Result ∈ {0, 1, −100}</div>
      </div>
                  <div class="legend">
                    <ul>
                      <li>Фильтры: пилот без Марийского/Архангельского;
                      форма денежная / ремонт / соглашение;
                      автотранспорт; списание за непредоставление ТС = 0.</li>
                      <li>Строки одного убытка: обычные денежные суммы —
                      только по строкам со статусом «Первичный»; ПСР
                      (претензия / ФУ / суд) — по всем строкам; атрибуты —
                      keep first; статус — «Первичный», если он есть
                      (убыток без первичной строки не исключается).</li>
                      <li>Схлоп на инцидент: обычные суммы — только
                      «Первичный», ПСР — по всем статусам, флаги — max.
                      Result, дата/флаг вызова и рекомендованная сумма —
                      из первого вызванного убытка по дате заявления
                      (без размазывания Null и моды).</li>
                      <li>Списанные по форме возмещения в схлоп не входят.</li>
                    </ul>
      </div>
      </div>
"""  # noqa: E501


def _fx_n_year_branch() -> str:
    return """
            <div class="fx-node sub">
              <div class="fx-head">
                <span class="fx-tag sub">второстепенная</span>
                N<sub>year</sub> — годовой поток eligible пилота
      </div>
              <div class="formula">
                <div class="eq">N<sub>year</sub> =
                N<sub>obs</sub> / seasonal_exposure</div>
                <div class="eq">seasonal_exposure =
                Σ<sub>m</sub> coverage<sub>m</sub> × s<sub>m,P</sub></div>
      </div>
              <div class="legend">
                <ul>
                  <li><code>s<sub>m,P</sub></code> — средняя за годы доля
                  месяца m в годовом потоке пилота (ретро).</li>
                  <li><code>coverage<sub>m</sub></code> — доля месяца m,
                  покрытая окном наблюдений.</li>
                </ul>
      </div>
    </div>
"""


def _fx_network_multiplier_branch() -> str:
    return """
        <div class="fx-node sub">
          <div class="fx-head">
            <span class="fx-tag sub">второстепенная</span>
            множитель<sub>сети</sub>
      </div>
          <div class="formula">
            <div class="eq">множитель<sub>сети</sub> =
            1 + (объём<sub>NP</sub>/объём<sub>P</sub>) ×
            (mean ПСР<sub>NP</sub> / mean ПСР<sub>P</sub>)</div>
          </div>
          <div class="legend">
            <ul>
              <li>NP = nonpilot, P = pilot (ретро, не окно пилота).</li>
              <li>Учитывает и объём потока, и относительную тяжесть ПСР.</li>
            </ul>
      </div>
    </div>
"""


def _annual_scenarios_section(result: MonitoringEffectResult) -> str:
    """Сценарии годового эффекта — отдельные таблицы друг под другом."""
    annual = getattr(result, "annual_summary", None)
    if annual is None or getattr(annual, "empty", True):
        return "<p class='muted'>Нет данных для годовых сценариев.</p>"
    row = annual.loc[annual["horizon"].astype(str).eq("ult")]
    if row.empty:
        row = annual.iloc[[0]]
    r = row.iloc[0]

    def g(key: str) -> Any:
        return r[key] if key in r.index else np.nan

    itt = float(g("effect_per_case"))
    itt100 = float(g("effect_100_compliance"))
    net = float(g("annual_network_full"))
    net100 = float(g("annual_network_full_compliance"))
    delta_case = itt100 - itt
    delta_year = net100 - net

    why_lower = ""
    if np.isfinite(delta_case) and delta_case < 0:
        why_lower = (
            f"<div class='diff-note'><b>Почему «Годовой эффект "
            f"без участия людей» ниже "
            f"«Годовой эффект все филиалы (100%)»:</b> "
            f"масштаб один и тот же (N_year × множитель сети), "
            f"меняется только "
            f"эффект на кейс. ITT_100 = {format_money(itt100)} ₽ vs ITT = "
            f"{format_money(itt)} ₽ (Δ {format_money(delta_case)} ₽/кейс). "
            f"В сценарии 100% исполнения «доначисляем» "
            f"рекомендованные доплаты "
            f"и жёстче режем хвост ПСР — "
            f"если доплаты дороже выигрыша по хвосту, "
            f"годовой эффект падает "
            f"(Δ года сети {format_money(delta_year)} ₽).</div>"
        )
    elif np.isfinite(delta_case) and delta_case > 0:
        why_lower = (
            f"<div class='diff-note'><b>Почему «Годовой эффект "
            f"без участия людей» выше "
            f"«Годовой эффект все филиалы (100%)»:</b> "
            f"ITT_100 ({format_money(itt100)} ₽) "
            f"больше ITT ({format_money(itt)} ₽). "
            f"Принудительное исполнение рекомендации "
            f"здесь улучшает эффект на кейс; "
            f"объём (N_year × сеть) тот же.</div>"
        )

    shared = pd.DataFrame(
        [
            {
                "metric": "exposure (сезонность убытков)",
                "value": g("seasonal_exposure"),
                "note": (
                    "доля типичного года, уже увиденная; "
                    "по числу дел, не по ПСР"
                ),
            },
            {
                "metric": "N_obs (окно, оба рукава)",
                "value": g("N_obs"),
                "note": "control + model в окне; для share и N_year",
            },
            {
                "metric": "N_model_obs (окно, только model)",
                "value": g("N_model_obs"),
                "note": "масштаб эффекта на период = ITT × N_model_obs",
            },
            {
                "metric": "share_model",
                "value": g("share_model"),
                "note": "N_model_obs / N_obs (~0.5 при 50/50)",
            },
            {
                "metric": "N_year (eligible пилота)",
                "value": g("N_pilot_eligible_year"),
                "note": "N_obs / exposure — годовой поток обоих рукавов",
            },
            {
                "metric": "N_model при текущей доле (~50%)",
                "value": g("N_pilot_model_year_current"),
                "note": "share_model × N_year",
            },
            {
                "metric": "vol_NP",
                "value": g("volume_ratio_nonpilot"),
                "note": "поток дел nonpilot / pilot (ретро)",
            },
            {
                "metric": "risk_NP",
                "value": g("risk_ratio_nonpilot"),
                "note": "средний ПСР nonpilot / pilot (ретро)",
            },
            {
                "metric": "множитель сети",
                "value": g("network_multiplier"),
                "note": "1 + vol_NP × risk_NP",
            },
        ]
    )

    s_period = pd.DataFrame(
        [
            {
                "metric": "ITT на инцидент",
                "value": g("effect_per_case"),
                "note": "mean(Yult|ручеек) − mean(Yult|model), стратификация",
            },
            {
                "metric": "Эффект за период работы модели (50/50)",
                "value": g("annual_window"),
                "note": "ITT × N_model_obs (только рукав model)",
            },
            {
                "metric": "CI периода ↓ / ↑",
                "value": (
                    f"{format_money(g('annual_window_ci_low'))} … "
                    f"{format_money(g('annual_window_ci_high'))}"
                ),
                "note": "линейный перенос CI × N_model_obs",
            },
        ]
    )

    s_pilot = pd.DataFrame(
        [
            {
                "metric": "ITT на инцидент",
                "value": g("effect_per_case"),
                "note": "тот же ITT as-is",
            },
            {
                "metric": "Годовой эффект на пилоте 50/50",
                "value": g("annual_pilot_current"),
                "note": "ITT × share_model × N_year",
            },
            {
                "metric": "Годовой эффект на пилоте (100%)",
                "value": g("annual_pilot_full"),
                "note": "ITT × N_year (ручейка нет)",
            },
            {
                "metric": "CI года пилота ↓ / ↑",
                "value": (
                    f"{format_money(g('annual_pilot_full_ci_low'))} … "
                    f"{format_money(g('annual_pilot_full_ci_high'))}"
                ),
                "note": "для сценария «Годовой эффект на пилоте (100%)»",
            },
        ]
    )

    s_net_cur = pd.DataFrame(
        [
            {
                "metric": "ITT на инцидент",
                "value": g("effect_per_case"),
                "note": "as-is",
            },
            {
                "metric": "Годовой эффект все филиалы (50/50)",
                "value": g("annual_network_current"),
                "note": "ITT × N_model_cur × множитель сети",
            },
            {
                "metric": "CI ↓ / ↑",
                "value": (
                    f"{format_money(g('annual_network_current_ci_low'))} … "
                    f"{format_money(g('annual_network_current_ci_high'))}"
                ),
                "note": "линейный перенос CI на тот же масштаб",
            },
        ]
    )

    s_net = pd.DataFrame(
        [
            {
                "metric": "ITT на инцидент",
                "value": g("effect_per_case"),
                "note": "as-is",
            },
            {
                "metric": "Годовой эффект все филиалы (100%)",
                "value": g("annual_network_full"),
                "note": "ITT × N_year × множитель сети",
            },
            {
                "metric": "CI года сети ↓ / ↑",
                "value": (
                    f"{format_money(g('annual_network_full_ci_low'))} … "
                    f"{format_money(g('annual_network_full_ci_high'))}"
                ),
                "note": "тот же масштаб к CI",
            },
        ]
    )

    s_net100 = pd.DataFrame(
        [
            {
                "metric": "ITT_100 на инцидент",
                "value": g("effect_100_compliance"),
                "note": (
                    "сценарий без участия людей: всегда исполнять рекомендацию"
                ),
            },
            {
                "metric": "Годовой эффект без участия людей",
                "value": g("annual_network_full_compliance"),
                "note": "ITT_100 × N_year × множитель сети",
            },
            {
                "metric": "Δ к «Годовой эффект все филиалы (100%)»",
                "value": delta_year if np.isfinite(delta_year) else np.nan,
                "note": "только ITT_100 vs ITT; объём тот же",
            },
        ]
    )

    def _kv_table(frame: pd.DataFrame) -> str:
        return _table(
            frame,
            columns={
                "metric": "Метрика",
                "value": "Значение",
                "note": "Как считается",
            },
        )

    return f"""
    <h3>Сценарии годового эффекта</h3>
    <p class="muted">Каждый блок — один сценарий масштаба одного и того же ITT
    (кроме п.5, где меняется эффект на кейс). <b>Экономию всегда считаем от
    рукава model</b> (ITT × число model-кейсов), не от N_obs.
    <b>~50% потока</b> = сохранить текущую долю model (~ручеек/модель).
    <b>100% потока</b> = все eligible в model.
    <b>Без участия людей</b> (100% compliance) = другое: всегда исполнять
    рекомендацию Result=1.
    <b>NP</b> = nonpilot, <b>P</b> = pilot.</p>
    <div class="scenario-stack">
      <div class="scenario-card">
        <h4>0. Общие множители объёма</h4>
        <p class="why"><b>Что:</b> общие коэффициенты для сценариев ниже.
        <b>Как:</b> exposure из сезонности ретро; N_year = N_obs / exposure;
        N_model_cur = share_model × N_year; множитель сети = 1 + vol_NP × risk_NP.</p>
        {_kv_table(shared)}
      </div>
      <div class="scenario-card">
        <h4>1. Эффект за период работы модели (50/50)</h4>
        <p class="why"><b>Что:</b> экономия за фактическое окно пилота от тех,
        кого назначили в model (не от ручейка).
        <b>Как:</b> ITT × N_model_obs.</p>
        {_kv_table(s_period)}
      </div>
      <div class="scenario-card">
        <h4>2. Годовой эффект на пилоте (50/50 и 100%)</h4>
        <p class="why"><b>Что:</b> тот же ITT, экстраполяция числа дел на типичный
        год на тех же филиалах.
        <b>50/50:</b> ITT × share_model × N_year.
        <b>100%:</b> ITT × N_year (весь eligible в model, ручейка нет).</p>
        {_kv_table(s_pilot)}
      </div>
      <div class="scenario-card">
        <h4>3. Годовой эффект все филиалы (50/50)</h4>
        <p class="why"><b>Что:</b> шарим эффект на nonpilot, доля model 50/50.
        <b>Как:</b> ITT × N_model_cur × множитель сети
        (= «Годовой эффект на пилоте 50/50» × множитель сети). Сценарий масштаба, не
        рандомизация на nonpilot.</p>
        {_kv_table(s_net_cur)}
      </div>
      <div class="scenario-card">
        <h4>4. Годовой эффект все филиалы (100%)</h4>
        <p class="why"><b>Что:</b> вся сеть, все eligible в model (без ручейка).
        <b>Как:</b> ITT × N_year × множитель сети.</p>
        {_kv_table(s_net)}
      </div>
      <div class="scenario-card alt">
        <h4>5. Годовой эффект без участия людей</h4>
        <p class="why"><b>Что:</b> тот же объём, что в п.4 (100% потока), но
        эффект на кейс = ITT_100: механически «доначислили» рекомендации
        Result=1 (без участия людей). Это <b>не</b> «50/50» и не доля потока.
        <b>Как:</b> ITT_100 × N_year × множитель сети.</p>
        {_kv_table(s_net100)}
        {why_lower}
      </div>
    </div>
    """  # noqa: E501


def _contract_table(result: MonitoringEffectResult) -> pd.DataFrame:
    meaning = {
        "unit": "Единица ITT — инцидент после дедупа убытков и схлопывания",
        "loss": "Список LossID инцидента через «; » (не единица ITT)",
        "incident": "Единица анализа (= ключ группы; не сумма и не мода)",
        "result": (
            "model={0,1}; control=−100; берётся из первого вызванного "
            "убытка по дате заявления, без размазывания и моды"
        ),
        "filial": "Страта рандомизации и ITT-взвешивания",
        "payment": "paid_to_date; сумма СуммаПлатежа по убыткам инцидента",
        "to_pay_diagnostic_only": (
            "Только сверка качества; в Y не прибавляется"
        ),
        "od": "OD для k_U×OD; сумма по убыткам; при пропуске используется m_U",
        "recommended_extra": "Рекомендация к доплате (не факт выплаты)",
        "model_payout_amount": (
            "Иные затраты (часть Доплаты; у ремонта вторая часть — "
            "Разница_СТОА_ЕМР)"
        ),
        "agreement": "При соглашении остаток ПСР равен 7%; для ремонта — 0",
        "t0_primary": "Основная дата старта возраста (min по убыткам)",
        "t0_fallback": "Fallback для t0",
        "psr_pretension": "Наблюдаемый ПСР; сумма; вычитается из хвоста",
        "psr_fu": "Наблюдаемый ПСР; сумма; вычитается из хвоста",
        "psr_court": "Наблюдаемый ПСР; сумма; вычитается из хвоста",
        "n_rows_after_loss_dedupe_removed": (
            "Сколько лишних строк убытка убрано"
        ),
        "n_unsettled_losses_excluded": (
            "Исключено неурегулированных убытков (ДатаУрегулирования пуста)"
        ),
        "settlement_date": (
            "ДатаУрегулирования: фильтр только урегулированных убытков"
        ),
        "n_writeoff_excluded": (
            "Списанные по форме возмещения (не схлопывались)"
        ),
        "n_multi_loss_incidents": "Инцидентов с >1 убытком до схлопывания",
        "n_incidents_after_collapse": (
            "Число строк после схлопывания на инцидент"
        ),
    }
    return pd.DataFrame(
        [
            {
                "entity": key,
                "source_column": value,
                "meaning": meaning.get(key, ""),
            }
            for key, value in result.contract.items()
        ]
    )


def _agreement_instruments_section(
    result: MonitoringEffectResult | AgreementInstrumentsResult,
    *,
    heading: str = "4c. Соглашения × рычаги доплаты",
) -> str:
    """Соглашения × рычаги доплаты (модель / правила) — доли и деньги."""
    shares = getattr(result, "agreement_instruments", None)
    money = getattr(result, "agreement_instruments_money", None)
    by_filial = getattr(result, "agreement_instruments_by_filial", None)
    attention = getattr(result, "agreement_instruments_attention", None)
    if shares is None or getattr(shares, "empty", True):
        return f"""
  <h2 class="mark-new">{escape(heading)}</h2>
  <div class="card mark-new">
    <p class="muted">Нет данных: нет соглашений в ITT-выборке или
    нет инцидентов с применением инструмента (модель / правила) и
    ремонтных убытков.</p>
  </div>
"""
    shares_html = _table(
        shares,
        columns={
            "segment": _c(
                "segment",
                "all — вся ITT-выборка; control / model — внутри потока",
            ),
            "instrument": _c(
                "класс",
                "тип соглашения по рычагам или «без соглашения»",
            ),
            "n": _c("n", "Число инцидентов класса"),
            "n_incidents": _c(
                "N сегм.",
                "Всего инцидентов в сегменте (знаменатель доли)",
            ),
            "share_of_incidents_pct": _c(
                "% от всех",
                "Доля класса среди всех инцидентов сегмента, %",
                "100 × n / N_сегмента",
            ),
            "n_with_model_payout": _c(
                "n с Иные затраты>0",
                "Сколько из соглашений класса с доплатой по каналу "
                "«Иные затраты»",
            ),
        },
        rows=[
            "инструмент применён — класс модель/модель + правила/правила "
            "или фактическая доплата (Иные затраты) > 0",
            "модель (3.1) — model, РезультатПроверки = 1, "
            "0 < Иные затраты ≤ Сумма рекомендованная к доплате по модели",
            "модель + правила (3.2/3.6) — model, РезультатПроверки = 1, "
            "Иные затраты > Сумма рекомендованная к доплате по модели",
            "правила (3.3/3.4) — РезультатПроверки ≠ 1 (в т.ч. control) и "
            "Иные затраты > 0",
            "без инструментов (3.5) — Иные затраты = 0 (в т.ч. "
            "РезультатПроверки = 1 без доплаты)",
            "ремонт — ФормаВозмещения содержит «ремонт»: Разница_СТОА_ЕМР "
            "входит в Доплату (и в Выплату), но не в классы инструментов; "
            "остаток ПСР в Yult = 0",
            "без соглашения — инциденты без соглашения (кроме ремонта)",
        ],
        notes=[
            "База доли — все инциденты сегмента (с соглашением и без). "
            "Сумма % по классам в сегменте = 100%.",
            "Флаги «Выплата по модели» и "
            "«ДополнительныеВыплатыЗаявлено_Иные затраты» "
            "в классификации не используются.",
            "model/control — по РезультатПроверки (−100 = control). "
            "Control с доплатой считаем правилами, не моделью. "
            "Ремонт не входит в классы инструментов; его Разница_СТОА_ЕМР "
            "входит в Доплату (уже в Выплате), остаток ПСР = 0.",
        ],
    )
    money_html = _table(
        money if money is not None else pd.DataFrame(),
        columns={
            "segment": _c("segment", "all / control / model"),
            "instrument": _c("класс", "Класс рычага"),
            "n": _c("n", "Число соглашений"),
            "sum_recommended": _c(
                "Σ рек.", "Сумма рекомендованной доплаты, ₽"
            ),
            "sum_extra_payout": _c(
                "Σ Доплата",
                "Фактическая доплата: Иные затраты + Разница_СТОА_ЕМР "
                "(обе части уже входят в Выплату), ₽",
            ),
            "sum_emr_recommended": _c(
                "Σ ЕМР+20",
                "ЕМР+20 из ПереплатаЕМР+(безКВ), ₽; "
                "рекомендация, факт может быть меньше",
            ),
            "sum_director_recommended": _c(
                "Σ Лимит директора",
                "Лимит директора из СогласованнаяСуммаКВ, ₽; "
                "рекомендация, факт может быть меньше",
            ),
        },
        rows=[
            "Деньги по классам среди соглашений и отдельно по ремонту "
            "(ремонт не входит в классы инструментов).",
        ],
    )
    attention_html = ""
    if attention is not None and not getattr(attention, "empty", True):
        attention_html = (
            '<h3 class="mark-new">Филиалы: «без инструментов», '
            "gap control − model</h3>\n"
            '<p class="muted">Доля соглашений <b>без инструментов</b> '
            "среди всех инцидентов сегмента. gap = control − model, п.п.: "
            "положительный — модель чаще назначает инструменты, "
            "отрицательный — реже.</p>\n"
            + _table(
                attention,
                columns={
                    "filial": _c("filial", "Филиал"),
                    "share_none_control_pct": _c(
                        "agr none control %",
                        "Доля «без инструментов» в control, "
                        "% от всех инцидентов",
                    ),
                    "share_none_model_pct": _c(
                        "agr none model %",
                        "Доля «без инструментов» в model, "
                        "% от всех инцидентов",
                    ),
                    "gap_pp": _c(
                        "gap п.п.",
                        "control − model, процентные пункты",
                    ),
                    "n_none_control": _c(
                        "n none c",
                        "Число соглашений без инструментов в control",
                    ),
                    "n_none_model": _c(
                        "n none m",
                        "Число соглашений без инструментов в model",
                    ),
                    "n_incidents_control": _c(
                        "N control", "Инцидентов control"
                    ),
                    "n_incidents_model": _c("N model", "Инцидентов model"),
                },
                rows=[
                    "Пустая таблица — таких филиалов нет.",
                ],
            )
        )
    filial_html = ""
    if by_filial is not None and not getattr(by_filial, "empty", True):
        filial_table = _table(
            by_filial,
            columns={
                "filial": _c("filial", "Филиал"),
                "segment": _c("segment", "control / model"),
                "instrument": _c(
                    "класс",
                    "Тип соглашения или «без соглашения»",
                ),
                "n": _c("n", "Число инцидентов класса"),
                "n_incidents": _c(
                    "N сегм.",
                    "Всего инцидентов в филиале×сегменте",
                ),
                "share_of_incidents_pct": _c(
                    "% от всех",
                    "Доля класса среди всех инцидентов филиала×сегмента, %",
                ),
                "sample_losses": _c(
                    "пример убытков",
                    "До 5 случайных номеров убытков в ячейке",
                ),
                "sum_extra_payout": _c(
                    "Σ Доплата", "Иные затраты + Разница_СТОА_ЕМР, ₽"
                ),
                "sum_emr_recommended": _c("Σ ЕМР+20", "₽"),
                "sum_director_recommended": _c(
                    "Σ Лимит директора", "₽"
                ),
            },
            rows=[
                "Одна строка на филиал × segment × класс; "
                "база — все инциденты.",
                "Пример убытков — случайная выборка до 5 LossID "
                "(воспроизводимый seed).",
            ],
        )
        filial_html = "<h3>По филиалам (control / model)</h3>\n" + filial_table
    return (
        f'<h2 class="mark-new">{escape(heading)}</h2>\n'
        '<div class="card mark-new">\n'
        "<p><b>В выборку</b> входят только урегулированные убытки "
        "(<code>ДатаУрегулирования</code> заполнена).\n"
        "<b>Доплата</b> = <code>Иные затраты</code> + "
        "<code>Разница_СТОА_ЕМР</code> (у неремонтных Разница = 0); обе части "
        "уже входят в <code>Выплата</code> (<code>СуммаПлатежа</code>).\n"
        "<b>ЕМР+20</b> — сумма из <code>ПереплатаЕМР+(безКВ)</code>, "
        "<b>Лимит директора</b> — из <code>СогласованнаяСуммаКВ</code>; "
        "это рекомендации, по факту могут доплатить меньше.\n"
        "<b>класс модель</b> = <code>РезультатПроверки = 1</code>, "
        "<code>Иные затраты &gt; 0</code> и "
        "<code>Иные затраты ≤ рекомендации</code>.\n"
        "<b>класс правила</b> = (<code>РезультатПроверки ≠ 1</code> и "
        "<code>Иные затраты &gt; 0</code>) или "
        "(<code>РезультатПроверки = 1</code> "
        "и <code>Иные затраты &gt; рекомендации</code>).\n"
        "Классы: 3.1 модель; 3.2 модель + правила; "
        "3.3/3.4 правила; 3.5 без инструментов "
        "(доплаты нет, в т.ч. при РезультатПроверки = 1 и "
        "Иные затраты = 0).\n"
        "Ремонтные убытки (<code>ФормаВозмещения</code> содержит «ремонт») — "
        "отдельная категория <code>ремонт</code>: их "
        "<code>Разница_СТОА_ЕМР</code> входит в Доплату, но не в классы "
        "инструментов; для ремонта остаток ПСР в Yult равен 0 (включая "
        "ожидаемые суды и ФУ).\n"
        "Флаги «Выплата по модели» и "
        "«ДополнительныеВыплатыЗаявлено_Иные затраты» не используются.\n"
        "Доли — <b>от всех инцидентов</b> сегмента "
        "(не только от соглашений):\n"
        "четыре класса соглашений + «без соглашения» + «ремонт» (= 100%).\n"
        "Деньги — Σ Доплаты по классам соглашений и отдельно по ремонту "
        "(Доплата / ЕМР+20 и Лимит директора).</p>\n"
        "<h3>Доли классов среди всех инцидентов</h3>\n"
        f"{shares_html}\n"
        "<h3>Деньги по классам</h3>\n"
        '<p class="muted">Доплата — <code>Иные затраты</code> + '
        "<code>Разница_СТОА_ЕМР</code> (обе части уже внутри "
        "<code>Выплата</code>); у неремонтных соглашений из классов "
        "Разница = 0. Ремонт показан отдельной строкой: его "
        "<code>Разница_СТОА_ЕМР</code> входит в Доплату, остаток ПСР = 0.\n"
        "ЕМР+20 и Лимит директора — рекомендации из витрины "
        "(факт может быть меньше) и отдельными доплатами не являются.</p>\n"
        f"{money_html}\n"
        f"{attention_html}\n"
        f"{filial_html}\n"
        "</div>\n"
    )


def build_agreement_instruments_html(
    result: AgreementInstrumentsResult,
    *,
    source_label: str = "[OISUU_report].[dbo].[ВитринаСутяжность]",
    title: str = "Соглашения × рычаги доплаты",
) -> str:
    """Отдельный HTML только по рычагам — без полного report/conclusion."""
    generated = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    n_inc = len(result.frame)
    n_agr = int(result.frame["_agreement"].fillna(False).sum()) if n_inc else 0
    warn_html = ""
    if result.warnings:
        items = "".join(f"<li>{escape(w)}</li>" for w in result.warnings)
        warn_html = f'<div class="warning"><ul>{items}</ul></div>'
    body = _agreement_instruments_section(
        result,
        heading="Соглашения × рычаги доплаты",
    )
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{escape(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="page">
<h1>{escape(title)}</h1>
<p class="sub">Сформировано {escape(generated)} · быстрый прогон (без ITT/bootstrap) ·
t_calc={result.t_calc.date()} · источник <code>{escape(source_label)}</code> ·
инцидентов {n_inc}, соглашений {n_agr} · файл
<code>{escape(INSTRUMENTS_FILENAME)}</code></p>
{warn_html}
{body}
<p class="muted">Это не полный fin_effect_report: нет Yult, ITT, CI и заключения.
Пересчёт: <code>estimate_agreement_instruments</code> →
<code>write_agreement_instruments_html</code>.</p>
        </div>
</body>
</html>
"""  # noqa: E501


def write_agreement_instruments_html(
    result: AgreementInstrumentsResult,
    path: str | Path,
    *,
    source_label: str = "[OISUU_report].[dbo].[ВитринаСутяжность]",
    title: str = "Соглашения × рычаги доплаты",
) -> Path:
    """Записать отдельный HTML по соглашениям × рычагам."""
    return _write(
        Path(path),
        build_agreement_instruments_html(
            result,
            source_label=source_label,
            title=title,
        ),
    )


def _agreement_funnel_section(result: MonitoringEffectResult) -> str:
    """Воронка соглашений / вызов модели и деньги по ячейкам."""
    funnel = getattr(result, "agreement_funnel", None)
    money = getattr(result, "agreement_funnel_money", None)
    if funnel is None or getattr(funnel, "empty", True):
        return ""
    funnel_html = _table(
        funnel,
        columns={
            "layer": _c("слой", "all / split / group2_call / group2_answer"),
            "stage": _c("ступень", "Описание ячейки воронки"),
            "n": _c("n", "Число инцидентов"),
            "share_of_base_pct": _c(
                "% базы",
                "Доля от базы слоя: для split — от всех; "
                "для group2_call — от группы 2; "
                "для answer — от вызывали в группе 2",
            ),
        },
        rows=[
            "all — все заявленные инциденты ITT-выборки",
            "split — обычное соглашение / с доплатой / "
            "без соглашения / группа 2",
            "group2_call — среди группы 2: вызывали / не вызывали",
            "group2_answer — среди вызывали в группе 2: ответы −100 / 0 / 1",
        ],
        notes=[
            "Описательная воронка, не ITT-эффект.",
        ],
    )
    money_html = _table(
        money if money is not None else pd.DataFrame(),
        columns={
            "layer": _c("слой", "Слой воронки"),
            "stage": _c("ступень", "Ячейка"),
            "n": _c("n", "Число инцидентов"),
            "mean_paid": _c("mean выплата", "Средняя СуммаПлатежа, ₽"),
            "sum_paid": _c("Σ выплата", "Сумма СуммаПлатежа, ₽"),
            "sum_recommended": _c(
                "Σ рек.", "Сумма рекомендованной доплаты, ₽"
            ),
            "sum_extra_payout": _c(
                "Σ доплата",
                "Фактическая доплата: Иные затраты + Разница_СТОА_ЕМР "
                "(обе части уже в Выплате), ₽",
            ),
            "sum_recommended_used": _c(
                "Σ из рек.",
                "Сколько из рекомендации использовали, ₽",
                "Σ min(Иные затраты, рекомендация)",
            ),
            "sum_over_recommended": _c(
                "Σ сверх рек.",
                "Доплата сверх рекомендации, ₽",
                "Σ max(Иные затраты − рекомендация, 0)",
            ),
        },
        rows=[
            "Те же ячейки, что в воронке (split + group2).",
        ],
    )
    return f"""
  <h2>4b. Воронка соглашений и вызов модели</h2>
  <div class="card">
    <p><b>Обычное соглашение</b> — есть соглашение, класс без инструментов и
    фактической доплаты нет (<code>Иные затраты = 0</code>; рекомендации
    ЕМР/директора фактом доплаты не считаются).
    <b>Группа 2</b> — все остальные: без соглашения или соглашение с доплатой
    (<code>Инструмент применён</code>).
    Дальше по группе 2: вызывали модель или нет; где вызывали — ответы
    −100 / 0 / 1.</p>
    {funnel_html}
    <h3>Деньги по ячейкам воронки</h3>
    <p class="muted">Выплата = <code>СуммаПлатежа</code>. <code>Σ доплата</code>
    = <code>Иные затраты</code> + <code>Разница_СТОА_ЕМР</code> (ремонт входит
    в ячейку «без соглашения»). Для соглашений с доплатой и срезов с
    <code>доплата &gt; 0</code>: рекомендация, сколько из неё использовали
    (<code>min(Иные затраты, рекомендация)</code>), сколько сверх
    (<code>max(Иные затраты − рекомендация, 0)</code>).</p>
    {money_html}
  </div>
"""  # noqa: E501


def _path_share_columns(*, include_filial: bool = False) -> dict[str, Any]:
    """Легенда долей путей. ``filial`` только для таблицы по филиалам."""
    cols: dict[str, Any] = {
        "segment": _c("segment", "Сегмент строки: control, model или lift"),
        "n": _c(
            "n",
            "Число инцидентов сегмента в ITT-выборке",
            "count(rows|segment)",
        ),
        "n_agreement": _c(
            "n согл.",
            "Число инцидентов с соглашением",
            "count(agreement)",
        ),
        "agreement_share": _c(
            "agreement %",
            "Доля инцидентов с соглашением, %",
            "100 × mean(is_agreement)",
        ),
        "n_pretension": _c(
            "n прет.",
            "Число инцидентов с претензией",
            "count(pretension)",
        ),
        "pretension_share": _c(
            "pretension %",
            "Доля инцидентов с претензией, %",
            "100 × mean(is_pretension)",
        ),
        "n_fu": _c(
            "n ФУ",
            "Число инцидентов с обращением к ФУ",
            "count(fu_incident)",
        ),
        "fu_incident_share": _c(
            "FU %",
            "Доля инцидентов с флагом ФУ, %",
            "100 × mean(fu_incident)",
        ),
        "n_court": _c(
            "n суд",
            "Число инцидентов с обращением к суду",
            "count(court_incident)",
        ),
        "court_incident_share": _c(
            "court %",
            "Доля инцидентов с флагом суда, %",
            "100 × mean(court_incident)",
        ),
    }
    if include_filial:
        out: dict[str, Any] = {
            "segment": cols["segment"],
            "filial": _c("filial", "Филиал"),
        }
        out.update({k: v for k, v in cols.items() if k != "segment"})
        return out
    return cols


def _headline(result: MonitoringEffectResult) -> str:
    effects = result.effect_summary.set_index("horizon")
    annual = result.annual_summary.set_index("horizon")
    cells = []
    for horizon in ("ult",):
        effect = float(effects.loc[horizon, "effect_per_case"])
        low = float(effects.loc[horizon, "ci_low"])
        high = float(effects.loc[horizon, "ci_high"])
        cells.append(
            "<div class='stat'>"
            f"<span>ITT эффект / убыток, Y{escape(horizon)}</span>"
            f"<b>{format_money(effect)}</b>"
            f"<small>95% CI: {format_money(low)} … "
            f"{format_money(high)}</small>"
            "</div>"
        )
    ann = float(annual.loc["ult", "annual_network_full"])
    ann_low = float(annual.loc["ult", "annual_network_full_ci_low"])
    ann_high = float(annual.loc["ult", "annual_network_full_ci_high"])
    cells.append(
        "<div class='stat'>"
        "<span>Год, все филиалы, весь поток, Yult</span>"
        f"<b>{format_money(ann)}</b>"
        f"<small>95% CI: {format_money(ann_low)} … "
        f"{format_money(ann_high)}</small>"
        "</div>"
    )
    return '<div class="grid">' + "".join(cells) + "</div>"


def build_plan_html(
    *,
    source_label: str = "[OISUU_report].[dbo].[ВитринаСутяжность]",
    plan_name: str = PLAN_FILENAME,
    report_name: str = REPORT_FILENAME,
    conclusion_name: str = CONCLUSION_FILENAME,
) -> str:
    """HTML №1: план методики для бизнеса."""
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>План расчёта финансового эффекта</title>
  <style>{_CSS}</style>
</head>
<body>
<div class="page">
  <h1>План расчёта финансового эффекта</h1>
  <p class="sub">Сформировано {escape(generated)} · версия {FORMULA_VERSION} ·
  источник <code>{escape(source_label)}</code> · файл <code>{
        escape(plan_name)
    }</code></p>
  {
        _nav(
            plan_name,
            plan_name=plan_name,
            report_name=report_name,
            conclusion_name=conclusion_name,
        )
    }
  {_plan_glossary()}
  {_business_schema()}

  {_plan_calculation_steps()}

  <h2>Что фиксируем до расчёта</h2>
  <div class="card">
    <ul>
      <li>Сравниваем <b>model</b> и <b>control</b> внутри филиала
      (примерно 50/50). Марийский и Архангельский в ITT не входят.</li>
      <li>Единица — один <b>инцидент</b> (после дедупа убытков и схлопывания;
      списанные по форме возмещения не схлопываем).</li>
      <li><b>Yult</b> — paid (<code>СуммаПлатежа</code>) + уже выплаченный ПСР
      + NPV ещё не случившегося хвоста по ретро пилотных филиалов.</li>
      <li>Если заключено соглашение, экспертно оставляем 7% возможного ПСР;
      для ремонта остаток 0 (хвост, включая ожидаемые суды и ФУ, не
      прогнозируется).</li>
      <li>Главный результат — ITT (эффект назначения), включая non-compliance.
      Сценарий 100% исполнения — отдельно, не ITT.</li>
      <li>Для сверки цифр — Excel-аудит с формулами
      (<code>fin_effect_audit.xlsx</code>).</li>
    </ul>
    </div>

  <h2>Какие файлы получаем</h2>
  <div class="card">
    <ol>
      <li><code>{PLAN_FILENAME}</code> — этот план и схема.</li>
      <li><code>{REPORT_FILENAME}</code> — цифры расчёта, доли путей,
      чувствительность и ограничения.</li>
      <li><code>{CONCLUSION_FILENAME}</code> — краткое заключение для бизнеса
      после проверки расчёта.</li>
    </ol>
  </div>

  <h2>Что нельзя обещать без оговорок</h2>
  <div class="card">
    <ul>
      <li>Если 95% CI проходит через 0, экономия пока статистически не подтверждена.</li>
      <li><code>Yult</code> включает уже выплаченный ПСР; хвост сверх него
      всё ещё прогноз по ретро, не дозревший факт.</li>
      <li>Годовой эффект сети — сценарий масштабирования, не измеренный факт.</li>
    </ul>
  </div>
</div>
</body>
</html>
"""  # noqa: E501


def build_monitoring_html(
    result: MonitoringEffectResult,
    *,
    source_label: str = "[OISUU_report].[dbo].[ВитринаСутяжность]",
    title: str = "Querulus — расчёт финансового эффекта",
    plan_name: str = PLAN_FILENAME,
    report_name: str = REPORT_FILENAME,
    conclusion_name: str = CONCLUSION_FILENAME,
) -> str:
    """HTML №2: подробный расчёт."""
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    pilot = result.priors.pilot
    retro_window = (
        f"{result.priors.window_start or '?'} … "
        f"{result.priors.window_end or '?'}"
    )
    quality = result.data_quality.set_index("metric")["value"].to_dict()
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{escape(title)}</title>
  <style>{_CSS}</style>
</head>
<body>
<div class="page">
  <h1>{escape(title)}</h1>
  <p class="sub">Сформировано {escape(generated)} · версия {FORMULA_VERSION} ·
  t_calc={result.t_calc.date()} · источник <code>{
        escape(source_label)
    }</code> ·
  наблюдения {quality.get("observation_start", "?")} …
  {quality.get("observation_end", "?")} · ретро-окно {escape(retro_window)} ·
  файл <code>{escape(report_name)}</code></p>
  {
        _nav(
            report_name,
            plan_name=plan_name,
            report_name=report_name,
            conclusion_name=conclusion_name,
        )
    }

  <h2>1. Главный результат</h2>
  <div class="card">
    {_headline(result)}
    <h3>Графики</h3>
    {_charts_section(result)}
    {
        _formula(
            "Ключевой ITT estimand",
            [
                (
                    "<b>effect(H)</b> = Σ<sub>f</sub> w<sub>f</sub> × "
                    "[mean(Y<sub>H</sub>|control,f) − "
                    "mean(Y<sub>H</sub>|model,f)]",
                    "Средняя экономия на одном инциденте: "
                    "по каждому филиалу f берём "
                    "разность средних расходов ручейка и модели, "
                    "затем складываем "
                    "с весами филиалов. "
                    "Плюс = ручеек дороже модели = экономия.",
                ),
                (
                    "w<sub>f</sub> = N<sub>eligible,f</sub> / "
                    "Σ<sub>f</sub>N<sub>eligible,f</sub>",
                    "Вес филиала — доля его eligible-инцидентов "
                    "(control + model) во всей ITT-выборке. "
                    "Крупный филиал влияет на итог сильнее.",
                ),
            ],
            "Филиал — страта исходной рандомизации: "
            "сравниваем model и control "
            "внутри филиала, а не глобальными средними.",
            symbols=[
                ("H", "горизонт исхода; в отчёте H = ult → исход Yult"),
                (
                    "Y<sub>H</sub>",
                    "расход на инцидент на горизонте H "
                    "(для ult — Yult = касса + факт ПСР + NPV остатка хвоста)",
                ),
                ("f", "филиал (страта)"),
                ("control", "ручеек: Result = −100"),
                ("model", "поток модели: Result ∈ {0, 1}"),
                (
                    "mean(Y<sub>H</sub>|·,f)",
                    "средний расход в группе внутри филиала f",
                ),
                (
                    "N<sub>eligible,f</sub>",
                    "число eligible-инцидентов филиала f",
                ),
                ("w<sub>f</sub>", "вес филиала в итоговой сумме"),
                ("effect(H)", "стратифицированный ITT, ₽ на инцидент"),
            ],
        )
    }
    {_warnings(result.warnings)}
  </div>

  <h2>2. Схема для бизнеса</h2>
  {_business_schema()}

  <h2>3. Контракт данных и выборка</h2>
  <div class="card">
    <p><b>Единица:</b> инцидент после схлопывания строк убытка и убытков
    (обычные суммы — только по статусу «Первичный», ПСР — по всем статусам,
    флаги — max, атрибуты — keep first). Result, дата вызова и
    рекомендованная сумма берутся из первого вызванного убытка по дате
    заявления (затем по номеру убытка); значение не размазывается и не
    заменяется модой. Списанные по форме возмещения в схлопывание не
    входят.</p>
    <p><b>ITT:</b> model = <code>РезультатПроверки ∈ {{0,1}}</code>;
    control = <code>РезультатПроверки = −100</code>. Соглашение и исполнение
    рекомендации не фильтруют ITT-популяцию, потому что это post-treatment.</p>
    <p><b>Базовые фильтры:</b> пилотные филиалы без Архангельского/Марийского;
    урегулированные убытки (<code>ДатаУрегулирования</code> заполнена);
    форма возмещения содержит «денежная», «ремонт» или «соглашение»;
    объект «автотранспорт»;
    <code>УбытокСписан_НеПредоставлениеТСнаОсмотр = 0</code>. Ремонтные
    убытки остаются в выборке отдельной категорией аналитики.</p>
    <p><b>Статус убытка:</b> не фильтр. В расчёте остаются убытки и без
    первичной строки; для атрибута <code>УбытокСтатус</code> берётся
    значение первичной строки, если она есть, иначе первой.</p>
    {
        _table(
            _contract_table(result),
            columns={
                "entity": "Логическая сущность контракта",
                "source_column": "Исходная колонка витрины/ретро",
                "meaning": "Как используется в расчёте",
            },
            rows=[
                "Каждая строка — одна сущность контракта данных.",
            ],
        )
    }
    <h3>Диагностика качества</h3>
    {
        _table(
            result.data_quality,
            columns={
                "metric": "Метрика качества данных",
                "value": "Значение метрики",
            },
            rows=[
                "Каждая строка — отдельная проверка качества выборки.",
            ],
        )
    }
    <p class="muted">Строк (инцидентов) после схлопывания:
    {quality.get("n_rows", "—")};
    пропусков OD: {quality.get("missing_od", "—")};
    среднее убытков на инцидент:
    {quality.get("mean_losses_per_incident", "—")}.</p>
  </div>

  <h2>4. Доли и количества: соглашения / претензии / ФУ / суд</h2>
  <div class="card">
    <p>На той же ITT-выборке (инциденты). Для каждого пути — и доля (%),
    и число инцидентов. Сначала control (ручеек), затем model.
    ФУ и суд: если хотя бы один убыток инцидента имел ФУ/суд, флаг на весь инцидент.</p>
    <h3>Control vs model</h3>
    {
        _table(
            result.path_shares,
            columns=_path_share_columns(include_filial=False),
            rows=[
                "control — ручеек (Result=−100)",
                "model — назначение в модель (Result∈{{0,1}})",
                "lift_pp (model - control) — разница долей "
                "в процентных пунктах (counts пустые)",
                "lift_rel (model / control - 1) — относительный рост доли",
            ],
        )
    }
    <h3>По филиалам</h3>
    {
        _table(
            result.filial_path_shares,
            columns=_path_share_columns(include_filial=True),
            rows=[
                "Для каждого филиала сначала строка control, затем model.",
            ],
        )
    }
  </div>

  {_agreement_funnel_section(result)}

  {_agreement_instruments_section(result)}

  <h2>5. Терминальные ретро-коэффициенты</h2>
  <div class="card">
    {
        _formula(
            "Коэффициенты из финального incident-level df",
            [
                (
                    "<b>p<sub>U,g</sub></b> = "
                    "count(TARGET_FREQ_AMOUNT &gt; 0) / count(rows)",
                    "Доля ретро-строк группы g, где вообще был ПСР "
                    "(претензия / ФУ / суд по сумме &gt; 0).",
                ),
                (
                    "<b>k<sub>U,g</sub></b> = Σ TARGET_FREQ_AMOUNT / "
                    "Σ RECOVEREDMAINDEBT_LAST_INST_SUM "
                    "на положительных строках с OD &gt; 0",
                    "Во сколько раз сумма ПСР относится к основному долгу "
                    "на строках, где ПСР уже был и OD известен.",
                ),
                (
                    "<b>m<sub>U,g</sub></b> = "
                    "mean(TARGET_FREQ_AMOUNT | TARGET_FREQ_AMOUNT &gt; 0)",
                    "Средний размер положительного ПСР, ₽ — запасной вариант, "
                    "если у инцидента нет OD.",
                ),
                (
                    "<b>e<sub>U,g</sub></b> = "
                    "p(FU|PSR)×100 000 + p(court|PSR)×15 000",
                    "Ожидаемые оргвзносы ФУ/суда на один случай с ПСР "
                    "(вероятности из ретро × фиксированные тарифы).",
                ),
            ],
            "Основной расчёт использует pilot; "
            "nonpilot — для сетевого масштаба.",
            symbols=[
                (
                    "U",
                    "ultimate / терминальный итог на горизонте жизни убытка",
                ),
                ("g", "группа ретро: pilot или nonpilot"),
                ("TARGET_FREQ_AMOUNT", "сумма ПСР в ретро-данных"),
                (
                    "RECOVEREDMAINDEBT_LAST_INST_SUM",
                    "OD в ретро (для калибровки k_U)",
                ),
                (
                    "p(FU|PSR)",
                    "доля случаев с обращением к ФУ среди строк с ПСР&gt;0",
                ),
                ("p(court|PSR)", "доля судов среди строк с ПСР&gt;0"),
            ],
        )
    }
    {
        _table(
            result.priors.table(),
            columns={
                "group": "Группа ретро: pilot или nonpilot",
                "n_filials": "Число филиалов в группе",
                "filials": "Список филиалов / all other",
                "n_rows": "Число строк ретро",
                "n_positive": "Число строк с положительным ПСР",
                "n_positive_with_od": "Положительный ПСР и OD > 0",
                "n_positive_without_retro_od": "Положительный ПСР без OD",
                "p_U": "Доля убытков с ПСР",
                "k_U": "Коэффициент ПСР к OD",
                "m_U": "Средний положительный ПСР (₽), fallback",
                "mean_PSR_all": "Средний ПСР по всем строкам, ₽",
                "p_FU_given_PSR": "Вероятность ФУ при наличии ПСР",
                "p_court_given_PSR": "Вероятность суда при наличии ПСР",
                "e_U": "Ожидаемые издержки ФУ/суда (₽)",
            },
            rows=[
                "pilot — ретро пилотных филиалов (основной расчёт)",
                "nonpilot — ретро остальных филиалов (для сетевого масштаба)",
            ],
        )
    }
    <p>Основной расчёт использует pilot:
    p_U={pilot.p_ultimate:.4f}, k_U={pilot.k_ultimate:.4f},
    m_U={format_money(pilot.mean_positive_psr)},
    e_U={format_money(pilot.expected_fee)}.</p>
        </div>

  <h2>6. Yult</h2>
  <div class="card">
    {
        _formula(
            "Построение исхода каждого убытка i",
            [
                (
                    "<b>paid_to_date<sub>i</sub></b> = "
                    "numeric(СуммаПлатежа<sub>i</sub>, missing=0)",
                    "Уже выплаченная касса по убыткам инцидента "
                    "(пропуски считаем нулём).",
                ),
                (
                    "<b>base<sub>i</sub></b> = "
                    "k<sub>U,pilot</sub>×OD<sub>i</sub>, если OD&gt;0; "
                    "иначе m<sub>U,pilot</sub>",
                    "База ожидаемого ПСР: от заявленного ОД через k_U, "
                    "либо средний положительный ПСР из ретро, если ОД нет.",
                ),
                (
                    "<b>expected_open_PSR<sub>i</sub></b> = "
                    "p<sub>U,pilot</sub>×"
                    "(base<sub>i</sub> + e<sub>U,pilot</sub>)",
                    "Сколько ПСР (с оргвзносами) ожидали бы «с нуля» "
                    "по ретро-пилоту.",
                ),
                (
                    "<b>observed_PSR<sub>i</sub></b> = "
                    "претензия<sub>i</sub> + "
                    "ФУ<sub>i</sub> + суд<sub>i</sub>",
                    "Уже выплаченный ПСР по всем убыткам инцидента.",
                ),
                (
                    "<b>remaining<sub>i</sub></b> = "
                    "max(q<sub>i</sub>×expected_open_PSR<sub>i</sub> "
                    "− observed_PSR<sub>i</sub>, 0)",
                    "Ещё не случившийся хвост: от ретро берём долю q, "
                    "вычитаем уже выплаченное; ниже нуля не опускаем.",
                ),
                (
                    "<b>remaining_days<sub>i</sub></b> = "
                    "max(1095 − age<sub>i</sub>, 0)",
                    "Сколько дней горизонта жизни (~3 года) ещё осталось "
                    "с даты t0 до t_calc.",
                ),
                (
                    "<b>midpoint_days<sub>i</sub></b> = "
                    "remaining_days<sub>i</sub> / 2",
                    "Упрощение: будущий хвост считаем поступившим "
                    "в середине оставшегося окна.",
                ),
                (
                    "<b>Yult<sub>i</sub></b> = paid_to_date<sub>i</sub> + "
                    "observed_PSR<sub>i</sub> + "
                    "remaining<sub>i</sub> / "
                    "(1+r)<sup>midpoint_days<sub>i</sub>/365</sup>",
                    "Итоговый расход инцидента: касса + факт ПСР + "
                    "дисконтированный остаток хвоста.",
                ),
            ],
            f"Lifetime NPV-окно — 1095 дней (~3 года). "
            f"В этом прогоне: q при соглашении = {result.residual_share:.0%}, "
            f"для ремонта q = 0, r = {result.discount_rate:.0%}.",
            symbols=[
                ("i", "инцидент (единица ITT после схлопа убытков)"),
                ("OD", "СуммаОсновногоДолгаЗаявлено"),
                (
                    "q<sub>i</sub>",
                    f"1 без соглашения; {result.residual_share:.0%} "
                    f"при соглашении; 0 для ремонтов "
                    "(режет только ещё не выплаченный хвост)",
                ),
                ("r", f"годовая ставка дисконта ({result.discount_rate:.0%})"),
                ("age<sub>i</sub>", "t_calc − t0, дни"),
                ("t0", "дата вызова модели или ДатаЗаявления"),
                ("NPV", "приведение будущих рублей хвоста к сегодняшним"),
            ],
        )
    }
    <h3>Распределения control vs model</h3>
    <p class="muted">Плотности по ключевым полям расчёта финэффекта.</p>
    {_safe_feature_distributions(result.frame)}
    <h3>Что означают remaining и midpoint</h3>
    <p><b>remaining</b> — ещё не проявившийся хвост ПСР (номинал). Это не дисконт,
    а «сколько ещё может прийти» после вычитания уже видимых претензии/ФУ/суда.</p>
    <p><b>midpoint</b> — упрощение срока будущего платежа: хвост считается
    поступившим в середине оставшегося окна до 1095 дней.
    Дисконтирование здесь — NPV (приведение будущих рублей к сегодняшним),
    а не рост ПСР со временем.</p>
    <div class="formula">
      <b>Числовые примеры remaining</b>
      <div class="eq">Без соглашения: q=1, expected=100 000, observed=20 000 →
      remaining = max(100 000−20 000, 0) = 80 000</div>
      <div class="eq">С соглашением: q=0.07, expected=100 000, observed=0 →
      remaining = max(7 000−0, 0) = 7 000</div>
      <div class="eq">Уже «перебрали»: expected=100 000, observed=150 000 →
      remaining = 0</div>
  </div>
    <div class="formula">
      <b>Пример midpoint / NPV для Yult</b>
      <div class="eq">age=184, remaining=80 000, paid=50 000, observed=20 000, r=12%</div>
      <div class="eq">remaining_days=181, midpoint=90.5, DF≈1.028 →
      Yult ≈ 50 000 + 20 000 + 77 821 = 147 821</div>
    </div>
    <h3>Итоги control / model</h3>
    {
        _table(
            result.group_summary,
            columns={
                "horizon": _c("H", "Горизонт: ult (=Yult)"),
                "group": _c(
                    "group",
                    "control (Result=−100) или model (Result∈{{0,1}})",
                ),
                "n": _c("n", "Число инцидентов в группе"),
                "sum_cost": _c(
                    "Σ Yult",
                    "Сумма Yult по группе, ₽",
                    "Σ_i∈group Yult_i",
                ),
                "mean_cost": _c(
                    "mean Yult",
                    "Средний Yult на инцидент, ₽",
                    "sum_cost / n",
                ),
            },
            rows=[
                "Сначала control, затем model.",
                "Единица строки после дедупа/схлопывания — инцидент.",
            ],
            notes=[
                "Yult = paid (Σ СуммаПлатежа) + "
                "observed_PSR + NPV(remaining).",
            ],
        )
    }
  </div>

  <h2>7. ITT по филиалам и неопределённость</h2>
  <div class="card">
    <p>Веса фиксируются по всей eligible-популяции филиала, а не по размеру
    control/model.</p>
    {
        _table(
            result.effect_summary,
            columns={
                "horizon": _c("H", "Горизонт: ult"),
                "effect_per_case": _c(
                    "ITT страт",
                    "Стратифицированный ITT, ₽/инцидент",
                    "Σ_f w_f · (mean_c,f − mean_m,f), w_f = N_f/Σ N_g",
                ),
                "unstratified_effect": _c(
                    "ITT без страт",
                    "Разница средних без весов филиалов, ₽",
                    "mean(YH|control) − mean(YH|model)",
                ),
                "n_weighted": _c(
                    "N",
                    "Число eligible-инцидентов (сумма весов филиалов)",
                    "Σ_f N_f",
                ),
                "n_filials": _c(
                    "филиалы", "Число филиалов с парой control и model"
                ),
                "ci_low": _c("CI low", "2.5% квантиль bootstrap ITT, ₽"),
                "ci_high": _c("CI high", "97.5% квантиль bootstrap ITT, ₽"),
                "n_bootstrap": _c(
                    "n boot", "Число успешных bootstrap-повторений"
                ),
            },
            rows=[
                "Одна строка на горизонт ult.",
            ],
            notes=[
                "Плюс = control дороже model = экономия модели (ITT).",
            ],
        )
    }
    <h3>Вклад филиалов</h3>
    {
        _table(
            result.filial_effects,
            columns={
                "horizon": _c("H", "Горизонт"),
                "filial": _c("filial", "Филиал"),
                "n": _c("n", "Инциденты филиала (control+model)"),
                "n_control": _c("n_c", "Число инцидентов control"),
                "n_model": _c("n_m", "Число инцидентов model"),
                "mean_control": _c(
                    "mean_c",
                    "Средний YH в control, ₽",
                    "mean(YH | control, filial)",
                ),
                "mean_model": _c(
                    "mean_m",
                    "Средний YH в model, ₽",
                    "mean(YH | model, filial)",
                ),
                "effect_control_minus_model": _c(
                    "effect_f",
                    "Локальный ITT филиала, ₽",
                    "mean_control − mean_model",
                ),
            },
            rows=[
                "Одна строка на пару горизонт × филиал.",
                "Филиал без control или без model "
                "в стратифицированный ITT не входит.",
            ],
            notes=[
                "Вклад филиала в ITT страт: contribution_f = w_f × effect_f "
                "(колонки contribution в этой таблице нет).",
            ],
        )
    }
    <h3>Филиалы на внимании</h3>
    <p>Показываем филиалы, где доля соглашений в control выше, чем в model,
    и/или ITT-эффект control−model отрицательный (model дороже).</p>
    {
        _table(
            result.attention_filials,
            columns={
                "filial": _c("filial", "Филиал"),
                "agreement_share_control": _c(
                    "agr_c %",
                    "Доля соглашений в control, %",
                ),
                "agreement_share_model": _c(
                    "agr_m %",
                    "Доля соглашений в model, %",
                ),
                "agreement_gap_pp": _c(
                    "gap п.п.",
                    "Разрыв долей соглашений, п.п.",
                    "agreement_share_control − agreement_share_model",
                ),
                "negative_effect_horizons": _c(
                    "H<0",
                    "Горизонты с effect_f < 0",
                ),
                "min_effect_control_minus_model": _c(
                    "min effect",
                    "Минимальный effect_f по горизонтам, ₽",
                    "min_H effect_f",
                ),
                "flags": _c(
                    "flags",
                    "agreement_control_gt_model и/или negative_itt",
                    "gap_pp&gt;0 → agreement_control_gt_model; "
                    "effect_f&lt;0 → negative_itt",
                ),
            },
            rows=[
                "Пустая таблица означает, что таких филиалов нет.",
            ],
        )
    }
    {
        _formula(
            "95% CI: двухчастный bootstrap",
            [
                (
                    "1) ретро incident-level строки resample → "
                    "пересчёт p_U, k_U, m_U, e_U;",
                    "Случайно пересобираем ретро-строки (с возвращением) "
                    "и заново считаем терминальные коэффициенты — "
                    "учитываем их неопределённость.",
                ),
                (
                    "2) текущая витрина resample кластерами "
                    "по НомерИнцидент → пересчёт Y и ITT;",
                    "Пересобираем текущие инциденты целиком "
                    "(кластер = инцидент), "
                    "пересчитываем Yult и стратифицированный effect(H).",
                ),
                (
                    "CI = 2.5% и 97.5% квантили bootstrap effect(H).",
                    "Интервал, в котором лежит 95% пересчитанных эффектов; "
                    "если содержит 0 — экономия статистически "
                    "не подтверждена.",
                ),
            ],
            f"ITT: запрошено {result.bootstrap_iterations} итераций. "
            f"Сценарий 100% compliance: "
            f"{result.bootstrap_compliance_iterations} итераций. "
            "Bootstrap параллелится (bootstrap_n_jobs); прогресс — в tqdm.",
            symbols=[
                (
                    "bootstrap",
                    "многократный пересчёт на случайных выборках "
                    "с возвращением",
                ),
                ("effect(H)", "тот же стратифицированный ITT, что в §1"),
                ("CI", "доверительный интервал (здесь — процентильный 95%)"),
            ],
        )
    }
  </div>

  <h2>8. Рекомендованные доплаты и факт оплаты</h2>
  <div class="card">
    <p><b>Доплата</b> = <code>Иные затраты</code> + <code>Разница_СТОА_ЕМР</code>
    (обе части уже входят в <code>Выплата</code> / <code>СуммаПлатежа</code>; у
    соглашений из классов Разница = 0). <code>ЕМР+20</code> и
    <code>Лимит директора</code> — рекомендации из витрины (факт может быть
    меньше) и в доплату повторно не добавляются; ремонтные убытки в классы
    инструментов не входят, их Разница_СТОА_ЕМР входит в Доплату, а остаток
    ПСР в Yult = 0 (суды и ФУ по ремонту не прогнозируются).
    Признак применения инструмента — класс модель/модель + правила/правила/
    правила или фактическая доплата &gt; 0, контроль с доплатой относится к
    правилам (сценарий 3.4).
    Отдельно — объём <code>Сумма рекомендованная к доплате по модели</code>
    (из первого вызванного убытка инцидента, не сумма) и факт кассы:
    <b>СуммаПлатежа &gt; 0</b>. Описание, не ITT.</p>
  {
        _table(
            result.recommended_extra_summary,
            columns={
                "segment": _c(
                    "segment",
                    "control / model / model_result_1 (риск) / model_result_0",
                ),
                "n": _c("n", "Число инцидентов в сегменте"),
                "sum_extra_payout": _c(
                    "Σ Доплата",
                    "Сумма фактических доплат: Иные затраты + "
                    "Разница_СТОА_ЕМР, ₽",
                    "Σ Доплата",
                ),
                "sum_other_costs": _c(
                    "Σ Иные затраты",
                    "Сумма фактических доплат (инструмент/правила), ₽",
                    "Σ Иные затраты",
                ),
                "n_recommended_gt0": _c(
                    "n рек.>0",
                    "Инциденты с рекомендованной доплатой &gt; 0",
                ),
                "sum_recommended_extra": _c(
                    "Σ рек.",
                    "Сумма рекомендованных доплат, ₽",
                    "Σ Сумма рекомендованная к доплате по модели",
                ),
                "n_paid_gt0": _c(
                    "n paid>0",
                    "Инциденты с СуммаПлатежа &gt; 0 (факт оплаты)",
                ),
                "share_paid_gt0": _c(
                    "paid %",
                    "Доля инцидентов с СуммаПлатежа &gt; 0, %",
                    "100 × mean(СуммаПлатежа &gt; 0)",
                ),
                "n_recommended_and_paid": _c(
                    "n рек.∩paid",
                    "Рекомендация &gt; 0 и СуммаПлатежа &gt; 0",
                ),
                "sum_recommended_paid": _c(
                    "Σ рек. paid",
                    "Σ рекомендации на инцидентах с СуммаПлатежа &gt; 0, ₽",
                ),
                "sum_recommended_unpaid": _c(
                    "Σ рек. unpaid",
                    "Σ рекомендации на инцидентах с СуммаПлатежа = 0, ₽",
                ),
                "descriptive_only": _c(
                    "desc only",
                    "true: только описание, не causal effect",
                ),
            },
            rows=[
                "control — Result=−100; model — Result∈{0,1}.",
                "model_result_1 — model с Result=1 "
                "(флаг риска / рекомендация).",
                "model_result_0 — model с Result=0.",
                "Σ Доплата = Иные затраты + Разница_СТОА_ЕМР; "
                "Σ Иные затраты — только колонка «Иные затраты». "
                "Флаг «Выплата по модели» не используется.",
            ],
            notes=[
                "У control Иные затраты > 0 — доплаты по правилам (3.4).",
                "Не интерпретировать Σ рек. / Σ Доплата как экономию ITT.",
            ],
        )
    }
  </div>

  <h2>8b. Mean / median выплат и Иные затраты</h2>
  <div class="card">
    <p><code>СуммаПлатежа</code> — по всем инцидентам группы.
    <code>Иные затраты</code> — фактическая доплата среди инцидентов
    <b>Иные затраты &gt; 0</b> (часть control — правила, сценарий 3.4).</p>
    {
        _table(
            result.payment_descriptives,
            columns={
                "metric": _c("metric", "СуммаПлатежа или Иные затраты"),
                "segment": _c("segment", "control / model / all"),
                "filter": _c("filter", "Условие отбора строк"),
                "n": _c("n", "Число инцидентов"),
                "mean": _c("mean", "Среднее, ₽"),
                "median": _c("median", "Медиана, ₽"),
            },
            rows=[
                "СуммаПлатежа: filter=all, сегменты control и model.",
                "Иные затраты: filter=Иные затраты > 0; control, model и all.",
            ],
        )
    }
  </div>

  <h2>8c. Рост N для CI без нуля</h2>
  <div class="card">
    <p>Приближение: полуширина 95% CI сжимается как 1/√k при росте выборки в k раз
    (тот же ITT на инцидент и та же доля model/control).</p>
    {
        _table(
            result.sample_size_guidance,
            columns={
                "horizon": _c("H", "Горизонт ITT"),
                "n_current": _c("N now", "Текущее число eligible-инцидентов"),
                "effect_per_case": _c("ITT", "Точечный ITT, ₽/инцидент"),
                "ci_low": _c("CI low", "Нижняя граница 95% CI"),
                "ci_high": _c("CI high", "Верхняя граница 95% CI"),
                "ci_halfwidth": _c("half", "(CI high − CI low) / 2"),
                "already_excludes_0": _c("CI>0?", "true, если ci_low > 0"),
                "n_multiplier": _c(
                    "k",
                    "Во сколько раз вырастить N",
                    "(half / effect)^2",
                ),
                "n_needed": _c("N need", "N_current × k"),
                "note": _c("note", "Пояснение / ограничение"),
            },
            notes=[
                "Если точечный ITT ≤ 0, "
                "рост N сам по себе не выведет CI выше 0.",
            ],
        )
    }
  </div>

  <h2>9. Non-compliance</h2>
  <div class="card">
    <h3>A. As-complied — только описательная диагностика (Yult)</h3>
    <p>Сравнение внутри model и <code>РезультатПроверки=1</code> по Yult.
    Не является причинным эффектом.</p>
    {
        _table(
            result.compliance_a,
            columns={
                "horizon": _c("H", "Только ult"),
                "compliance": _c("compliance", "complied или not_complied"),
                "n": _c("n", "Число инцидентов"),
                "agreement_share": _c(
                    "agr %",
                    "Доля соглашений внутри группы, %",
                ),
                "mean_cost": _c(
                    "mean Yult",
                    "Средний Yult, ₽/инцидент",
                    "mean(Yult | compliance)",
                ),
                "descriptive_only": _c(
                    "desc only",
                    "true: только описание, не causal effect",
                ),
            },
            rows=[
                "complied — model_rec: Result=1, рекомендация > 0 "
                "и Иные затраты > 0",
                "not_complied — model_rec = 0",
                "База: model и РезультатПроверки=1.",
            ],
        )
    }
    <h3>B. Механический сценарий 100% исполнения</h3>
    {
        _formula(
            "Контракт сценария",
            [
                (
                    "<b>forced_extra<sub>i</sub></b> = "
                    "рекомендованная доплата, если "
                    "model, result=1 и model_rec=0; иначе 0",
                    "Доплата, которую «доначисляем» в сценарии тем, "
                    "кому модель рекомендовала платить, "
                    "а по факту не выплатили.",
                ),
                (
                    "<b>paid_100<sub>i</sub></b> = "
                    "СуммаПлатежа<sub>i</sub> + forced_extra<sub>i</sub>",
                    "Касса в сценарии 100% исполнения: "
                    "факт + вынужденная доплата.",
                ),
                (
                    "для всех model/result=1: q<sub>i</sub>=7%; "
                    "затем Yult_100",
                    "Всем рисковым model-инцидентам ставим остаток ПСР "
                    "как при соглашении "
                    "и считаем исход Yult_100 по той же схеме, что Yult.",
                ),
                (
                    "<b>effect_100</b> = stratified mean(control actual) − "
                    "mean(model scenario)",
                    "Сценарный ITT: факт ручейка минус сценарий модели, "
                    "снова со стратификацией по филиалу.",
                ),
            ],
            "Сценарная механика, не LATE/IV. "
            "CI — отдельный bootstrap на Yult_100.",
            symbols=[
                (
                    "Yult_100",
                    "Yult в сценарии «всегда исполняли рекомендацию»",
                ),
                ("effect_100", "ITT этого сценария, ₽/инцидент"),
                ("result=1", "модель ответила «есть ПСР» / риск"),
                (
                    "model_rec=0",
                    "рекомендация не исполнена: нет model_rec "
                    "(в т.ч. Иные затраты = 0 или результат≠1)",
                ),
            ],
        )
    }
    {
        _table(
            result.compliance_b,
            columns={
                "horizon": _c("H", "Горизонт сценария 100% compliance"),
                "effect_per_case": _c(
                    "ITT_100",
                    "Сценарный ITT: control actual − model scenario, "
                    "₽/инцидент",
                    "Σ_f w_f · (mean_c actual − mean_m scenario)",
                ),
                "unstratified_effect": _c(
                    "ITT_100 без страт",
                    "Та же разность без стратификации, ₽/инцидент",
                    "mean(control actual) − mean(model scenario)",
                ),
                "n_weighted": _c(
                    "N", "Сумма весов филиалов (eligible-инциденты)"
                ),
                "n_filials": _c("филиалы", "Число филиалов в расчёте"),
                "ci_low": _c("CI low", "2.5% квантиль bootstrap сценария, ₽"),
                "ci_high": _c(
                    "CI high", "97.5% квантиль bootstrap сценария, ₽"
                ),
                "n_bootstrap": _c(
                    "n boot", "Число успешных bootstrap-повторений"
                ),
                "scenario": _c("scenario", "Описание сценария"),
            },
            rows=[
                "Одна строка на горизонт сценария 100% исполнения.",
            ],
        )
    }
  </div>

  <h2>10. Чувствительность</h2>
  <div class="card">
    <p>Сетка: r ∈ {{8%,12%,16%}} и остаток после соглашения q ∈ {{0%,7%,15%}}.</p>
    {
        _table(
            result.sensitivity,
            columns={
                "discount_rate": _c("r", "Ставка дисконтирования"),
                "residual_share": _c("q", "Остаток ПСР после соглашения"),
                "horizon": _c("H", "Горизонт"),
                "effect_per_case": _c(
                    "ITT",
                    "ITT на инцидент при этих (r, q), ₽",
                    "stratified ITT(YH | r, q)",
                ),
            },
            rows=[
                "Каждая строка — одна комбинация (r, q, горизонт).",
            ],
        )
    }
  </div>

  <h2>11. Сезонный годовой эффект и сеть</h2>
  <div class="card">
    {
        _formula(
            "Экстраполяция потока",
            [
                (
                    "<b>s<sub>m,P</sub></b> = "
                    "средняя доля месяца m в годовом pilot-потоке ретро",
                    "Какую долю годового потока пилота обычно даёт месяц m "
                    "(сезонность по ретро).",
                ),
                (
                    "<b>coverage<sub>m</sub></b> = "
                    "доля дней месяца m, попавших в окно мониторинга",
                    "Насколько месяц m уже «закрыт» текущим окном пилота "
                    "(0…1).",
                ),
                (
                    "<b>seasonal_exposure</b> = "
                    "Σ<sub>m</sub> coverage<sub>m</sub>×s<sub>m,P</sub>",
                    "Какую долю типичного года мы уже увидели "
                    "с учётом сезонности.",
                ),
                (
                    "<b>N_obs</b> = число eligible current (model+control)",
                    "Размер окна обоих рукавов; нужен для share и N_year.",
                ),
                (
                    "<b>N_model_obs</b> = число eligible ∩ model в окне",
                    "Масштаб эффекта на период: только рукав model.",
                ),
                (
                    "<b>N_pilot_eligible_year</b> = N_obs / seasonal_exposure",
                    "Оценка годового потока eligible "
                    "на тех же пилотных филиалах.",
                ),
                (
                    "<b>N_model_year_cur</b> = "
                    "share_model × N_pilot_eligible_year",
                    "Годовой объём model при текущей доле (~50/50).",
                ),
                (
                    "<b>network_multiplier</b> = "
                    "1 + volume_ratio_NP×risk_ratio_NP",
                    "Во сколько раз больше станет эффект, "
                    "если тот же ITT на инцидент перенести на nonpilot "
                    "(объём × относительная тяжесть ПСР).",
                ),
                (
                    "<b>annual_window</b> = effect_per_case × N_model_obs",
                    "Экономия за окно от назначенных в model.",
                ),
                (
                    "<b>annual_network_current</b> = effect_per_case × "
                    "N_model_year_cur × network_multiplier",
                    "Годовой эффект все филиалы (50/50).",
                ),
                (
                    "<b>annual_network_full</b> = effect_per_case × "
                    "N_pilot_eligible_year × network_multiplier",
                    "Годовой эффект все филиалы (100%).",
                ),
                (
                    "<b>annual CI</b> = [ci_low, ci_high] × тот же масштаб N",
                    "Линейный перенос bootstrap CI с уровня инцидента.",
                ),
            ],
            "Горизонт Yult не умножается на 365/30: "
            "масштабируется число новых убытков. "
            "CI годового эффекта — линейный перенос bootstrap CI "
            "с уровня убытка.",
            symbols=[
                ("m", "месяц года (1…12)"),
                ("P", "pilot (ретро/мониторинг пилотных филиалов)"),
                ("NP", "nonpilot (остальные филиалы сети)"),
                ("effect_per_case", "ITT Yult на один инцидент, ₽"),
                ("volume_ratio_NP", "отношение объёма nonpilot к pilot"),
                (
                    "risk_ratio_NP",
                    "отношение средней тяжести ПСР nonpilot к pilot",
                ),
            ],
        )
    }
    <h3>Зачем сезонность и откуда берутся числа</h3>
    <p>Нужно ответить: «в окне набралось N_obs убытков за неполный год;
    сколько ждать за полный типичный год?» Это <b>число убытков</b>, не сумма выплат.
    Эффект денег = ITT × число <b>model</b>-кейсов на выбранном горизонте.</p>
    <ul>
      <li><b>s<sub>m</sub></b> — из ретро-пилота по дате
      (<code>PAYMENT_ORDER_DATE_TIME</code> / fallback), доля строк месяца в годе.</li>
      <li><b>coverage<sub>m</sub></b> — по мониторингу <code>ДатаЗаявления</code>
      (<code>_application_date</code>): какая часть месяца попала в окно.</li>
      <li><b>seasonal_exposure</b> — какую долю типичного года мы уже увидели.</li>
      <li><b>N_pilot_eligible_year</b> — годовой поток eligible = N_obs / exposure.</li>
      <li><b>risk_ratio</b> — уже по деньгам <code>TARGET_FREQ_AMOUNT</code> (для сети).</li>
    </ul>
        <div class="formula">
      <b>Пример</b>
      <div class="eq">N_obs = 2 500, N_model_obs = 1 250, seasonal_exposure = 0.25 →
      N_year = 10 000, N_model_cur = 5 000</div>
      <div class="eq">effect = 4 694, network_multiplier = 2.5 →
      annual_window = 4 694 × 1 250;
      annual_network_current = 4 694 × 5 000 × 2.5;
      annual_network_full = 4 694 × 10 000 × 2.5</div>
      <div class="note">Если окно попало в «лёгкие» месяцы, exposure меньше и
      годовой поток выше при том же N_obs — поэтому и нужна сезонная поправка.</div>
        </div>
    <h3>Сезонные доли и покрытие текущего окна</h3>
    {
        _table(
            result.seasonality,
            columns={
                "month": _c("месяц", "Календарный месяц 1–12"),
                "retro_share": _c(
                    "s_m",
                    "Средняя доля месяца в годовом pilot-потоке ретро",
                    "доля строк месяца m в ретро-пилоте",
                ),
                "observed_coverage": _c(
                    "coverage",
                    "Покрытие месяца текущим окном (0–1+)",
                    "доля дней месяца m в окне мониторинга",
                ),
                "exposure_contribution": _c(
                    "вклад",
                    "Вклад месяца в seasonal_exposure",
                    "coverage_m × s_m",
                ),
            },
            rows=[
                "Одна строка на календарный месяц.",
            ],
        )
    }
    {_annual_scenarios_section(result)}
  </div>

  <h2>12. Ограничения</h2>
  <div class="card">
    <ul>
      <li><b>ITT</b> — эффект назначения в model-поток, включая фактический non-compliance.</li>
      <li><b>Yult</b> — paid + уже выплаченный ПСР + модельный NPV остатка;
      хвост сверх факта — не дозревший горизонт.</li>
      <li>Терминальные priors не содержат отдельного 365-таргета вызревания.</li>
      <li>В мониторинге OD — <code>СуммаОсновногоДолгаЗаявлено</code>, а k_U
      калибруется на <code>RECOVEREDMAINDEBT_LAST_INST_SUM</code>.</li>
      <li>7% — экспертное допущение; midpoint — упрощение времени будущего хвоста.</li>
      <li>Сетевой масштаб — сценарий, не рандомизированная оценка для nonpilot.</li>
      <li>CI годового эффекта — линейный перенос CI с уровня убытка; отдельный
      bootstrap годового масштаба не считается.</li>
    </ul>
  </div>
    </div>
</body>
</html>
"""  # noqa: E501


def _fmt_days(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{float(value):,.0f}".replace(",", " ")


def _fmt_million(value: Any) -> str:
    """Сумма в млн ₽ для бизнес-заключения."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    mln = float(value) / 1_000_000.0
    return f"{mln:,.2f}".replace(",", " ")


def _fmt_pct_or_dash(value: Any) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    try:
        if pd.isna(value):
            return "—"
    except (TypeError, ValueError):
        pass
    return f"{float(value):.1f}"


def _funnel_stage(
    funnel: pd.DataFrame | None, stage_substr: str
) -> dict[str, Any]:
    """Первая строка воронки, у которой stage содержит подстроку."""
    empty = {"n": 0, "share_of_base_pct": np.nan}
    if funnel is None or getattr(funnel, "empty", True):
        return empty
    match = funnel.loc[
        funnel["stage"].astype(str).str.contains(stage_substr, regex=False)
    ]
    if match.empty:
        return empty
    return match.iloc[0].to_dict()


def _funnel_money_stage(
    money: pd.DataFrame | None, stage_substr: str
) -> dict[str, Any]:
    empty = {
        "n": 0,
        "mean_paid": np.nan,
        "sum_paid": 0.0,
        "sum_recommended": 0.0,
        "sum_extra_payout": 0.0,
        "sum_recommended_used": 0.0,
        "sum_over_recommended": 0.0,
    }
    if money is None or getattr(money, "empty", True):
        return empty
    match = money.loc[
        money["stage"].astype(str).str.contains(stage_substr, regex=False)
    ]
    if match.empty:
        return empty
    return match.iloc[0].to_dict()


def _path_count(paths: pd.DataFrame | None, segment: str, column: str) -> str:
    if (
        paths is None
        or segment not in paths.index
        or column not in paths.columns
    ):
        return "—"
    value = paths.loc[segment, column]
    if pd.isna(value):
        return "—"
    return f"{int(value)}"


def _path_pct(paths: pd.DataFrame | None, segment: str, column: str) -> str:
    if (
        paths is None
        or segment not in paths.index
        or column not in paths.columns
    ):
        return "—"
    value = paths.loc[segment, column]
    if pd.isna(value):
        return "—"
    return f"{float(value):.1f}%"


def _extra_row(summary: pd.DataFrame | None, segment: str) -> dict[str, Any]:
    empty = {
        "n": 0,
        "sum_recommended_extra": 0.0,
        "sum_other_costs": 0.0,
        "sum_repair_overpay": 0.0,
        "sum_extra_payout": 0.0,
        "n_recommended_gt0": 0,
        "n_paid_gt0": 0,
        "sum_recommended_paid": 0.0,
        "sum_recommended_unpaid": 0.0,
    }
    if summary is None or summary.empty or "segment" not in summary.columns:
        return empty
    part = summary.loc[summary["segment"].eq(segment)]
    if part.empty:
        return empty
    return part.iloc[0].to_dict()


def _pay_desc_row(
    summary: pd.DataFrame | None,
    *,
    metric: str,
    segment: str,
) -> dict[str, Any]:
    empty = {"n": 0, "mean": np.nan, "median": np.nan}
    if summary is None or summary.empty:
        return empty
    part = summary.loc[
        summary["metric"].astype(str).eq(metric)
        & summary["segment"].astype(str).eq(segment)
    ]
    if part.empty:
        return empty
    return part.iloc[0].to_dict()


def _fmt_money_or_dash(value: Any) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return format_money(float(value))


def build_conclusion_body_from_result(
    result: MonitoringEffectResult,
    *,
    development_lags: pd.DataFrame | None = None,
) -> str:
    """Финальное бизнес-заключение: ручеек vs модель, доплаты, пути, год."""
    _ = development_lags  # лаги остаются в полном report; conclusion — кратко
    effects = result.effect_summary.set_index("horizon")
    annual = result.annual_summary.set_index("horizon")
    quality = result.data_quality.set_index("metric")["value"].to_dict()
    paths = (
        result.path_shares.set_index("segment")
        if not result.path_shares.empty
        else None
    )
    extras = getattr(result, "recommended_extra_summary", None)
    pay_desc = getattr(result, "payment_descriptives", None)
    size_guide = getattr(result, "sample_size_guidance", None)

    def _eff(horizon: str) -> tuple[float, float, float]:
        return (
            float(effects.loc[horizon, "effect_per_case"]),
            float(effects.loc[horizon, "ci_low"]),
            float(effects.loc[horizon, "ci_high"]),
        )

    e_y, lo_y, hi_y = _eff("ult")
    ann_ult = annual.loc["ult"]
    n_model_year = float(ann_ult.get("N_pilot_model_year_current", np.nan))

    n_rows = int(quality.get("n_rows", len(result.frame)))
    n_c = int(quality.get("n_control", 0))
    n_m = int(quality.get("n_model", 0))
    n_fil = int(quality.get("n_filials", 0))
    obs_start = quality.get("observation_start", "?")
    obs_end = quality.get("observation_end", "?")

    # 1) окно: только рукав model (не весь N_obs)
    if "annual_window" in ann_ult.index and pd.notna(ann_ult["annual_window"]):
        save_window = float(ann_ult["annual_window"])
        save_window_lo = float(ann_ult.get("annual_window_ci_low", lo_y * n_m))
        save_window_hi = float(
            ann_ult.get("annual_window_ci_high", hi_y * n_m)
        )
    else:
        save_window = e_y * n_m
        save_window_lo = lo_y * n_m
        save_window_hi = hi_y * n_m
    # 2) год пилот при текущей доле model (~50/50)
    if "annual_pilot_current" in ann_ult.index and pd.notna(
        ann_ult["annual_pilot_current"]
    ):
        save_year = float(ann_ult["annual_pilot_current"])
        # CI года ~50%: линейный перенос с /инцидент на N_model_cur
        save_year_lo = (
            lo_y * n_model_year if np.isfinite(n_model_year) else np.nan
        )
        save_year_hi = (
            hi_y * n_model_year if np.isfinite(n_model_year) else np.nan
        )
    else:
        save_year = float(ann_ult["annual_pilot_full"])
        save_year_lo = float(ann_ult["annual_pilot_full_ci_low"])
        save_year_hi = float(ann_ult["annual_pilot_full_ci_high"])
        n_model_year = float(ann_ult["N_pilot_eligible_year"])

    ctrl_x = _extra_row(extras, "control")
    model_x = _extra_row(extras, "model")
    model1_x = _extra_row(extras, "model_result_1")

    paid_c = _pay_desc_row(pay_desc, metric="СуммаПлатежа", segment="control")
    paid_m = _pay_desc_row(pay_desc, metric="СуммаПлатежа", segment="model")
    extra_c = _pay_desc_row(pay_desc, metric="Иные затраты", segment="control")
    extra_m = _pay_desc_row(pay_desc, metric="Иные затраты", segment="model")
    extra_all = _pay_desc_row(pay_desc, metric="Иные затраты", segment="all")

    size_html = ""
    if size_guide is not None and not size_guide.empty:
        sg = size_guide.iloc[0].to_dict()
        already = bool(sg.get("already_excludes_0"))
        mult = sg.get("n_multiplier")
        n_need = sg.get("n_needed")
        n_cur = sg.get("n_current")
        if already:
            size_body = (
                f"Текущий N ≈ {_fmt_days(n_cur)}: 95% CI уже выше 0 — "
                "дополнительный рост выборки по этому критерию не нужен."
            )
        elif pd.notna(mult) and float(mult) > 0:
            size_body = (
                f"Чтобы 95% CI ITT не содержал 0 "
                f"при том же эффекте на инцидент, "
                f"нужно увеличить N примерно в <b>{float(mult):.1f}×</b> "
                f"(с ≈ {_fmt_days(n_cur)} до ≈ {_fmt_days(n_need)} "
                f"инцидентов). "
                "Приближение: полуширина CI сжимается как 1/√N."
            )
        else:
            size_body = escape(str(sg.get("note", "—")))
        size_html = f"""
  <div class="card">
    <h3>Сколько нужно N для более точной оценки</h3>
    <p class="muted">Критерий: нижняя граница 95% CI ITT_Yult &gt; 0
    (доля model/control как сейчас).</p>
    <p>{size_body}</p>
  </div>
"""

    agr_c = _path_pct(paths, "control", "agreement_share")
    agr_m = _path_pct(paths, "model", "agreement_share")
    pret_c = _path_pct(paths, "control", "pretension_share")
    pret_m = _path_pct(paths, "model", "pretension_share")
    n_agr_c = _path_count(paths, "control", "n_agreement")
    n_agr_m = _path_count(paths, "model", "n_agreement")
    n_pret_c = _path_count(paths, "control", "n_pretension")
    n_pret_m = _path_count(paths, "model", "n_pretension")
    n_fu_c = _path_count(paths, "control", "n_fu")
    n_fu_m = _path_count(paths, "model", "n_fu")
    n_court_c = _path_count(paths, "control", "n_court")
    n_court_m = _path_count(paths, "model", "n_court")
    fu_c = _path_pct(paths, "control", "fu_incident_share")
    fu_m = _path_pct(paths, "model", "fu_incident_share")
    court_c = _path_pct(paths, "control", "court_incident_share")
    court_m = _path_pct(paths, "model", "court_incident_share")
    lift_agr = _path_pct(paths, "lift_pp (model - control)", "agreement_share")
    lift_pret = _path_pct(
        paths, "lift_pp (model - control)", "pretension_share"
    )
    if paths is not None:
        lift_idx = [
            i
            for i in paths.index.astype(str)
            if "lift_pp" in i and "model" in i
        ]
        if lift_idx:
            lift_agr = _path_pct(paths, lift_idx[0], "agreement_share")
            lift_pret = _path_pct(paths, lift_idx[0], "pretension_share")

    funnel = getattr(result, "agreement_funnel", None)
    funnel_money = getattr(result, "agreement_funnel_money", None)
    f_all = _funnel_stage(funnel, "все заявленные")
    f_ord = _funnel_stage(funnel, "обычное соглашение")
    f_top = _funnel_stage(funnel, "соглашение с доплатой")
    f_no = _funnel_stage(funnel, "без соглашения")
    f_g2 = _funnel_stage(funnel, "без обычного соглашения (группа 2)")
    f_call = _funnel_stage(funnel, "группа 2 · вызывали модель")
    f_nocall = _funnel_stage(funnel, "группа 2 · не вызывали модель")
    f_a100 = _funnel_stage(funnel, "ответ −100")
    f_a0 = _funnel_stage(funnel, "ответ 0 (нет ПСР)")
    f_a1 = _funnel_stage(funnel, "ответ 1 (есть ПСР)")
    m_ord = _funnel_money_stage(funnel_money, "обычное соглашение")
    m_top = _funnel_money_stage(funnel_money, "соглашение с доплатой")
    m_no = _funnel_money_stage(funnel_money, "без соглашения")

    confirmed = lo_y > 0
    ci_note = (
        "95% CI выше 0 — направление подтверждено"
        if confirmed
        else (
            "95% CI проходит через 0 — точечная экономия есть, "
            "статистически не подтверждена"
        )
    )

    return f"""
  <div class="card">
    <p class="sub" style="margin:0">Для филиалов пилота, за период пилота
    (<b>{escape(str(obs_start))}</b> … <b>{escape(str(obs_end))}</b>;
    {n_fil} филиалов; {n_rows} инцидентов:
    ручеек {n_c} / модель {n_m})</p>
  </div>

  <div class="card">
    <h3>Цель</h3>
    <p>Снижение ПСР-расходов относительно <b>ручейка</b>;
    увеличение доли соглашений относительно ручейка;
    снижение конверсии в претензии относительно ручейка.</p>
  </div>

  <div class="card">
    <h3>Результаты</h3>

    <h4>Средние выплаты (СуммаПлатежа)</h4>
    <p class="muted">Касса на инцидент по группам назначения (ITT-база).</p>
    <table class="kv">
      <tr>
        <th>Ручеек</th>
        <td>mean <b>{_fmt_money_or_dash(paid_c.get("mean"))}</b> ₽ ·
        median <b>{_fmt_money_or_dash(paid_c.get("median"))}</b> ₽
        <small>(n={int(paid_c.get("n", 0))})</small></td>
      </tr>
      <tr>
        <th>Модель</th>
        <td>mean <b>{_fmt_money_or_dash(paid_m.get("mean"))}</b> ₽ ·
        median <b>{_fmt_money_or_dash(paid_m.get("median"))}</b> ₽
        <small>(n={int(paid_m.get("n", 0))})</small></td>
      </tr>
    </table>

    <h4>Иные затраты (Иные затраты &gt; 0)</h4>
    <p class="muted">Фактическая доплата по колонке <code>Иные затраты</code>
    среди инцидентов с <code>Иные затраты &gt; 0</code>.</p>
    <table class="kv">
      <tr>
        <th>Ручеек</th>
        <td>mean <b>{_fmt_money_or_dash(extra_c.get("mean"))}</b> ₽ ·
        median <b>{_fmt_money_or_dash(extra_c.get("median"))}</b> ₽
        <small>(n={int(extra_c.get("n", 0))})</small></td>
      </tr>
      <tr>
        <th>Модель</th>
        <td>mean <b>{_fmt_money_or_dash(extra_m.get("mean"))}</b> ₽ ·
        median <b>{_fmt_money_or_dash(extra_m.get("median"))}</b> ₽
        <small>(n={int(extra_m.get("n", 0))})</small></td>
      </tr>
      <tr>
        <th>Всего</th>
        <td>mean <b>{_fmt_money_or_dash(extra_all.get("mean"))}</b> ₽ ·
        median <b>{_fmt_money_or_dash(extra_all.get("median"))}</b> ₽
        <small>(n={int(extra_all.get("n", 0))})</small></td>
      </tr>
    </table>

    <h4>Сколько доплатили</h4>
    <p class="muted">Σ по всем инцидентам группы — <code>Доплата</code> =
    <code>Иные затраты</code> + <code>Разница_СТОА_ЕМР</code> (обе части уже
    внутри <code>Выплата</code>; у ремонтов остаток ПСР в Yult = 0).</p>
    <table class="kv">
      <tr>
        <th>Ручеек</th>
        <td>Σ Доплата: <b>{format_money(ctrl_x.get("sum_extra_payout", 0))}</b> ₽
        <small>(Иные {format_money(ctrl_x.get("sum_other_costs", 0))} +
        Разница_СТОА_ЕМР {format_money(ctrl_x.get("sum_repair_overpay", 0))})</small></td>
      </tr>
      <tr>
        <th>Модель</th>
        <td>Σ Доплата: <b>{format_money(model_x.get("sum_extra_payout", 0))}</b> ₽
        <small>(Иные {format_money(model_x.get("sum_other_costs", 0))} +
        Разница_СТОА_ЕМР {format_money(model_x.get("sum_repair_overpay", 0))})</small></td>
      </tr>
      <tr>
        <th>Из них Result=1</th>
        <td>Σ Доплата: <b>{format_money(model1_x.get("sum_extra_payout", 0))}</b> ₽
        <small>(Иные {format_money(model1_x.get("sum_other_costs", 0))} +
        Разница_СТОА_ЕМР {format_money(model1_x.get("sum_repair_overpay", 0))})</small></td>
      </tr>
    </table>

    <h4>Сколько потенциально экономим (ручеек − модель)</h4>
    <p class="muted">ITT на инцидент = mean(ручеек) − mean(модель), со стратификацией.
    <b>Yult</b> = paid + факт ПСР + NPV остатка хвоста (соглашение режет только остаток до 7%; для ремонта остаток 0).
    Плюс = экономия. {ci_note}.</p>
    <table class="kv">
      <tr>
        <th>ITT Yult / инцидент</th>
        <td><b>{format_money(e_y)}</b> ₽
        <small>(касса + факт ПСР + NPV остатка хвоста;
        95% CI: {format_money(lo_y)} … {format_money(hi_y)})</small></td>
      </tr>
    </table>

    <h4>Соглашения / претензии / ФУ / суд по потокам</h4>
    <p class="muted">Доля и число инцидентов (ручеек vs модель).</p>
    <table class="kv">
      <tr>
        <th>Соглашения</th>
        <td>ручеек {agr_c} ({n_agr_c} шт.) · модель {agr_m} ({n_agr_m} шт.) ·
        Δ {lift_agr} п.п.</td>
      </tr>
      <tr>
        <th>Претензии</th>
        <td>ручеек {pret_c} ({n_pret_c} шт.) · модель {pret_m} ({n_pret_m} шт.) ·
        Δ {lift_pret} п.п.</td>
      </tr>
      <tr>
        <th>ФУ</th>
        <td>ручеек {fu_c} ({n_fu_c} шт.) · модель {fu_m} ({n_fu_m} шт.)</td>
      </tr>
      <tr>
        <th>Суд</th>
        <td>ручеек {court_c} ({n_court_c} шт.) · модель {court_m} ({n_court_m} шт.)</td>
      </tr>
    </table>

    <h4>Воронка соглашений</h4>
    <p class="muted">Обычное соглашение = соглашение без доплаты
    (<code>Иные затраты = 0</code>). Группа 2 = все остальные. Подробные таблицы — в report §4b.</p>
    <table class="kv">
      <tr>
        <th>Всего инцидентов</th>
        <td><b>{int(f_all.get("n", 0))}</b></td>
      </tr>
      <tr>
        <th>Обычное соглашение</th>
        <td><b>{int(f_ord.get("n", 0))}</b>
        <small>({_fmt_pct_or_dash(f_ord.get("share_of_base_pct"))}% ·
        mean выплата {_fmt_money_or_dash(m_ord.get("mean_paid"))} ₽ ·
        Σ {_fmt_money_or_dash(m_ord.get("sum_paid"))} ₽)</small></td>
      </tr>
      <tr>
        <th>Соглашение с доплатой</th>
        <td><b>{int(f_top.get("n", 0))}</b>
        <small>({_fmt_pct_or_dash(f_top.get("share_of_base_pct"))}% ·
        Σ доплата {_fmt_money_or_dash(m_top.get("sum_extra_payout"))} ₽ ·
        из рек. {_fmt_money_or_dash(m_top.get("sum_recommended_used"))} ·
        сверх {_fmt_money_or_dash(m_top.get("sum_over_recommended"))})</small></td>
      </tr>
      <tr>
        <th>Без соглашения</th>
        <td><b>{int(f_no.get("n", 0))}</b>
        <small>({_fmt_pct_or_dash(f_no.get("share_of_base_pct"))}% ·
        mean {_fmt_money_or_dash(m_no.get("mean_paid"))} ₽ ·
        Σ {_fmt_money_or_dash(m_no.get("sum_paid"))} ₽)</small></td>
      </tr>
      <tr>
        <th>Группа 2 (без обычного соглашения)</th>
        <td><b>{int(f_g2.get("n", 0))}</b>
        <small>({_fmt_pct_or_dash(f_g2.get("share_of_base_pct"))}% от всех)</small></td>
      </tr>
      <tr>
        <th>Из группы 2: вызов модели</th>
        <td>вызывали <b>{int(f_call.get("n", 0))}</b>
        ({_fmt_pct_or_dash(f_call.get("share_of_base_pct"))}%) ·
        не вызывали <b>{int(f_nocall.get("n", 0))}</b>
        ({_fmt_pct_or_dash(f_nocall.get("share_of_base_pct"))}%)</td>
      </tr>
      <tr>
        <th>Где вызывали — ответы</th>
        <td>−100: <b>{int(f_a100.get("n", 0))}</b>
        ({_fmt_pct_or_dash(f_a100.get("share_of_base_pct"))}%) ·
        0: <b>{int(f_a0.get("n", 0))}</b>
        ({_fmt_pct_or_dash(f_a0.get("share_of_base_pct"))}%) ·
        1: <b>{int(f_a1.get("n", 0))}</b>
        ({_fmt_pct_or_dash(f_a1.get("share_of_base_pct"))}%)</td>
      </tr>
    </table>
  </div>

  <div class="card">
    <h3>Финрез (Yult = касса + факт ПСР + остаток хвоста)</h3>
    <p class="muted">Два масштаба одного ITT на инцидент. Умножаем только на
    рукав <b>model</b> (не на весь N_obs). Пункт 2 — экстраполяция при текущей
    доле model (~50/50), не «весь поток в модель».</p>
    <table class="kv">
      <tr>
        <th>1. Текущий объём (окно, только model)</th>
        <td><span class="million">{_fmt_million(save_window)} млн ₽</span>
        <small>= ITT_Yult × {n_m} model-инцидентов окна
        (из {n_rows} eligible);
        95% CI: {_fmt_million(save_window_lo)} … {_fmt_million(save_window_hi)} млн</small></td>
      </tr>
      <tr>
        <th>2. Годовой эффект на пилоте 50/50</th>
        <td><span class="million">{_fmt_million(save_year)} млн ₽</span>
        <small>= ITT_Yult × N_model_year ≈ {n_model_year:,.0f}
        (share_model × N_year, сезонная экстраполяция);
        95% CI: {_fmt_million(save_year_lo)} … {_fmt_million(save_year_hi)} млн</small></td>
      </tr>
    </table>
  </div>
{size_html}
  <div class="card">
    <h3>Как читать</h3>
    <ul>
      <li><b>Ручеек</b> = Result=−100; <b>модель</b> = Result∈{{0,1}}.</li>
      <li><b>Yult</b> — paid (касса) + уже выплаченные претензия/ФУ/суд
      + NPV ещё не дозревшего хвоста
      (ретро p_U/k_U/m_U/e_U минус факт; при соглашении от ретро берётся 7%;
      для ремонта остаток 0).</li>
      <li>Пункт финреза 2 — сценарий «продолжаем ~50/50 на год»; сеть / 100%
      потока / compliance — в report §11. Обещать как факт нельзя, пока CI
      через 0.</li>
    </ul>
  </div>
"""  # noqa: E501


def build_conclusion_html(
    *,
    source_label: str = "[OISUU_report].[dbo].[ВитринаСутяжность]",
    ready: bool = False,
    body_html: str | None = None,
    plan_name: str = PLAN_FILENAME,
    report_name: str = REPORT_FILENAME,
    conclusion_name: str = CONCLUSION_FILENAME,
) -> str:
    """HTML №3: заключение. Пока заготовка, пока не прислан файл №2."""
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    if ready and body_html:
        content = body_html
    else:
        content = f"""
<div class="card">
  <div class="warning">Заключение ещё не заполнено.</div>
  <p>После проверки файла <code>{escape(report_name)}</code> пришлите его
  как «файл №2» — по нему будет подготовлено краткое бизнес-заключение:</p>
  <ul>
    <li>есть ли подтверждённая экономия;</li>
    <li>что означают Yфакт / Yult;</li>
    <li>какой годовой сценарий можно и нельзя обещать;</li>
    <li>какие риски и следующие шаги.</li>
  </ul>
</div>
"""
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Заключение: ручеек vs модель</title>
  <style>{_CSS}</style>
</head>
<body>
<div class="page">
  <h1>Заключение: ручеек vs модель</h1>
  <p class="sub">Сформировано {escape(generated)} · версия {FORMULA_VERSION} ·
  источник <code>{escape(source_label)}</code> ·
  файл <code>{escape(conclusion_name)}</code></p>
  {
        _nav(
            conclusion_name,
            plan_name=plan_name,
            report_name=report_name,
            conclusion_name=conclusion_name,
        )
    }
  {content}
</div>
</body>
</html>
"""


def _write(path: Path, html: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(line.rstrip() for line in html.splitlines()) + "\n",
        encoding="utf-8",
    )
    return path


def write_monitoring_html(
    result: MonitoringEffectResult,
    path: str | Path,
    *,
    source_label: str = "[OISUU_report].[dbo].[ВитринаСутяжность]",
    plan_name: str = PLAN_FILENAME,
    report_name: str = REPORT_FILENAME,
    conclusion_name: str = CONCLUSION_FILENAME,
) -> Path:
    """Записать HTML №2 расчёта."""
    return _write(
        Path(path),
        build_monitoring_html(
            result,
            source_label=source_label,
            plan_name=plan_name,
            report_name=report_name,
            conclusion_name=conclusion_name,
        ),
    )


def write_plan_html(
    path: str | Path,
    *,
    source_label: str = "[OISUU_report].[dbo].[ВитринаСутяжность]",
    plan_name: str = PLAN_FILENAME,
    report_name: str = REPORT_FILENAME,
    conclusion_name: str = CONCLUSION_FILENAME,
) -> Path:
    """Записать HTML №1 плана."""
    return _write(
        Path(path),
        build_plan_html(
            source_label=source_label,
            plan_name=plan_name,
            report_name=report_name,
            conclusion_name=conclusion_name,
        ),
    )


def write_conclusion_html(
    path: str | Path,
    *,
    source_label: str = "[OISUU_report].[dbo].[ВитринаСутяжность]",
    ready: bool = False,
    body_html: str | None = None,
    plan_name: str = PLAN_FILENAME,
    report_name: str = REPORT_FILENAME,
    conclusion_name: str = CONCLUSION_FILENAME,
) -> Path:
    """Записать HTML №3 заключения."""
    return _write(
        Path(path),
        build_conclusion_html(
            source_label=source_label,
            ready=ready,
            body_html=body_html,
            plan_name=plan_name,
            report_name=report_name,
            conclusion_name=conclusion_name,
        ),
    )


def write_all_monitoring_htmls(
    result: MonitoringEffectResult,
    data_dir: str | Path,
    *,
    source_label: str = "[OISUU_report].[dbo].[ВитринаСутяжность]",
    development_lags: pd.DataFrame | None = None,
    stamp: str | None = None,
    also_flat_dir: str | Path | None = None,
) -> tuple[Path, Path, Path, dict[str, str]]:
    """Записать report + conclusion в ``data_dir/<stamp>/``.

    План больше не пишется. Опционально копирует report/conclusion в
    ``also_flat_dir`` (например ``monitoring/data``).
    Возвращает (report, conclusion, report, names) — первый элемент = report
    для совместимости со старым ``plan, report, conclusion = ...``.
    """
    export_stamp = stamp or report_export_stamp()
    run_dir = export_run_dir(data_dir, export_stamp)
    names = dated_artifact_names(export_stamp)
    report = write_monitoring_html(
        result,
        run_dir / names["report"],
        source_label=source_label,
        plan_name=names["plan"],
        report_name=names["report"],
        conclusion_name=names["conclusion"],
    )
    conclusion = write_conclusion_html(
        run_dir / names["conclusion"],
        source_label=source_label,
        ready=True,
        body_html=build_conclusion_body_from_result(
            result,
            development_lags=development_lags,
        ),
        plan_name=names["plan"],
        report_name=names["report"],
        conclusion_name=names["conclusion"],
    )
    if also_flat_dir is not None:
        flat = Path(also_flat_dir)
        flat.mkdir(parents=True, exist_ok=True)
        write_monitoring_html(
            result,
            flat / REPORT_FILENAME,
            source_label=source_label,
        )
        write_conclusion_html(
            flat / CONCLUSION_FILENAME,
            source_label=source_label,
            ready=True,
            body_html=build_conclusion_body_from_result(
                result,
                development_lags=development_lags,
            ),
        )
    return report, conclusion, report, names


def write_error_html(
    error: Exception,
    path: str | Path,
    *,
    source_label: str,
    plan_name: str = PLAN_FILENAME,
    report_name: str = REPORT_FILENAME,
    conclusion_name: str = CONCLUSION_FILENAME,
) -> Path:
    """Записать диагностический HTML при остановке guard-проверкой."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"/><title>Ошибка расчёта</title>
<style>{_CSS}</style></head><body><div class="page">
<h1>Финансовый эффект не рассчитан</h1>
{
        _nav(
            report_name,
            plan_name=plan_name,
            report_name=report_name,
            conclusion_name=conclusion_name,
        )
    }
<p class="sub">Источник <code>{escape(source_label)}</code></p>
<div class="warning"><b>{escape(type(error).__name__)}</b>: {
        escape(str(error))
    }</div>
<p>Guard-проверка остановила расчёт, чтобы HTML не содержал недостоверный эффект.
Исправьте контракт/данные и сформируйте отчёт повторно.</p>
</div></body></html>"""  # noqa: E501
    return _write(destination, html)


__all__ = [
    "CONCLUSION_FILENAME",
    "FORMULA_VERSION",
    "INSTRUMENTS_FILENAME",
    "PLAN_FILENAME",
    "REPORT_FILENAME",
    "build_agreement_instruments_html",
    "build_conclusion_body_from_result",
    "build_conclusion_html",
    "build_monitoring_html",
    "build_plan_html",
    "dated_artifact_names",
    "export_run_dir",
    "report_export_stamp",
    "write_agreement_instruments_html",
    "write_all_monitoring_htmls",
    "write_conclusion_html",
    "write_error_html",
    "write_monitoring_html",
    "write_plan_html",
]
