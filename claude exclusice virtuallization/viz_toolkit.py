"""
viz_toolkit.py
==============
Professional matplotlib + seaborn visualizations for scikit-learn pipelines,
hyper-parameter tuning, model testing and reporting.

Built for the Predictive-Maintenance notebook (XGBoost + ColumnTransformer +
RandomizedSearchCV) but every function is generic for binary classification.

Typical use inside a notebook
-----------------------------
    from viz_toolkit import *
    set_theme()

    plot_pipeline_diagram(pipeline);
    plot_model_report(pipeline, X_test, y_test, title="Baseline XGBoost");
    plot_tuning_dashboard(random_search);
    build_pdf_report("reports/model_report.pdf")

Notes
-----
* Every plot function draws the figure, shows it, registers it for the PDF
  report and returns the Figure. End the notebook line with ``;`` so Jupyter
  does not display it a second time.
* Figures are saved as PNG into ``reports/figures`` (see ``configure``).
"""
from __future__ import annotations

import os
import textwrap
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import gaussian_kde, spearmanr
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
    roc_curve,
)

__all__ = [
    "PALETTE", "set_theme", "configure", "build_pdf_report",
    "plot_data_quality", "plot_feature_distributions", "plot_correlation",
    "plot_failure_scatter", "plot_split_summary",
    "plot_pipeline_diagram",
    "plot_model_report", "plot_feature_importance",
    "plot_permutation_importance", "plot_learning_curve", "plot_before_after",
    "plot_tuning_dashboard", "plot_param_effects",
    "plot_parallel_coordinates", "plot_param_heatmap",
    "prediction_summary", "plot_new_data_predictions",
]

# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
PALETTE = dict(
    ok="#2A9D8F",        # healthy / negative class
    fail="#E76F51",      # failure / positive class
    primary="#4F46E5",   # brand indigo
    accent="#F4A261",    # amber
    ink="#1E293B",       # main text
    muted="#64748B",     # secondary text
    grid="#E2E8F0",
    soft="#F8FAFC",
    card="#F1F5F9",
    low="#2A9D8F", medium="#F4A261", high="#E76F51",
)
CLASS_COLORS = [PALETTE["ok"], PALETTE["fail"]]
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "brand_seq", ["#F8FAFC", "#C7D2FE", "#6366F1", "#312E81"])
CMAP_DIV = LinearSegmentedColormap.from_list(
    "brand_div", [PALETTE["fail"], "#FFF7ED", "#F8FAFC", "#E0E7FF", PALETTE["primary"]])
CMAP_RISK = LinearSegmentedColormap.from_list(
    "risk", [PALETTE["ok"], "#E9C46A", PALETTE["fail"]])

_STATE = {"save_dir": "reports/figures", "dpi": 200, "figs": {}}


def set_theme(font_scale: float = 1.0) -> None:
    """Apply the global look (call once per notebook)."""
    sns.set_theme(style="whitegrid", font_scale=font_scale)
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "figure.dpi": 110,
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.edgecolor": PALETTE["grid"], "axes.linewidth": 1.0,
        "axes.labelcolor": PALETTE["ink"], "axes.titlecolor": PALETTE["ink"],
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.labelweight": "medium",
        "xtick.color": PALETTE["muted"], "ytick.color": PALETTE["muted"],
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "grid.color": PALETTE["grid"], "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 9,
        "text.color": PALETTE["ink"],
    })


def configure(save_dir: Optional[str] = "reports/figures", dpi: int = 200) -> None:
    """Choose where PNGs are written (``None`` disables saving)."""
    _STATE["save_dir"], _STATE["dpi"] = save_dir, dpi


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _header(fig, title: str, subtitle: Optional[str] = None, top: float = 0.90):
    fig.text(0.012, 0.985, title, fontsize=19, fontweight="bold",
             color=PALETTE["ink"], va="top", ha="left")
    if subtitle:
        fig.text(0.012, 0.985 - 0.045 * (6 / fig.get_figheight()) - 0.012, subtitle,
                 fontsize=10.5, color=PALETTE["muted"], va="top", ha="left")
    return top


def _finish(fig, name: str, top: float = 0.90, tight: bool = True):
    if tight:
        fig.tight_layout(rect=[0, 0, 1, top])
    _STATE["figs"][name] = fig
    if _STATE["save_dir"]:
        os.makedirs(_STATE["save_dir"], exist_ok=True)
        fig.savefig(os.path.join(_STATE["save_dir"], f"{name}.png"),
                    dpi=_STATE["dpi"], bbox_inches="tight")
    plt.show()
    return fig


def _despine(ax, left=False, bottom=False):
    sns.despine(ax=ax, left=left, bottom=bottom)


def _panel_title(ax, text, sub=None):
    ax.set_title(text, pad=18 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5,
                color=PALETTE["muted"], va="bottom")


def _pos_proba(y_prob) -> np.ndarray:
    y_prob = np.asarray(y_prob)
    return y_prob[:, 1] if y_prob.ndim == 2 else y_prob


def _clean_names(names: Iterable[str]) -> List[str]:
    out = []
    for n in names:
        for pref in ("num__", "cat__", "remainder__"):
            n = n.replace(pref, "")
        out.append(n)
    return out


def _short(p: str) -> str:
    return p.replace("param_", "").split("__")[-1]


def _kpi(ax, value, label, color=None, fmt="{:.3f}"):
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.9, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=PALETTE["card"], ec="none", transform=ax.transAxes))
    ax.add_patch(FancyBboxPatch((0.02, 0.05), 0.025, 0.9, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=color or PALETTE["primary"], ec="none", transform=ax.transAxes))
    txt = value if isinstance(value, str) else fmt.format(value)
    ax.text(0.5, 0.56, txt, ha="center", va="center", fontsize=20,
            fontweight="bold", color=PALETTE["ink"], transform=ax.transAxes)
    ax.text(0.5, 0.2, label, ha="center", va="center", fontsize=9,
            color=PALETTE["muted"], transform=ax.transAxes)


# --------------------------------------------------------------------------- #
# 1. DATA OVERVIEW
# --------------------------------------------------------------------------- #
def plot_data_quality(df: pd.DataFrame, target: str, cat_col: str = "Type",
                      name: str = "01_data_quality"):
    """KPI strip + class balance donut + failure rate by category + missing values."""
    fig = plt.figure(figsize=(15, 7.5))
    top = _header(fig, "Data Quality & Class Balance",
                  f"{len(df):,} records · {df.shape[1] - 1} features · target = '{target}'", 0.88)
    gk = fig.add_gridspec(1, 5, top=0.85, bottom=0.75, left=0.03, right=0.98, wspace=0.14)
    gs = fig.add_gridspec(1, 5, top=0.64, bottom=0.10, left=0.03, right=0.98, wspace=0.5)

    rate = df[target].mean()
    kpis = [
        (f"{len(df):,}", "Records", PALETTE["primary"]),
        (f"{df.shape[1] - 1}", "Features", PALETTE["primary"]),
        (f"{int(df.isna().sum().sum())}", "Missing values", PALETTE["ok"]),
        (f"{int(df.duplicated().sum())}", "Duplicate rows", PALETTE["ok"]),
        (f"{rate:.1%}", "Failure rate", PALETTE["fail"]),
    ]
    for i, (v, l, c) in enumerate(kpis):
        _kpi(fig.add_subplot(gk[0, i]), v, l, c)

    # donut
    ax = fig.add_subplot(gs[0, 0:2])
    counts = df[target].value_counts().sort_index()
    wedges, _ = ax.pie(counts, colors=CLASS_COLORS, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.38, edgecolor="white", linewidth=3))
    ax.text(0, 0.07, f"{counts.iloc[0] / counts.sum():.1%}", ha="center", fontsize=24, fontweight="bold")
    ax.text(0, -0.17, "healthy", ha="center", fontsize=10, color=PALETTE["muted"])
    ax.legend(wedges, [f"Healthy · {counts.iloc[0]:,}", f"Failure · {counts.iloc[1]:,}"],
              loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    ax.set_title("Class balance")
    if counts.iloc[1] / counts.sum() < 0.1:
        ax.text(0.5, -0.17, f"⚠ Imbalance ≈ {counts.iloc[0] / counts.iloc[1]:.0f} : 1 — "
                "accuracy alone is misleading; track recall / PR-AUC.",
                transform=ax.transAxes, ha="center", fontsize=8.5, color=PALETTE["fail"])

    # failure rate by category
    ax = fig.add_subplot(gs[0, 2:4])
    if cat_col in df.columns:
        g = df.groupby(cat_col)[target].agg(["mean", "size"]).sort_values("mean", ascending=False)
        bars = ax.bar(g.index.astype(str), g["mean"] * 100,
                      color=sns.light_palette(PALETTE["fail"], len(g) + 2)[2:][::-1], width=0.6)
        for b, (m, n) in zip(bars, zip(g["mean"], g["size"])):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 0.5, f"{m:.1%}\n(n={n:,})",
                    ha="center", va="center", fontsize=10, fontweight="bold", color="white")
        ax.axhline(rate * 100, color=PALETTE["ink"], ls="--", lw=1.2, label=f"overall {rate:.1%}")
        ax.legend(loc="upper right")
        ax.set_ylim(0, g["mean"].max() * 100 * 1.35)
        ax.set_ylabel("Failure rate (%)")
        ax.set_xlabel(cat_col)
    ax.set_title(f"Failure rate by {cat_col}")
    ax.grid(axis="x", visible=False)

    # dtype mix / missing
    ax = fig.add_subplot(gs[0, 4])
    dt = df.drop(columns=[target]).dtypes.map(
        lambda d: "numeric" if pd.api.types.is_numeric_dtype(d) else "categorical").value_counts()
    ax.barh(dt.index, dt.values, color=[PALETTE["primary"], PALETTE["accent"]][:len(dt)], height=0.5)
    for i, v in enumerate(dt.values):
        ax.text(v + 0.05, i, str(v), va="center", fontweight="bold")
    ax.set_xlim(0, dt.max() * 1.25)
    ax.set_title("Feature types")
    ax.grid(axis="y", visible=False)
    return _finish(fig, name, top=top, tight=False)


def plot_feature_distributions(df: pd.DataFrame, features: Sequence[str], target: str,
                               name: str = "02_feature_distributions"):
    """KDE of every numeric feature split by outcome, with class means marked."""
    n = len(features)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    top = _header(fig, "Feature Distributions by Outcome",
                  "Where the failure population separates from healthy operation", 0.9 if rows > 1 else 0.82)
    for ax, f in zip(axes, features):
        for cls, color, lab in [(0, PALETTE["ok"], "Healthy"), (1, PALETTE["fail"], "Failure")]:
            s = df.loc[df[target] == cls, f].dropna()
            sns.kdeplot(s, ax=ax, color=color, fill=True, alpha=0.28, lw=2, label=lab,
                        common_norm=False, warn_singular=False, cut=0)
            ax.axvline(s.mean(), color=color, ls=":", lw=1.4)
        ax.set_title(f)
        ax.set_xlabel("")
        ax.set_ylabel("Density")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right")
    for ax in axes[n:]:
        ax.set_axis_off()
    return _finish(fig, name, top=top)


def plot_correlation(df: pd.DataFrame, target: str, name: str = "03_correlation"):
    """Lower-triangle correlation heatmap + ranked correlation with the target."""
    num = df.select_dtypes("number")
    corr = num.corr()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    top = _header(fig, "Correlation Structure",
                  "Pearson correlation between numeric variables and with the failure flag", 0.87)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap=CMAP_DIV, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
                annot_kws=dict(size=9), linewidths=2, linecolor="white", square=True,
                cbar_kws=dict(shrink=0.75, label="r"), ax=ax1)
    ax1.set_title("Correlation matrix")
    ax1.tick_params(axis="x", rotation=40)
    for t in ax1.get_xticklabels():
        t.set_ha("right")

    tc = corr[target].drop(target).sort_values()
    colors = [PALETTE["fail"] if v > 0 else PALETTE["primary"] for v in tc]
    ax2.barh(tc.index, tc.values, color=colors, height=0.6)
    for i, v in enumerate(tc.values):
        ax2.text(v + (0.003 if v >= 0 else -0.003), i, f"{v:+.3f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=9, fontweight="bold")
    ax2.axvline(0, color=PALETTE["ink"], lw=1)
    lim = max(abs(tc.values).max() * 1.35, 0.05)
    ax2.set_xlim(-lim, lim)
    ax2.set_title(f"Correlation with '{target}'")
    ax2.grid(axis="y", visible=False)
    return _finish(fig, name, top=top)


def plot_failure_scatter(df: pd.DataFrame, x: str, y: str, target: str,
                         name: str = "04_failure_scatter"):
    """Two-variable operating map: failures drawn on top of the healthy cloud."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    top = _header(fig, "Operating Map", f"{y} vs {x} — failures highlighted", 0.88)
    h, f = df[df[target] == 0], df[df[target] == 1]
    ax.scatter(h[x], h[y], s=10, alpha=0.25, color=PALETTE["ok"], label=f"Healthy ({len(h):,})", linewidths=0)
    ax.scatter(f[x], f[y], s=28, alpha=0.9, color=PALETTE["fail"], edgecolors="white",
               linewidths=0.5, label=f"Failure ({len(f):,})")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(loc="upper right", markerscale=1.6)
    return _finish(fig, name, top=top)


def plot_split_summary(y_train, y_test, name: str = "05_split_summary"):
    """Verify the stratified split kept the class ratio identical."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1, 1.2]))
    top = _header(fig, "Train / Test Split", "Stratification check", 0.84)
    sets = {"Train": pd.Series(y_train), "Test": pd.Series(y_test)}
    sizes = [len(v) for v in sets.values()]
    ax1.barh(list(sets), sizes, color=[PALETTE["primary"], PALETTE["accent"]], height=0.5)
    for i, s in enumerate(sizes):
        ax1.text(s + max(sizes) * 0.01, i, f"{s:,}  ({s / sum(sizes):.0%})", va="center", fontweight="bold")
    ax1.set_xlim(0, max(sizes) * 1.3)
    ax1.set_title("Rows per split")
    ax1.grid(axis="y", visible=False)

    props = pd.DataFrame({k: v.value_counts(normalize=True).sort_index() for k, v in sets.items()}).T
    left = np.zeros(len(props))
    for cls, color, lab in [(0, PALETTE["ok"], "Healthy"), (1, PALETTE["fail"], "Failure")]:
        vals = props[cls].values * 100
        ax2.barh(props.index, vals, left=left, color=color, height=0.5, label=lab)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v > 4:
                ax2.text(l + v / 2, i, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold")
        left += vals
    ax2.set_xlim(0, 100)
    ax2.set_title("Class proportion")
    ax2.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax2.grid(axis="y", visible=False)
    return _finish(fig, name, top=top)


# --------------------------------------------------------------------------- #
# 2. PIPELINE DIAGRAM
# --------------------------------------------------------------------------- #
def _describe_step(est) -> tuple:
    """Return (title, detail) for a pipeline component."""
    title = type(est).__name__
    details = []
    shown = ["strategy", "handle_unknown", "n_estimators", "max_depth", "learning_rate",
             "subsample", "colsample_bytree", "C", "kernel", "n_neighbors"]
    try:
        params = est.get_params(deep=False)
    except Exception:
        params = {}
    for k in shown:
        v = params.get(k, None)
        if v is not None:
            details.append(f"{k}={v}")
    return title, details


def _box(ax, x, y, w, h, title, lines=(), fc="#EEF2FF", ec=PALETTE["primary"], tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.4",
                                fc=fc, ec=ec, lw=1.8, zorder=2))
    n = len(lines)
    ax.text(x + w / 2, y + h / 2 + (1.4 * n if n else 0), title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=tc or PALETTE["ink"], zorder=3)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + 1.4 * n - 2.8 * (i + 1) + 0.0, l, ha="center", va="center",
                fontsize=8, color=PALETTE["muted"], zorder=3, family="monospace")


def _arrow(ax, x0, y0, x1, y1, color=None, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                 color=color or PALETTE["muted"], lw=1.6, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))


def plot_pipeline_diagram(pipeline, name: str = "06_pipeline_diagram"):
    """Auto-draw an sklearn Pipeline (ColumnTransformer + estimator) as a flow chart."""
    steps = list(pipeline.named_steps.items())
    pre = next((s for n, s in steps if hasattr(s, "transformers")), None)
    est_name, est = steps[-1]

    branches = []
    if pre is not None:
        for tname, trans, cols in pre.transformers:
            if tname == "remainder" or trans == "drop":
                continue
            sub = list(trans.named_steps.values()) if hasattr(trans, "named_steps") else [trans]
            sub_names = list(trans.named_steps.keys()) if hasattr(trans, "named_steps") else [tname]
            branches.append((tname, sub_names, sub, list(cols)))
    max_steps = max((len(b[2]) for b in branches), default=1)

    W, H = 20, 9
    fig, ax = plt.subplots(figsize=(17, 1.9 + 2.5 * max(len(branches), 1)))
    top = _header(fig, "Pipeline Architecture",
                  "Raw data → preprocessing branches → model → prediction", 0.85)
    ax.set_axis_off()

    gap = 8
    x_in = 1
    x_branch0 = x_in + 16 + gap
    x_merge = x_branch0 + max_steps * (W + gap)
    x_est = x_merge + 16 + gap
    x_out = x_est + 26 + gap
    ax.set_xlim(0, x_out + 18)
    n_b = max(len(branches), 1)
    row_h = 22
    ax.set_ylim(0, row_h * n_b)
    y_mid = row_h * n_b / 2

    _box(ax, x_in, y_mid - H / 2, 16, H, "Raw Input",
         [f"{sum(len(b[3]) for b in branches)} features"], fc="#F1F5F9", ec=PALETTE["muted"])
    palette = [PALETTE["primary"], PALETTE["accent"], PALETTE["ok"], "#8B5CF6"]
    fills = ["#EEF2FF", "#FFF7ED", "#ECFDF5", "#F5F3FF"]

    for bi, (tname, sub_names, subs, cols) in enumerate(branches):
        y_c = row_h * (n_b - bi - 0.5)
        ec, fc = palette[bi % 4], fills[bi % 4]
        _arrow(ax, x_in + 16.5, y_mid, x_branch0 - 0.5, y_c, color=ec, rad=0.0)
        prev_x = x_branch0 - 0.5
        for si, (sn, st) in enumerate(zip(sub_names, subs)):
            xs = x_branch0 + si * (W + gap)
            title, det = _describe_step(st)
            _box(ax, xs, y_c - H / 2, W, H, title, det, fc=fc, ec=ec)
            if si > 0:
                _arrow(ax, xs - gap + W + 0.5 - W, y_c, xs - 0.5, y_c, color=ec)
            prev_x = xs + W
        # connect to merge
        _arrow(ax, prev_x + 0.5, y_c, x_merge - 0.5, y_mid, color=ec)
        col_txt = textwrap.fill(", ".join(c.split(" [")[0] for c in cols), 44)
        ax.text(x_branch0, y_c - H / 2 - 2.2, f"{tname.upper()} · {len(cols)} feature(s)\n{col_txt}",
                fontsize=8, color=ec, va="top", fontweight="bold", linespacing=1.4)

    _box(ax, x_merge, y_mid - H / 2, 16, H, "Combine", ["column concat"], fc="#F1F5F9", ec=PALETTE["muted"])
    _arrow(ax, x_merge + 16.5, y_mid, x_est - 0.5, y_mid, color=PALETTE["muted"])
    title, det = _describe_step(est)
    est_h = max(H, 3.0 * len(det) + 5)
    _box(ax, x_est, y_mid - est_h / 2, 26, est_h, title, det, fc=PALETTE["primary"], ec=PALETTE["primary"], tc="white")
    for t in ax.texts[-len(det):]:
        t.set_color("#E0E7FF")
    _arrow(ax, x_est + 26.5, y_mid, x_out - 0.5, y_mid, color=PALETTE["muted"])
    _box(ax, x_out, y_mid - H / 2, 16, H, "Prediction", ["class + probability"], fc="#FEF2F2", ec=PALETTE["fail"])
    return _finish(fig, name, top=top, tight=False)


# --------------------------------------------------------------------------- #
# 3. MODEL REPORT
# --------------------------------------------------------------------------- #
def _metrics_dict(y_true, y_pred, y_score) -> Dict[str, float]:
    return dict(
        Accuracy=accuracy_score(y_true, y_pred),
        Precision=precision_score(y_true, y_pred, zero_division=0),
        Recall=recall_score(y_true, y_pred, zero_division=0),
        F1=f1_score(y_true, y_pred, zero_division=0),
        ROC_AUC=roc_auc_score(y_true, y_score),
        PR_AUC=average_precision_score(y_true, y_score),
    )


def plot_model_report(model, X_test, y_test, title: str = "Model Report",
                      threshold: float = 0.5, class_names=("Healthy", "Failure"),
                      name: str = "07_model_report"):
    """One-page evaluation dashboard: KPIs, confusion matrix, ROC, PR, probabilities,
    per-class metrics and a threshold sweep."""
    y_test = np.asarray(y_test)
    proba = _pos_proba(model.predict_proba(X_test))
    pred = (proba >= threshold).astype(int)
    m = _metrics_dict(y_test, pred, proba)

    fig = plt.figure(figsize=(16, 11.5))
    top = _header(fig, title, f"{len(y_test):,} test samples · decision threshold = {threshold:.2f}", 0.90)
    gk = fig.add_gridspec(1, 6, top=0.865, bottom=0.79, left=0.04, right=0.98, wspace=0.14)
    gs = fig.add_gridspec(2, 3, top=0.73, bottom=0.07, left=0.06, right=0.98, hspace=0.38, wspace=0.28)

    kp = [("Accuracy", m["Accuracy"], PALETTE["primary"]), ("Precision (failure)", m["Precision"], PALETTE["fail"]),
          ("Recall (failure)", m["Recall"], PALETTE["fail"]), ("F1 (failure)", m["F1"], PALETTE["fail"]),
          ("ROC-AUC", m["ROC_AUC"], PALETTE["ok"]), ("PR-AUC", m["PR_AUC"], PALETTE["ok"])]
    for i, (l, v, c) in enumerate(kp):
        _kpi(fig.add_subplot(gk[0, i]), v, l, c)

    # confusion matrix
    ax = fig.add_subplot(gs[0, 0])
    cm = confusion_matrix(y_test, pred)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cmn, annot=False, cmap=CMAP_SEQ, vmin=0, vmax=1, cbar=False, linewidths=3,
                linecolor="white", ax=ax, square=True)
    for i in range(2):
        for j in range(2):
            col = "white" if cmn[i, j] > 0.5 else PALETTE["ink"]
            ax.text(j + 0.5, i + 0.42, f"{cm[i, j]:,}", ha="center", va="center", fontsize=20,
                    fontweight="bold", color=col)
            ax.text(j + 0.5, i + 0.66, f"{cmn[i, j]:.1%} of actual", ha="center", va="center",
                    fontsize=9, color=col)
    ax.set_xticklabels([f"Pred {c}" for c in class_names], rotation=0)
    ax.set_yticklabels([f"Actual {c}" for c in class_names], rotation=90, va="center")
    ax.set_title("Confusion matrix")

    # ROC
    ax = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, color=PALETTE["primary"], lw=2.6, label=f"Model (AUC = {m['ROC_AUC']:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.12, color=PALETTE["primary"])
    ax.plot([0, 1], [0, 1], ls="--", color=PALETTE["muted"], lw=1.2, label="Chance")
    op_f = ((pred == 1) & (y_test == 0)).sum() / max((y_test == 0).sum(), 1)
    op_t = m["Recall"]
    ax.scatter([op_f], [op_t], s=90, color=PALETTE["fail"], zorder=5, edgecolor="white", linewidth=1.5,
               label=f"Operating point @ {threshold:.2f}")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(0, 1.02)

    # PR
    ax = fig.add_subplot(gs[0, 2])
    p, r, _ = precision_recall_curve(y_test, proba)
    base = y_test.mean()
    ax.plot(r, p, color=PALETTE["fail"], lw=2.6, label=f"Model (AP = {m['PR_AUC']:.3f})")
    ax.fill_between(r, p, alpha=0.12, color=PALETTE["fail"])
    ax.axhline(base, ls="--", color=PALETTE["muted"], lw=1.2, label=f"No-skill ({base:.1%})")
    ax.scatter([m["Recall"]], [m["Precision"]], s=90, color=PALETTE["primary"], zorder=5,
               edgecolor="white", linewidth=1.5, label=f"Operating point @ {threshold:.2f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall curve")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.95)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 1)

    # per-class metrics
    ax = fig.add_subplot(gs[1, 0])
    rows = []
    for cls, cname in enumerate(class_names):
        rows.append(dict(Class=cname, Metric="Precision", Value=precision_score(y_test, pred, pos_label=cls, zero_division=0)))
        rows.append(dict(Class=cname, Metric="Recall", Value=recall_score(y_test, pred, pos_label=cls, zero_division=0)))
        rows.append(dict(Class=cname, Metric="F1", Value=f1_score(y_test, pred, pos_label=cls, zero_division=0)))
    d = pd.DataFrame(rows)
    sns.barplot(data=d, x="Metric", y="Value", hue="Class", palette=CLASS_COLORS, ax=ax,
                width=0.7, saturation=1)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", padding=3, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_title("Per-class metrics", pad=12)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), title=None)
    ax.grid(axis="x", visible=False)

    # probability separation
    ax = fig.add_subplot(gs[1, 1])
    for cls, color, lab in [(0, PALETTE["ok"], class_names[0]), (1, PALETTE["fail"], class_names[1])]:
        s = proba[y_test == cls]
        ax.hist(s, bins=np.linspace(0, 1, 31), color=color, alpha=0.65, label=f"{lab} (n={len(s):,})",
                edgecolor="white", linewidth=0.5)
    ax.axvline(threshold, color=PALETTE["ink"], ls="--", lw=1.4)
    ax.set_yscale("log")
    ax.text(threshold + 0.015, 1.25, f"threshold {threshold:.2f}", fontsize=8.5, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))
    ax.set_xlabel("Predicted failure probability")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Score separation")
    ax.legend(loc="upper center", frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.95)

    # threshold sweep
    ax = fig.add_subplot(gs[1, 2])
    ths = np.linspace(0.02, 0.98, 97)
    pr = [precision_score(y_test, proba >= t, zero_division=0) for t in ths]
    rc = [recall_score(y_test, proba >= t, zero_division=0) for t in ths]
    f1s = [f1_score(y_test, proba >= t, zero_division=0) for t in ths]
    ax.plot(ths, pr, color=PALETTE["primary"], lw=2, label="Precision")
    ax.plot(ths, rc, color=PALETTE["fail"], lw=2, label="Recall")
    ax.plot(ths, f1s, color=PALETTE["ok"], lw=2.6, label="F1")
    bi = int(np.argmax(f1s))
    ax.scatter([ths[bi]], [f1s[bi]], s=90, color=PALETTE["ok"], edgecolor="white", linewidth=1.5, zorder=5)
    ax.annotate(f"best F1 = {f1s[bi]:.2f}\n@ {ths[bi]:.2f}", (ths[bi], f1s[bi]),
                xytext=(32, -78), textcoords="offset points", fontsize=8.5, fontweight="bold",
                bbox=dict(fc="white", ec=PALETTE["grid"], boxstyle="round,pad=0.3"),
                arrowprops=dict(arrowstyle="-", color=PALETTE["muted"]))
    ax.axvline(threshold, color=PALETTE["ink"], ls="--", lw=1.2)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold trade-off")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower center", ncol=3)
    return _finish(fig, name, top=top, tight=False)


def plot_feature_importance(pipeline, top_n: int = 15, name: str = "08_feature_importance"):
    """Model-native importance, using post-encoding feature names."""
    pre = next(s for _, s in pipeline.steps if hasattr(s, "transformers"))
    est = pipeline.steps[-1][1]
    imp = getattr(est, "feature_importances_", None)
    if imp is None:
        imp = np.abs(np.ravel(getattr(est, "coef_", [])))
    names = _clean_names(pre.get_feature_names_out())
    s = pd.Series(imp, index=names).sort_values(ascending=True).tail(top_n)
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(s) + 2.4))
    top = _header(fig, "Feature Importance", "Share of the model's total split gain per encoded feature", 0.88)
    norm = Normalize(s.min(), s.max())
    colors = [CMAP_SEQ(0.25 + 0.75 * norm(v)) for v in s.values]
    bars = ax.barh(s.index, s.values, color=colors, height=0.68)
    for b, v in zip(bars, s.values):
        ax.text(v + s.max() * 0.012, b.get_y() + b.get_height() / 2, f"{v:.1%}", va="center",
                fontsize=9, fontweight="bold")
    ax.set_xlim(0, s.max() * 1.15)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    return _finish(fig, name, top=top)


def plot_permutation_importance(model, X_test, y_test, scoring: str = "average_precision",
                                n_repeats: int = 15, random_state: int = 42,
                                name: str = "09_permutation_importance"):
    """Permutation importance on RAW columns (works through the whole pipeline)."""
    from sklearn.inspection import permutation_importance
    r = permutation_importance(model, X_test, y_test, scoring=scoring, n_repeats=n_repeats,
                               random_state=random_state, n_jobs=-1)
    d = pd.DataFrame(r.importances.T, columns=X_test.columns)
    order = d.mean().sort_values(ascending=True).index
    fig, ax = plt.subplots(figsize=(11, 0.7 * len(order) + 2.4))
    top = _header(fig, "Permutation Importance",
                  f"Drop in test {scoring} when a column is shuffled ({n_repeats} repeats) — more reliable than split gain", 0.88)
    mean, std = d.mean()[order], d.std()[order]
    ax.barh(order, mean, xerr=std, color=PALETTE["primary"], alpha=0.85, height=0.6,
            error_kw=dict(ecolor=PALETTE["ink"], capsize=4, lw=1.3))
    for i, (mv, sv) in enumerate(zip(mean, std)):
        ax.text(max(mv + sv, 0) + mean.max() * 0.02, i, f"{mv:.3f}", va="center", fontsize=9, fontweight="bold")
    ax.axvline(0, color=PALETTE["ink"], lw=1)
    ax.set_xlim(min(0, (mean - std).min() * 1.2), (mean + std).max() * 1.2)
    ax.set_xlabel(f"Δ {scoring}")
    ax.grid(axis="y", visible=False)
    return _finish(fig, name, top=top)


def plot_learning_curve(model, X, y, scoring: str = "average_precision", cv: int = 5,
                        name: str = "10_learning_curve"):
    """Diagnose bias vs variance with a learning curve (mean ± std over CV folds)."""
    from sklearn.model_selection import StratifiedKFold, learning_curve
    sizes, tr, va = learning_curve(model, X, y, cv=StratifiedKFold(cv, shuffle=True, random_state=42),
                                   train_sizes=np.linspace(0.15, 1.0, 6), scoring=scoring, n_jobs=-1)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    top = _header(fig, "Learning Curve", f"{scoring} vs training-set size ({cv}-fold CV)", 0.87)
    for arr, color, lab in [(tr, PALETTE["primary"], "Training"), (va, PALETTE["fail"], "Validation")]:
        m, s = arr.mean(1), arr.std(1)
        ax.plot(sizes, m, "o-", color=color, lw=2.4, ms=7, label=lab, markeredgecolor="white")
        ax.fill_between(sizes, m - s, m + s, color=color, alpha=0.15)
    gap = tr.mean(1)[-1] - va.mean(1)[-1]
    ax.annotate(f"gap = {gap:.3f}", (sizes[-1], (tr.mean(1)[-1] + va.mean(1)[-1]) / 2),
                xytext=(-70, 0), textcoords="offset points", fontweight="bold", color=PALETTE["muted"])
    ax.set_xlabel("Training samples")
    ax.set_ylabel(scoring)
    ax.legend(loc="lower right")
    return _finish(fig, name, top=top)


def plot_before_after(results: Dict[str, tuple], class_label: str = "failure",
                      name: str = "16_before_after"):
    """Compare models. results = {"Baseline": (y_true, y_pred, y_score), "Tuned": (...)}."""
    names = list(results)
    cols = [PALETTE["muted"], PALETTE["primary"], PALETTE["fail"], PALETTE["ok"]]
    mets = {n: _metrics_dict(yt, yp, _pos_proba(ys)) for n, (yt, yp, ys) in results.items()}
    labels = ["Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
    disp = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]

    fig = plt.figure(figsize=(16, 6))
    top = _header(fig, "Baseline vs Tuned Model", f"Metrics for the {class_label} class on the held-out test set", 0.84)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.4, 1], wspace=0.22, top=0.76, bottom=0.12, left=0.06, right=0.98)
    ax = fig.add_subplot(gs[0])
    w = 0.8 / len(names)
    x = np.arange(len(labels))
    for i, n in enumerate(names):
        vals = [mets[n][l] for l in labels]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w * 0.92, color=cols[i % 4], label=n)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    if len(names) == 2:
        a, b = names
        for xi, l in zip(x, labels):
            d = mets[b][l] - mets[a][l]
            ax.text(xi, 1.09, f"{d:+.3f}", ha="center", fontsize=9, fontweight="bold",
                    color=PALETTE["ok"] if d >= 0 else PALETTE["fail"])
        ax.text(-0.5, 1.09, "Δ vs first", fontsize=8.5, color=PALETTE["muted"], ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(disp)
    ax.set_ylim(0, 1.16)
    ax.set_title("Metric comparison", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(names))
    ax.grid(axis="x", visible=False)

    ax = fig.add_subplot(gs[1])
    for i, (n, (yt, yp, ys)) in enumerate(results.items()):
        p, r, _ = precision_recall_curve(yt, _pos_proba(ys))
        ax.plot(r, p, lw=2.4, color=cols[i % 4], label=f"{n} (AP={mets[n]['PR_AUC']:.3f})")
    ax.axhline(np.mean(list(results.values())[0][0]), ls="--", color=PALETTE["grid"], lw=1.5)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall overlay", pad=10)
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.05)
    return _finish(fig, name, top=top, tight=False)


# --------------------------------------------------------------------------- #
# 4. HYPER-PARAMETER TUNING
# --------------------------------------------------------------------------- #
def _cv_frame(search) -> pd.DataFrame:
    r = pd.DataFrame(search.cv_results_)
    r = r.sort_values("rank_test_score").reset_index(drop=True)
    pcols = [c for c in r.columns if c.startswith("param_")]
    for c in pcols:
        try:
            r[c] = pd.to_numeric(r[c])
        except (ValueError, TypeError):
            pass
    return r


def plot_tuning_dashboard(search, top_n: int = 10, name: str = "11_tuning_dashboard"):
    """Leaderboard, fold stability, speed/score trade-off and generalisation gap."""
    r = _cv_frame(search)
    pcols = [c for c in r.columns if c.startswith("param_")]
    scoring = search.scoring if isinstance(search.scoring, str) else "score"
    n_folds = len([c for c in r.columns if c.startswith("split") and c.endswith("_test_score")])
    best = r.iloc[0]
    fig = plt.figure(figsize=(16, 11))
    top = _header(fig, "Hyper-parameter Search Report",
                  f"{type(search).__name__} · {len(r)} candidates × {n_folds} folds = {len(r) * n_folds} fits · "
                  f"scoring = {scoring}", 0.90)
    gs = fig.add_gridspec(3, 4, height_ratios=[0.8, 2.6, 2.6], hspace=0.5, wspace=0.55,
                          top=0.86, bottom=0.07, left=0.06, right=0.97)

    # best-params card
    ax = fig.add_subplot(gs[0, :])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0.02), 1, 0.96, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=PALETTE["card"], ec="none", transform=ax.transAxes))
    ax.add_patch(FancyBboxPatch((0, 0.02), 0.006, 0.96, boxstyle="round,pad=0",
                                fc=PALETTE["primary"], ec="none", transform=ax.transAxes))
    ax.text(0.02, 0.72, "BEST CONFIGURATION", fontsize=9, color=PALETTE["muted"], fontweight="bold",
            transform=ax.transAxes)
    ax.text(0.02, 0.28, f"CV {scoring} = {best['mean_test_score']:.4f} ± {best['std_test_score']:.4f}",
            fontsize=17, fontweight="bold", color=PALETTE["primary"], transform=ax.transAxes)
    bp = {_short(k): v for k, v in search.best_params_.items()}
    step = 0.56 / max(len(bp), 1)
    for i, (k, v) in enumerate(bp.items()):
        xx = 0.40 + i * step
        ax.text(xx, 0.66, k, fontsize=8.5, color=PALETTE["muted"], transform=ax.transAxes)
        ax.text(xx, 0.22, str(v), fontsize=14, fontweight="bold", transform=ax.transAxes)

    # leaderboard
    ax = fig.add_subplot(gs[1, 0:2])
    t = r.head(top_n).iloc[::-1]
    colors = [PALETTE["primary"] if rk == 1 else "#C7D2FE" for rk in t["rank_test_score"]]
    ax.barh([f"#{int(k)}" for k in t["rank_test_score"]], t["mean_test_score"], xerr=t["std_test_score"],
            color=colors, height=0.68, error_kw=dict(ecolor=PALETTE["muted"], capsize=3, lw=1.2))
    lo = (t["mean_test_score"] - t["std_test_score"]).min()
    hi = (t["mean_test_score"] + t["std_test_score"]).max()
    pad = max((hi - lo) * 0.25, 0.002)
    ax.set_xlim(lo - pad, hi + pad * 1.6)
    for i, (m, s) in enumerate(zip(t["mean_test_score"], t["std_test_score"])):
        ax.text(m + s + pad * 0.1, i, f"{m:.4f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_title(f"Top {min(top_n, len(r))} candidates (mean ± std)")
    ax.set_xlabel(scoring)
    ax.grid(axis="y", visible=False)

    # fold stability heatmap
    ax = fig.add_subplot(gs[1, 2:4])
    fcols = [c for c in r.columns if c.startswith("split") and c.endswith("_test_score")]
    hm = r.head(top_n)[fcols].values
    sns.heatmap(hm, annot=True, fmt=".3f", cmap=CMAP_SEQ, cbar_kws=dict(shrink=0.8, label=scoring),
                linewidths=2, linecolor="white", annot_kws=dict(size=8.5), ax=ax)
    ax.set_yticklabels([f"#{int(k)}" for k in r.head(top_n)["rank_test_score"]], rotation=0)
    ax.set_xticklabels([f"Fold {i + 1}" for i in range(len(fcols))], rotation=0)
    ax.set_title("Fold-to-fold stability")

    # score vs fit time
    ax = fig.add_subplot(gs[2, 0:2])
    sc = ax.scatter(r["mean_fit_time"], r["mean_test_score"], c=r["mean_test_score"], cmap=CMAP_RISK.reversed(),
                    s=70, edgecolor="white", linewidth=1, alpha=0.95, zorder=3)
    ax.scatter([best["mean_fit_time"]], [best["mean_test_score"]], s=260, facecolors="none",
               edgecolors=PALETTE["primary"], linewidths=2.5, zorder=4)
    ax.annotate("best", (best["mean_fit_time"], best["mean_test_score"]), xytext=(10, 10),
                textcoords="offset points", fontweight="bold", color=PALETTE["primary"])
    ax.set_xlabel("Mean fit time (s)")
    ax.set_ylabel(scoring)
    ax.set_title("Cost vs quality")
    ax.margins(y=0.18)
    plt.colorbar(sc, ax=ax, shrink=0.8)

    # gap or distribution
    ax = fig.add_subplot(gs[2, 2:4])
    if "mean_train_score" in r.columns:
        t = r.head(top_n).iloc[::-1]
        y = np.arange(len(t))
        ax.hlines(y, t["mean_test_score"], t["mean_train_score"], color=PALETTE["grid"], lw=4, zorder=1)
        ax.scatter(t["mean_train_score"], y, s=80, color=PALETTE["primary"], label="Train", zorder=3)
        ax.scatter(t["mean_test_score"], y, s=80, color=PALETTE["fail"], label="Validation", zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([f"#{int(k)}" for k in t["rank_test_score"]])
        ax.set_title("Generalisation gap (train vs validation)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
        ax.grid(axis="y", visible=False)
    else:
        sns.histplot(r["mean_test_score"], bins=10, color=PALETTE["primary"], edgecolor="white", ax=ax, kde=len(r) > 5)
        ax.axvline(best["mean_test_score"], color=PALETTE["fail"], lw=2, ls="--")
        ax.text(best["mean_test_score"], ax.get_ylim()[1] * 0.92, " best", color=PALETTE["fail"], fontweight="bold")
        ax.set_xlabel(scoring)
        ax.set_title("Score distribution across all candidates")
        ax.text(0.99, 0.02, "tip: pass return_train_score=True to see the overfit gap", transform=ax.transAxes,
                ha="right", fontsize=8, color=PALETTE["muted"])
    return _finish(fig, name, top=top, tight=False)


def plot_param_effects(search, name: str = "12_param_effects"):
    """Score vs each hyper-parameter (strip + median line) and parameter–score correlation."""
    r = _cv_frame(search)
    pcols = [c for c in r.columns if c.startswith("param_")]
    n = len(pcols) + 1
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.1 * rows))
    axes = axes.ravel()
    top = _header(fig, "Hyper-parameter Effects",
                  "Each dot is a tried candidate · line = median score per value · ★ = best", 0.90)
    best = r.iloc[0]
    corr = {}
    for ax, pc in zip(axes, pcols):
        vals = r[pc]
        if pd.api.types.is_numeric_dtype(vals):
            corr[_short(pc)] = spearmanr(vals, r["mean_test_score"]).correlation
        uniq = sorted(vals.unique())
        xs = {v: i for i, v in enumerate(uniq)}
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(r))
        ax.scatter([xs[v] for v in vals] + jitter, r["mean_test_score"], c=r["mean_test_score"],
                   cmap=CMAP_RISK.reversed(), s=60, edgecolor="white", linewidth=0.8, zorder=3)
        med = r.groupby(pc)["mean_test_score"].median()
        ax.plot([xs[v] for v in med.index], med.values, color=PALETTE["primary"], lw=2, marker="_", ms=18, zorder=2)
        ax.scatter([xs[best[pc]]], [best["mean_test_score"]], marker="*", s=380, color=PALETTE["accent"],
                   edgecolor=PALETTE["ink"], linewidth=1, zorder=5)
        ax.set_xticks(range(len(uniq)))
        ax.set_xticklabels([str(u) for u in uniq])
        q1, q3 = r["mean_test_score"].quantile([0.25, 0.75])
        floor = q1 - 3 * (q3 - q1) - 1e-4
        n_out = int((r["mean_test_score"] < floor).sum())
        if n_out:
            ax.set_ylim(floor, r["mean_test_score"].max() + (q3 - floor) * 0.12)
            ax.text(0.99, 0.02, f"{n_out} low outlier(s) below axis", transform=ax.transAxes, ha="right",
                    fontsize=8, color=PALETTE["fail"])
        ax.set_title(_short(pc))
        ax.set_ylabel("CV score")
        ax.grid(axis="x", visible=False)
    ax = axes[len(pcols)]
    if corr:
        s = pd.Series(corr).sort_values()
        ax.barh(s.index, s.values, color=[PALETTE["ok"] if v > 0 else PALETTE["fail"] for v in s.values], height=0.6)
        for i, v in enumerate(s.values):
            ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                    fontweight="bold", fontsize=9)
        ax.axvline(0, color=PALETTE["ink"], lw=1)
        ax.set_xlim(-1.1, 1.1)
        ax.set_title("Spearman ρ with score")
        ax.grid(axis="y", visible=False)
    for ax in axes[n:]:
        ax.set_axis_off()
    return _finish(fig, name, top=top)


def plot_parallel_coordinates(search, name: str = "13_parallel_coordinates"):
    """Every candidate as a line across normalised hyper-parameters, coloured by score."""
    r = _cv_frame(search)
    pcols = [c for c in r.columns if c.startswith("param_") and pd.api.types.is_numeric_dtype(r[c])]
    norm = pd.DataFrame({c: (r[c] - r[c].min()) / (r[c].max() - r[c].min() + 1e-12) for c in pcols})
    fig, ax = plt.subplots(figsize=(14, 6.4))
    top = _header(fig, "Parallel Coordinates", "Follow bright lines to see which hyper-parameter combinations score best", 0.87)
    cmap = CMAP_RISK.reversed()
    sn = Normalize(r["mean_test_score"].quantile(0.15), r["mean_test_score"].max(), clip=True)
    xs = np.arange(len(pcols))
    for i in reversed(range(len(r))):
        ax.plot(xs, norm.iloc[i].values, color=cmap(sn(r["mean_test_score"].iloc[i])),
                lw=1.8 if i else 4.5, alpha=0.55 if i else 1, zorder=2 if i else 5,
                solid_capstyle="round")
    ax.scatter(xs, norm.iloc[0].values, s=90, color=PALETTE["primary"], edgecolor="white", linewidth=1.5, zorder=6)
    for x, c in zip(xs, pcols):
        ax.axvline(x, color=PALETTE["ink"], lw=1.2, alpha=0.5, zorder=1)
        box = dict(fc="white", ec="none", pad=1.5)
        ax.text(x, 1.075, r[c].max(), ha="center", fontsize=9, color=PALETTE["muted"], bbox=box, zorder=7)
        ax.text(x, -0.075, r[c].min(), ha="center", fontsize=9, color=PALETTE["muted"], va="top", bbox=box, zorder=7)
        ax.text(x + 0.05, norm.iloc[0][c] + 0.045, str(r.iloc[0][c]), fontsize=9.5, fontweight="bold",
                color=PALETTE["primary"], bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9), zorder=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([_short(c) for c in pcols], fontsize=10.5, fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", pad=18, length=0)
    ax.set_yticks([])
    ax.set_ylim(-0.14, 1.12)
    ax.grid(False)
    sns.despine(ax=ax, left=True, bottom=True, top=True)
    cb = plt.colorbar(mpl.cm.ScalarMappable(norm=sn, cmap=cmap), ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("CV score")
    return _finish(fig, name, top=top)


def plot_param_heatmap(search, p1: Optional[str] = None, p2: Optional[str] = None,
                       name: str = "14_param_heatmap"):
    """Heat-map of mean score over two hyper-parameters (defaults to the two most influential)."""
    r = _cv_frame(search)
    pcols = [c for c in r.columns if c.startswith("param_") and pd.api.types.is_numeric_dtype(r[c])]
    if p1 is None or p2 is None:
        rho = {c: abs(spearmanr(r[c], r["mean_test_score"]).correlation) for c in pcols}
        rho = {k: (0 if np.isnan(v) else v) for k, v in rho.items()}
        p1, p2 = sorted(rho, key=rho.get, reverse=True)[:2]
    else:
        p1, p2 = f"param_classifier__{p1}" if not p1.startswith("param_") else p1, \
                 f"param_classifier__{p2}" if not p2.startswith("param_") else p2
    pv = r.pivot_table(index=p1, columns=p2, values="mean_test_score", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    top = _header(fig, "Interaction Heat-map",
                  f"Mean CV score over {_short(p1)} × {_short(p2)} (blank = combination not sampled)", 0.88)
    sns.heatmap(pv, annot=True, fmt=".3f", cmap=CMAP_SEQ, linewidths=2, linecolor="white",
                cbar_kws=dict(label="CV score", shrink=0.8), annot_kws=dict(size=9), ax=ax)
    ax.set_xlabel(_short(p2))
    ax.set_ylabel(_short(p1))
    ax.invert_yaxis()
    return _finish(fig, name, top=top)


# --------------------------------------------------------------------------- #
# 5. TESTING ON NEW DATA
# --------------------------------------------------------------------------- #
def prediction_summary(model, new_data: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Return a tidy table with probability, class and risk band for each new row."""
    proba = _pos_proba(model.predict_proba(new_data))
    out = new_data.copy()
    out.insert(0, "Failure probability", proba)
    out.insert(1, "Prediction", np.where(proba >= threshold, "FAILURE", "Healthy"))
    out.insert(2, "Risk", pd.cut(proba, [-1, 0.2, threshold, 2], labels=["Low", "Medium", "High"]))
    return out


def plot_new_data_predictions(model, new_data: pd.DataFrame, reference: Optional[pd.DataFrame] = None,
                              threshold: float = 0.5, name: str = "17_new_data_predictions"):
    """Risk bars per sample + a heat-map showing where each sample sits in the training range."""
    proba = _pos_proba(model.predict_proba(new_data))
    n = len(new_data)
    labels = [f"#{i + 1}" + (f" · {new_data['Type'].iloc[i]}" if "Type" in new_data else "") for i in range(n)]
    risk_col = [PALETTE["high"] if p >= threshold else PALETTE["medium"] if p >= 0.2 else PALETTE["low"] for p in proba]

    num = new_data.select_dtypes("number").columns
    fig = plt.figure(figsize=(16, 0.55 * n + 4.2))
    n_fail = int((proba >= threshold).sum())
    top = _header(fig, "Predictions on New Data",
                  f"{n_fail} of {n} machines flagged for failure at threshold {threshold:.2f}", 0.86)
    gs = fig.add_gridspec(1, 2 if reference is not None else 1, width_ratios=[1, 1.5][:2 if reference is not None else 1], wspace=0.35)

    ax = fig.add_subplot(gs[0])
    y = np.arange(n)[::-1]
    ax.barh(y, np.ones(n), color=PALETTE["card"], height=0.62)
    ax.barh(y, proba, color=risk_col, height=0.62)
    for yi, p in zip(y, proba):
        inside = p >= 0.85
        ax.text(p - 0.015 if inside else p + 0.015, yi, f"{p:.1%}", va="center",
                ha="right" if inside else "left", fontsize=9.5, fontweight="bold",
                color="white" if inside else PALETTE["ink"],
                bbox=None if inside else dict(fc="white", ec="none", pad=1.2, alpha=0.85), zorder=6)
    ax.axvline(threshold, color=PALETTE["ink"], ls="--", lw=1.3)
    ax.text(threshold, n - 0.35, " threshold", fontsize=8.5, color=PALETTE["ink"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Failure probability")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PALETTE["low"], label="Low  (<20%)"),
                       Patch(color=PALETTE["medium"], label=f"Medium (20–{threshold:.0%})"),
                       Patch(color=PALETTE["high"], label=f"High (≥{threshold:.0%})")],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)

    if reference is not None:
        ax = fig.add_subplot(gs[1])
        pct = pd.DataFrame({c: [(reference[c] < v).mean() for v in new_data[c]] for c in num})
        ann = np.array([[f"{v:g}" for v in row] for row in new_data[num].values])
        sns.heatmap(pct, cmap=CMAP_DIV, vmin=0, vmax=1, center=0.5, annot=ann,
                    fmt="", annot_kws=dict(size=9, fontweight="bold"), linewidths=2, linecolor="white",
                    cbar_kws=dict(shrink=0.8, label="Percentile in training data"), ax=ax)
        ax.set_yticklabels(labels, rotation=0, fontweight="bold")
        ax.set_xticklabels([textwrap.fill(c.split(" [")[0], 12) for c in num], rotation=0)
        ax.set_title("Where each input sits vs. training distribution (values shown)")
    return _finish(fig, name, top=top, tight=False)


# --------------------------------------------------------------------------- #
# 6. REPORT EXPORT
# --------------------------------------------------------------------------- #
def build_pdf_report(path: str = "reports/model_report.pdf", cover_title: str = "Predictive Maintenance — Model Report",
                     subtitle: Optional[str] = None):
    """Bundle every figure produced so far into one multi-page PDF with a cover page."""
    from datetime import date
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    figs = _STATE["figs"]
    with PdfPages(path) as pdf:
        cover = plt.figure(figsize=(11.7, 8.3))
        cover.patch.set_facecolor(PALETTE["primary"])
        cover.text(0.08, 0.58, cover_title, fontsize=34, fontweight="bold", color="white")
        cover.text(0.08, 0.50, subtitle or f"{len(figs)} analyses · generated {date.today():%d %B %Y}",
                   fontsize=15, color="#C7D2FE")
        for i, k in enumerate(figs):
            cover.text(0.08, 0.40 - i * 0.021, f"{i + 1:02d}  {k.split('_', 1)[1].replace('_', ' ').title()}", fontsize=10, color="#E0E7FF")
        pdf.savefig(cover, facecolor=cover.get_facecolor())
        plt.close(cover)
        for fig in figs.values():
            pdf.savefig(fig, bbox_inches="tight")
    print(f"PDF report written → {path}  ({len(figs)} pages + cover)")
    return path
