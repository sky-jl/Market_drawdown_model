"""
utils.py
--------
Plotting and reporting utilities for the Market Drawdown Prediction Model.
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STYLE = "seaborn-v0_8-whitegrid"
CORRECTION_PERIODS = [
    # (start, end, label)
    ("2000-03-01", "2002-10-01", "Dot-com"),
    ("2007-10-01", "2009-03-01", "GFC"),
    ("2018-09-01", "2018-12-01", "Q4-2018"),
    ("2020-02-01", "2020-03-01", "COVID"),
    ("2022-01-01", "2022-10-01", "2022 Bear"),
]


def _shade_corrections(ax, alpha: float = 0.15):
    for start, end, label in CORRECTION_PERIODS:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                   alpha=alpha, color="red", label=label)


def plot_predicted_probability(
    dates: pd.DatetimeIndex,
    probs: np.ndarray,
    y_true: pd.Series | None = None,
    sp500: pd.Series | None = None,
    title: str = "Predicted Drawdown Probability",
    save: bool = True,
):
    """
    Plot predicted drawdown probability over time, with optional S&P 500
    overlay and shaded historical correction periods.
    """
    fig, axes = plt.subplots(
        2 if sp500 is not None else 1,
        1,
        figsize=(14, 8 if sp500 is not None else 5),
        sharex=True,
    )
    if sp500 is None:
        axes = [axes]

    ax1 = axes[0]
    with plt.style.context(STYLE):
        ax1.plot(dates, probs, color="steelblue", linewidth=1.5, label="P(drawdown)")
        ax1.axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.5, label="50% threshold")
        if y_true is not None:
            actual = y_true.reindex(dates)
            ax1.scatter(
                dates[actual == 1],
                probs[actual == 1],
                color="red", s=25, zorder=5, label="Actual drawdown", alpha=0.7,
            )
        _shade_corrections(ax1)
        ax1.set_ylabel("Probability")
        ax1.set_ylim(0, 1)
        ax1.legend(loc="upper left", fontsize=8)
        ax1.set_title(title)

        if sp500 is not None:
            ax2 = axes[1]
            sp_plot = sp500.reindex(dates).dropna()
            ax2.plot(sp_plot.index, sp_plot.values, color="black", linewidth=1.2)
            _shade_corrections(ax2)
            ax2.set_ylabel("S&P 500")
            ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax2.xaxis.set_major_locator(mdates.YearLocator(2))
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    if save:
        path = FIG_DIR / "predicted_probability.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return fig


def plot_roc_curve(y_true: pd.Series, probs: np.ndarray, save: bool = True):
    fpr, tpr, _ = roc_curve(y_true, probs)
    auc = roc_auc_score(y_true, probs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    plt.tight_layout()
    if save:
        path = FIG_DIR / "roc_curve.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return fig


def plot_precision_recall_curve(y_true: pd.Series, probs: np.ndarray, save: bool = True):
    precision, recall, _ = precision_recall_curve(y_true, probs)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="steelblue", lw=2)
    ax.axhline(baseline, color="red", linestyle="--", lw=1, label=f"Baseline ({baseline:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    plt.tight_layout()
    if save:
        path = FIG_DIR / "precision_recall_curve.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return fig


def plot_calibration_curve(y_true: pd.Series, probs: np.ndarray, n_bins: int = 10, save: bool = True):
    frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=n_bins, strategy="quantile")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(mean_pred, frac_pos, "s-", color="steelblue", label="Model")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curve")
    ax.legend()
    plt.tight_layout()
    if save:
        path = FIG_DIR / "calibration_curve.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return fig


def plot_cv_auc_over_time(cv_results: pd.DataFrame, save: bool = True):
    """Plot walk-forward AUC-ROC per fold over time."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(len(cv_results)), cv_results["auc_roc"], "o-", color="steelblue", label="AUC-ROC")
    ax.axhline(0.5, color="red", linestyle="--", linewidth=0.8, label="Random (0.50)")
    ax.axhline(cv_results["auc_roc"].mean(), color="green", linestyle="--",
               linewidth=0.8, label=f"Mean ({cv_results['auc_roc'].mean():.3f})")
    ax.set_xlabel("CV Fold")
    ax.set_ylabel("AUC-ROC")
    ax.set_title("Walk-Forward Cross-Validation AUC-ROC")
    ax.legend()
    plt.tight_layout()
    if save:
        path = FIG_DIR / "cv_auc_over_time.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return fig


def plot_feature_importance(coef_table: pd.DataFrame, top_n: int = 20, save: bool = True):
    """Horizontal bar chart of top features by |coefficient|."""
    df = coef_table.head(top_n).copy()
    colors = ["#d62728" if c > 0 else "#1f77b4" for c in df["coefficient"]]

    fig, ax = plt.subplots(figsize=(8, top_n * 0.4 + 1))
    ax.barh(df["feature"][::-1], df["coefficient"][::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coefficient (standardized)")
    ax.set_title(f"Top {top_n} Features by Coefficient Magnitude")
    plt.tight_layout()
    if save:
        path = FIG_DIR / "feature_importance.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return fig


def plot_correlation_matrix(X: pd.DataFrame, top_n: int = 30, save: bool = True):
    """Heatmap of feature correlations for the top_n features by variance."""
    try:
        import seaborn as sns
    except ImportError:
        print("Install seaborn for correlation heatmap: pip install seaborn")
        return None

    sub = X.dropna(thresh=int(len(X) * 0.5), axis=1)
    # Select top_n by variance
    top = sub.var().nlargest(top_n).index
    corr = sub[top].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    if save:
        path = FIG_DIR / "correlation_matrix.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return fig


def plot_class_distribution(y: pd.Series, threshold: float = -0.05, save: bool = True):
    """Bar chart of target class balance."""
    counts = y.value_counts().sort_index()
    pct_label = f"{abs(threshold):.0%}"
    labels = {0: "No Drawdown", 1: f"Drawdown ≥{pct_label}"}
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar([labels.get(i, str(i)) for i in counts.index], counts.values,
                  color=["steelblue", "tomato"])
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(val), ha="center", va="bottom")
    pct = counts.get(1, 0) / counts.sum() * 100
    ax.set_title(f"Target Distribution — ≥{pct_label} drawdown  ({pct:.1f}% positive)")
    ax.set_ylabel("Count")
    plt.tight_layout()
    if save:
        path = FIG_DIR / "class_distribution.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return fig
