"""
model.py
--------
Logistic regression modeling pipeline for the Market Drawdown Prediction Model.

Provides:
  - DrawdownModel: end-to-end pipeline (feature selection, training, CV, metrics)
  - walk_forward_cv: time-series walk-forward cross-validation
  - evaluate: comprehensive metrics (AUC, Brier, calibration)
  - interpret: coefficient table, odds ratios, SHAP values

Usage:
    from src.model import DrawdownModel
    m = DrawdownModel()
    m.fit(X, y)
    m.cross_validate(X, y)
    m.interpret()
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.feature_selection import RFECV, SelectKBest
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "model_output"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Minimum training observations before first test fold
MIN_TRAIN_OBS = 120


# ── Helpers ────────────────────────────────────────────────────────────────────

def _align(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Align X and y on index, drop NaN rows."""
    idx = X.index.intersection(y.dropna().index)
    return X.loc[idx].copy(), y.loc[idx].copy()


def _univariate_auc_filter(
    X: pd.DataFrame,
    y: pd.Series,
    top_k: int = 25,
    exclude: list[str] | None = None,
) -> list[str]:
    """Rank features by univariate AUC vs target; return top_k feature names.

    Parameters
    ----------
    exclude : list of column names to skip before ranking (e.g. redundant features
              that cause sign-flipped coefficients due to multicollinearity).
    """
    exclude_set = set(exclude) if exclude else set()
    aucs = {}
    for col in X.columns:
        if col in exclude_set:
            continue
        s = X[col].dropna()
        valid = y.loc[s.index].dropna()
        s = s.loc[valid.index]
        if len(s) < 50 or valid.nunique() < 2:
            aucs[col] = 0.5
            continue
        try:
            a = roc_auc_score(valid, s)
            aucs[col] = max(a, 1 - a)  # flip if inverse relationship
        except Exception:
            aucs[col] = 0.5
    ranked = sorted(aucs, key=aucs.get, reverse=True)
    return ranked[:top_k]


# ── Main model class ───────────────────────────────────────────────────────────

class DrawdownModel:
    """
    Logistic regression model for predicting S&P 500 drawdowns.

    Workflow:
        1. univariate_filter()  → keep top_k features by AUC
        2. fit()                → L1/L2/ElasticNet logistic regression
        3. cross_validate()     → walk-forward time-series CV
        4. select_threshold()   → find optimal classification threshold
        5. interpret()          → coefficients, odds ratios, SHAP
    """

    def __init__(
        self,
        penalty: str = "l2",
        C: float = 1.0,
        class_weight: str | None = None,
        top_k_features: int = 25,
        exclude_features: list[str] | None = None,
        random_state: int = 42,
    ):
        self.penalty = penalty
        self.C = C
        self.class_weight = class_weight
        self.top_k_features = top_k_features
        self.exclude_features = exclude_features
        self.random_state = random_state

        self.selected_features_: list[str] = []
        self.scaler_ = StandardScaler()
        self.model_ = None
        self.threshold_ = 0.5
        self.cv_results_: pd.DataFrame | None = None

    # ── Feature selection ──────────────────────────────────────────────────────

    def univariate_filter(self, X: pd.DataFrame, y: pd.Series) -> list[str]:
        """Step 1: Filter to top_k features by univariate AUC."""
        X_clean, y_clean = _align(X.fillna(X.median()), y)
        selected = _univariate_auc_filter(X_clean, y_clean, top_k=self.top_k_features, exclude=self.exclude_features)
        print(f"Univariate filter: kept {len(selected)}/{X.shape[1]} features")
        return selected

    # ── Training ───────────────────────────────────────────────────────────────

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_names: list[str] | None = None,
    ) -> "DrawdownModel":
        """
        Fit the logistic regression model.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.
        y : pd.Series
            Binary target (0/1).
        feature_names : list[str] | None
            If provided, use only these features (skips univariate filter).
        """
        X_a, y_a = _align(X.fillna(X.median()), y)

        if feature_names is None:
            self.selected_features_ = self.univariate_filter(X_a, y_a)
        else:
            self.selected_features_ = [f for f in feature_names if f in X_a.columns]

        Xs = X_a[self.selected_features_]
        Xs_scaled = self.scaler_.fit_transform(Xs)

        solver = "saga" if self.penalty in ("l1", "elasticnet") else "lbfgs"
        l1_ratio = 0.5 if self.penalty == "elasticnet" else None

        self.model_ = LogisticRegression(
            penalty=self.penalty,
            C=self.C,
            class_weight=self.class_weight,
            solver=solver,
            l1_ratio=l1_ratio,
            max_iter=2000,
            random_state=self.random_state,
        )
        self.model_.fit(Xs_scaled, y_a)
        print(f"Model fitted on {len(y_a)} observations, {len(self.selected_features_)} features.")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted probabilities for class 1."""
        X_filled = X[self.selected_features_].fillna(X[self.selected_features_].median())
        Xs = self.scaler_.transform(X_filled)
        return self.model_.predict_proba(Xs)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """Return binary predictions at a given threshold."""
        t = threshold if threshold is not None else self.threshold_
        return (self.predict_proba(X) >= t).astype(int)

    # ── Cross-validation ───────────────────────────────────────────────────────

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 10,
        gap: int = 1,
    ) -> pd.DataFrame:
        """
        Walk-forward time-series cross-validation with expanding training window.

        Parameters
        ----------
        n_splits : int
            Number of CV folds.
        gap : int
            Number of months skipped between train end and test start (leakage buffer).

        Returns
        -------
        pd.DataFrame
            Per-fold metrics: auc_roc, auc_pr, brier_score, n_train, n_test.
        """
        X_a, y_a = _align(X.replace([np.inf, -np.inf], np.nan).fillna(X.median()), y)

        tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
        records = []

        for fold, (train_idx, test_idx) in enumerate(tscv.split(X_a)):
            if len(train_idx) < MIN_TRAIN_OBS:
                continue

            X_train, X_test = X_a.iloc[train_idx], X_a.iloc[test_idx]
            y_train, y_test = y_a.iloc[train_idx], y_a.iloc[test_idx]

            if y_test.nunique() < 2:
                continue  # skip folds with only one class in test set

            # Feature selection inside fold (train data only — no leakage)
            fold_features = _univariate_auc_filter(X_train, y_train, top_k=self.top_k_features, exclude=self.exclude_features)
            X_train, X_test = X_train[fold_features], X_test[fold_features]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_train)
            X_te_s = scaler.transform(X_test)

            solver = "saga" if self.penalty in ("l1", "elasticnet") else "lbfgs"
            l1_ratio = 0.5 if self.penalty == "elasticnet" else None

            m = LogisticRegression(
                penalty=self.penalty,
                C=self.C,
                class_weight=self.class_weight,
                solver=solver,
                l1_ratio=l1_ratio,
                max_iter=2000,
                random_state=self.random_state,
            )
            m.fit(X_tr_s, y_train)
            probs = m.predict_proba(X_te_s)[:, 1]

            records.append({
                "fold": fold,
                "train_start": y_a.index[train_idx[0]].date(),
                "train_end":   y_a.index[train_idx[-1]].date(),
                "test_start":  y_a.index[test_idx[0]].date(),
                "test_end":    y_a.index[test_idx[-1]].date(),
                "n_train": len(y_train),
                "n_test":  len(y_test),
                "n_pos_test": int(y_test.sum()),
                "auc_roc":    round(roc_auc_score(y_test, probs), 4),
                "auc_pr":     round(average_precision_score(y_test, probs), 4),
                "brier":      round(brier_score_loss(y_test, probs), 4),
            })

        self.cv_results_ = pd.DataFrame(records)
        self._print_cv_summary()
        self.cv_results_.to_csv(RESULTS_DIR / "cv_results.csv", index=False)
        return self.cv_results_

    def _print_cv_summary(self):
        df = self.cv_results_
        if df is None or df.empty:
            return
        print("\n── Cross-Validation Summary ──────────────────────────────")
        print(f"  Folds:      {len(df)}")
        print(f"  AUC-ROC:    {df['auc_roc'].mean():.3f}  ± {df['auc_roc'].std():.3f}")
        print(f"  AUC-PR:     {df['auc_pr'].mean():.3f}  ± {df['auc_pr'].std():.3f}")
        print(f"  Brier:      {df['brier'].mean():.3f}  ± {df['brier'].std():.3f}")
        print("──────────────────────────────────────────────────────────")

    # ── Threshold selection ────────────────────────────────────────────────────

    def select_threshold(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        metric: str = "f1",
    ) -> float:
        """
        Find the classification threshold that maximises `metric` on provided data.

        Parameters
        ----------
        metric : str
            'f1' | 'precision' | 'recall' | 'balanced_accuracy'
        """
        X_a, y_a = _align(X.fillna(X.median()), y)
        probs = self.predict_proba(X_a)
        precision, recall, thresholds = precision_recall_curve(y_a, probs)

        if metric == "f1":
            f1s = 2 * precision * recall / (precision + recall + 1e-9)
            best_idx = np.argmax(f1s[:-1])
        elif metric == "precision":
            best_idx = np.argmax(precision[:-1])
        elif metric == "recall":
            best_idx = np.argmax(recall[:-1])
        else:
            best_idx = len(thresholds) // 2

        self.threshold_ = float(thresholds[best_idx])
        print(f"Optimal threshold ({metric}): {self.threshold_:.3f}")
        return self.threshold_

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, X: pd.DataFrame, y: pd.Series, label: str = "Test") -> dict:
        """
        Full evaluation: AUC-ROC, AUC-PR, Brier, classification report.
        """
        X_a, y_a = _align(X.fillna(X.median()), y)
        probs = self.predict_proba(X_a)
        preds = (probs >= self.threshold_).astype(int)

        metrics = {
            "label":   label,
            "n_obs":   len(y_a),
            "n_pos":   int(y_a.sum()),
            "auc_roc": round(roc_auc_score(y_a, probs), 4),
            "auc_pr":  round(average_precision_score(y_a, probs), 4),
            "brier":   round(brier_score_loss(y_a, probs), 4),
            "f1":      round(f1_score(y_a, preds), 4),
        }

        print(f"\n── {label} Metrics ──")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        print(classification_report(y_a, preds, target_names=["No Drawdown", "Drawdown"]))
        return metrics

    # ── Interpretation ────────────────────────────────────────────────────────

    def coefficient_table(self) -> pd.DataFrame:
        """
        Return a DataFrame with coefficients, odds ratios, and z-scores.
        """
        if self.model_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        coefs = self.model_.coef_[0]
        df = pd.DataFrame({
            "feature":    self.selected_features_,
            "coefficient": coefs,
            "odds_ratio":  np.exp(coefs),
        }).sort_values("coefficient", key=abs, ascending=False)
        df = df.reset_index(drop=True)
        df.to_csv(RESULTS_DIR / "coefficients.csv", index=False)
        return df

    def statsmodels_summary(self, X: pd.DataFrame, y: pd.Series):
        """
        Fit via statsmodels.Logit for full statistical inference output
        (p-values, confidence intervals, pseudo-R²).
        """
        try:
            import statsmodels.api as sm
        except ImportError:
            raise ImportError("Install statsmodels: pip install statsmodels")

        X_a, y_a = _align(X.fillna(X.median()), y)
        Xs = X_a[self.selected_features_]
        Xs_scaled = pd.DataFrame(
            self.scaler_.transform(Xs),
            columns=self.selected_features_,
            index=Xs.index,
        )
        Xs_const = sm.add_constant(Xs_scaled)
        result = sm.Logit(y_a, Xs_const).fit(maxiter=500, disp=False)
        print(result.summary2())

        # Save odds ratios with CIs
        params = result.params
        conf = result.conf_int()
        table = pd.DataFrame({
            "coef":       params,
            "odds_ratio": np.exp(params),
            "ci_lower":   np.exp(conf[0]),
            "ci_upper":   np.exp(conf[1]),
            "pvalue":     result.pvalues,
        })
        table.to_csv(RESULTS_DIR / "statsmodels_odds_ratios.csv")
        return result

    def shap_analysis(self, X: pd.DataFrame, max_display: int = 20):
        """
        Compute SHAP values for the fitted model and return summary DataFrame.
        Requires: pip install shap
        """
        try:
            import shap
        except ImportError:
            raise ImportError("Install shap: pip install shap")

        X_filled = X[self.selected_features_].fillna(X[self.selected_features_].median())
        Xs = pd.DataFrame(
            self.scaler_.transform(X_filled),
            columns=self.selected_features_,
            index=X_filled.index,
        )
        explainer = shap.LinearExplainer(self.model_, Xs, feature_perturbation="interventional")
        shap_values = explainer.shap_values(Xs)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({
            "feature":         self.selected_features_,
            "mean_abs_shap":   mean_abs_shap,
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        shap_df.to_csv(RESULTS_DIR / "shap_importance.csv", index=False)
        print(shap_df.head(max_display).to_string(index=False))
        return shap_df, shap_values

    # ── Hyperparameter tuning ─────────────────────────────────────────────────

    @staticmethod
    def tune_regularization(
        X: pd.DataFrame,
        y: pd.Series,
        selected_features: list[str],
        n_splits: int = 5,
    ) -> dict:
        """
        Use LogisticRegressionCV to find the best C and penalty via
        time-series cross-validation.

        Returns dict with best_C, best_penalty, and cv scores.
        """
        X_a, y_a = _align(X[selected_features].fillna(X[selected_features].median()), y)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_a)

        tscv = TimeSeriesSplit(n_splits=n_splits, gap=1)
        best = {"auc": 0, "C": 1.0, "penalty": "l2"}

        for penalty in ["l2", "l1"]:
            solver = "saga" if penalty == "l1" else "lbfgs"
            m = LogisticRegressionCV(
                Cs=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
                cv=tscv,
                penalty=penalty,
                scoring="roc_auc",
                class_weight="balanced",
                solver=solver,
                max_iter=2000,
                random_state=42,
            )
            m.fit(Xs, y_a)
            auc = m.scores_[1].mean()
            print(f"  penalty={penalty}  best_C={m.C_[0]:.4f}  mean_AUC={auc:.4f}")
            if auc > best["auc"]:
                best.update({"auc": auc, "C": float(m.C_[0]), "penalty": penalty})

        print(f"Best: penalty={best['penalty']}, C={best['C']:.4f}, AUC={best['auc']:.4f}")
        return best


if __name__ == "__main__":
    from src.features import build_features
    from src.target import build_target

    X = build_features(save=False)
    y = build_target(save=False)

    m = DrawdownModel(penalty="l2", C=1.0)
    m.fit(X, y)
    m.cross_validate(X, y, n_splits=8)
    m.select_threshold(X, y)
    m.evaluate(X, y, label="In-Sample")
    print(m.coefficient_table().head(15).to_string(index=False))
