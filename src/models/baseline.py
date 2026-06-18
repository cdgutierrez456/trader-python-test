"""
Modelos baseline para predicción de spikes en índices sintéticos.

Implementa:
- Logistic Regression (baseline mínimo)
- Random Forest
- XGBoost
- Walk-forward validation (correcto para series temporales)
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import MODEL_PARAMS, MODELS_DIR


class SpikePredictor:
    """
    Pipeline de clasificación para predecir spikes en índices sintéticos.

    Soporta múltiples modelos y walk-forward validation.
    """

    MODELS = {
        "logistic": lambda: LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=20,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    def __init__(self, model_type: str = "random_forest"):
        if model_type == "xgboost":
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost no instalado: pip install xgboost")
            self.model = XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                scale_pos_weight=10,  # Compensar desbalance de clases
                eval_metric="aucpr", random_state=42, n_jobs=-1
            )
        else:
            self.model = self.MODELS[model_type]()

        self.model_type = model_type
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None
    ) -> dict:
        """
        Entrena el modelo.

        Returns:
            Dict con métricas de entrenamiento
        """
        self.feature_names = list(X_train.columns)

        # Escalar features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Entrenar
        if self.model_type == "xgboost" and X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_val_scaled, y_val)],
                verbose=False
            )
        else:
            self.model.fit(X_train_scaled, y_train)

        self.is_fitted = True

        # Métricas en training
        y_pred = self.model.predict(X_train_scaled)
        metrics = self._compute_metrics(y_train, y_pred, "train")

        if X_val is not None and y_val is not None:
            val_metrics = self.evaluate(X_val, y_val)
            metrics.update(val_metrics)

        return metrics

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Evalúa el modelo en un conjunto de datos."""
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        y_prob = self.predict_proba(X)

        metrics = self._compute_metrics(y, y_pred, "val")

        # AUC-ROC si hay probabilidades
        if y_prob is not None and len(np.unique(y)) > 1:
            metrics["val_auc_roc"] = roc_auc_score(y, y_prob)

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predice clases (0/1)."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predice probabilidades de spike."""
        X_scaled = self.scaler.transform(X)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X_scaled)[:, 1]
        return None

    def feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Retorna la importancia de features."""
        if not self.is_fitted:
            return pd.DataFrame()

        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            importances = np.abs(self.model.coef_[0])
        else:
            return pd.DataFrame()

        imp_df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False).head(top_n)

        return imp_df

    def save(self, name: str = None):
        """Guarda modelo entrenado."""
        name = name or f"{self.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        path = MODELS_DIR / f"{name}.pkl"
        joblib.dump({
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "model_type": self.model_type,
        }, path)
        print(f"[OK] Modelo guardado: {path}")

    @classmethod
    def load(cls, path: str):
        """Carga un modelo guardado."""
        data = joblib.load(path)
        predictor = cls.__new__(cls)
        predictor.model = data["model"]
        predictor.scaler = data["scaler"]
        predictor.feature_names = data["feature_names"]
        predictor.model_type = data["model_type"]
        predictor.is_fitted = True
        return predictor

    @staticmethod
    def _compute_metrics(y_true, y_pred, prefix: str) -> dict:
        """Calcula métricas de clasificación."""
        return {
            f"{prefix}_precision": precision_score(y_true, y_pred, zero_division=0),
            f"{prefix}_recall": recall_score(y_true, y_pred, zero_division=0),
            f"{prefix}_f1": f1_score(y_true, y_pred, zero_division=0),
        }


def walk_forward_validation(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str = "is_spike",
    model_type: str = "random_forest",
    n_splits: int = 5,
    train_ratio: float = 0.7
) -> dict:
    """
    Walk-forward validation para series temporales.

    A diferencia de k-fold, mantiene el orden temporal:
    cada split usa datos anteriores para entrenar y datos futuros para evaluar.

    Args:
        df: DataFrame con features y target
        feature_cols: Lista de columnas de features
        target_col: Columna objetivo
        model_type: Tipo de modelo
        n_splits: Número de splits
        train_ratio: Proporción de datos para training en cada split

    Returns:
        Dict con métricas promedio y por split
    """
    n = len(df)
    split_size = n // n_splits
    results = []

    print(f"\n{'='*60}")
    print(f"Walk-Forward Validation: {model_type} | {n_splits} splits")
    print(f"{'='*60}")

    for i in range(n_splits):
        # Definir ventanas
        test_start = (i + 1) * split_size
        test_end = min(test_start + split_size, n)
        train_end = test_start
        train_start = max(0, int(train_end * (1 - train_ratio)))

        if test_start >= n:
            break

        # Split
        train_data = df.iloc[train_start:train_end]
        test_data = df.iloc[test_start:test_end]

        X_train = train_data[feature_cols]
        y_train = train_data[target_col]
        X_test = test_data[feature_cols]
        y_test = test_data[target_col]

        # Entrenar y evaluar
        predictor = SpikePredictor(model_type=model_type)
        predictor.train(X_train, y_train)
        metrics = predictor.evaluate(X_test, y_test)

        metrics["split"] = i + 1
        metrics["train_size"] = len(train_data)
        metrics["test_size"] = len(test_data)
        metrics["spike_rate_train"] = y_train.mean()
        metrics["spike_rate_test"] = y_test.mean()
        results.append(metrics)

        print(f"\nSplit {i+1}: train={len(train_data)} | test={len(test_data)}")
        print(f"  Precision: {metrics['val_precision']:.4f}")
        print(f"  Recall:    {metrics['val_recall']:.4f}")
        print(f"  F1:        {metrics['val_f1']:.4f}")
        if "val_auc_roc" in metrics:
            print(f"  AUC-ROC:   {metrics['val_auc_roc']:.4f}")

    # Promedios
    results_df = pd.DataFrame(results)
    avg_metrics = {
        "avg_precision": results_df["val_precision"].mean(),
        "avg_recall": results_df["val_recall"].mean(),
        "avg_f1": results_df["val_f1"].mean(),
        "std_f1": results_df["val_f1"].std(),
    }
    if "val_auc_roc" in results_df.columns:
        avg_metrics["avg_auc_roc"] = results_df["val_auc_roc"].mean()

    print(f"\n{'='*60}")
    print(f"PROMEDIOS:")
    print(f"  Precision: {avg_metrics['avg_precision']:.4f}")
    print(f"  Recall:    {avg_metrics['avg_recall']:.4f}")
    print(f"  F1:        {avg_metrics['avg_f1']:.4f} ± {avg_metrics['std_f1']:.4f}")
    print(f"{'='*60}")

    return {"splits": results, "averages": avg_metrics, "results_df": results_df}
