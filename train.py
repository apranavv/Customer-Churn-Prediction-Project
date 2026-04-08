"""
train.py — Train, evaluate, and save the best churn prediction model.

Usage:
    python train.py --data data/telco_churn.csv
    python train.py --data data/telco_churn.xlsx
"""

import argparse
import logging
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
)

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Optional imports
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not installed – skipping XGBClassifier.")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed – skipping SHAP explainability.")

# Project imports
sys.path.insert(0, os.path.dirname(__file__))
from utils.preprocessing import load_data, fit_and_transform

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def build_models() -> dict:
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE,
            class_weight="balanced", n_jobs=-1
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            random_state=RANDOM_STATE, use_label_encoder=False,
            eval_metric="logloss", scale_pos_weight=3,
        )
    return models


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_prob),
    }


def print_metrics(name: str, metrics: dict) -> None:
    logger.info(
        "%s → Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | AUC=%.4f",
        name,
        metrics["accuracy"], metrics["precision"],
        metrics["recall"], metrics["f1"], metrics["roc_auc"],
    )


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def log_feature_importance(model, feature_names: list[str], top_n: int = 15) -> None:
    """Log top feature importances for tree-based models."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        logger.info("Top %d feature importances:", top_n)
        for rank, i in enumerate(indices, 1):
            logger.info("  %2d. %-40s %.4f", rank, feature_names[i], importances[i])
    elif hasattr(model, "coef_"):
        coefs = np.abs(model.coef_[0])
        indices = np.argsort(coefs)[::-1][:top_n]
        logger.info("Top %d feature coefficients (abs):", top_n)
        for rank, i in enumerate(indices, 1):
            logger.info("  %2d. %-40s %.4f", rank, feature_names[i], coefs[i])


def compute_shap(model, X_test: np.ndarray, feature_names: list[str]) -> None:
    """Compute and log SHAP summary (tree models only for speed)."""
    if not SHAP_AVAILABLE:
        return
    try:
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            # Use a sample for speed
            sample = X_test[:200]
            shap_values = explainer.shap_values(sample)
            # For binary classification shap_values may be a list
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            top_idx = np.argsort(mean_abs_shap)[::-1][:10]
            logger.info("SHAP top-10 features (mean |SHAP value|):")
            for rank, i in enumerate(top_idx, 1):
                logger.info("  %2d. %-40s %.4f", rank, feature_names[i], mean_abs_shap[i])

            # Save SHAP values for frontend visualisation
            shap_df = pd.DataFrame({
                "feature": [feature_names[i] for i in top_idx],
                "mean_abs_shap": [mean_abs_shap[i] for i in top_idx],
            })
            shap_path = os.path.join(MODELS_DIR, "shap_importance.csv")
            shap_df.to_csv(shap_path, index=False)
            logger.info("SHAP importance saved → %s", shap_path)
    except Exception as exc:
        logger.warning("SHAP computation failed: %s", exc)


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------

def train(data_path: str) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)

    # --- Load & preprocess ------------------------------------------------
    logger.info("Loading data from: %s", data_path)
    df = load_data(data_path)
    logger.info("Dataset shape: %s", df.shape)
    logger.info("Churn distribution:\n%s", df["Churn"].value_counts())

    X, y, label_encoders, scaler, feature_names = fit_and_transform(df)
    logger.info("Preprocessed: X=%s, y=%s", X.shape, y.shape)

    # --- Train/test split -------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    logger.info("Train: %d | Test: %d", len(X_train), len(X_test))

    # --- Train & evaluate all models --------------------------------------
    models = build_models()
    results: dict[str, dict] = {}

    for name, model in models.items():
        logger.info("Training %s ...", name)
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        results[name] = {"model": model, "metrics": metrics}
        print_metrics(name, metrics)
        logger.info("\n%s", classification_report(
            y_test, model.predict(X_test), target_names=["No Churn", "Churn"]
        ))

    # --- Select best model (by ROC-AUC) -----------------------------------
    best_name = max(results, key=lambda k: results[k]["metrics"]["roc_auc"])
    best_model = results[best_name]["model"]
    best_metrics = results[best_name]["metrics"]
    logger.info("Best model: %s (AUC=%.4f)", best_name, best_metrics["roc_auc"])

    # --- Feature importance & SHAP ----------------------------------------
    log_feature_importance(best_model, feature_names)
    compute_shap(best_model, X_test, feature_names)

    # Save feature importance CSV for frontend
    if hasattr(best_model, "feature_importances_"):
        imp = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        imp = np.abs(best_model.coef_[0])
    else:
        imp = np.zeros(len(feature_names))

    fi_df = pd.DataFrame({"feature": feature_names, "importance": imp})
    fi_df = fi_df.sort_values("importance", ascending=False).head(20)
    fi_path = os.path.join(MODELS_DIR, "feature_importance.csv")
    fi_df.to_csv(fi_path, index=False)
    logger.info("Feature importance saved → %s", fi_path)

    # Save evaluation results
    eval_rows = []
    for name, res in results.items():
        row = {"model": name}
        row.update(res["metrics"])
        eval_rows.append(row)
    eval_df = pd.DataFrame(eval_rows).sort_values("roc_auc", ascending=False)
    eval_path = os.path.join(MODELS_DIR, "model_comparison.csv")
    eval_df.to_csv(eval_path, index=False)
    logger.info("Model comparison saved → %s", eval_path)

    # --- Save artifacts ---------------------------------------------------
    artifacts = {
        "model": best_model,
        "label_encoders": label_encoders,
        "scaler": scaler,
        "feature_names": feature_names,
        "best_model_name": best_name,
        "metrics": best_metrics,
    }
    artifact_path = os.path.join(MODELS_DIR, "churn_artifacts.pkl")
    joblib.dump(artifacts, artifact_path)
    logger.info("Artifacts saved → %s", artifact_path)
    logger.info("Training complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train churn prediction model")
    parser.add_argument(
        "--data",
        default="data/telco_churn.csv",
        help="Path to Telco churn dataset (CSV or Excel). "
             "Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn",
    )
    args = parser.parse_args()

    if not os.path.exists(args.data):
        logger.error(
            "Dataset not found at '%s'.\n"
            "Download the Telco Customer Churn dataset from Kaggle:\n"
            "  https://www.kaggle.com/datasets/blastchar/telco-customer-churn\n"
            "Then place it at: %s",
            args.data, args.data,
        )
        sys.exit(1)

    train(args.data)
