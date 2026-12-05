"""Evaluation utilities: metrics computation and confusion matrix visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(
    model: object,
    X_test: object,
    y_test: np.ndarray,
    model_name: str,
    evidence_dir: str | Path,
) -> dict[str, object]:
    """Compute classification metrics and save confusion matrix plot."""
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "precision_potable": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall_potable": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_potable": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["non_potable", "potable"],
        zero_division=0,
    )

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["non_potable", "potable"],
        yticklabels=["non_potable", "potable"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}\nAcc: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_").replace("+", "_")
    cm_path = evidence_dir / f"confusion_matrix_{safe_name}.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    return {
        "model_name": model_name,
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "confusion_matrix_path": str(cm_path),
    }
