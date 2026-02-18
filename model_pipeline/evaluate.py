"""
Model evaluation on test set.
Production-ready evaluation script.
"""

import os
import json
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_recall_curve,
    average_precision_score,
    f1_score
)

from config import TEST_DIR, MODEL_PATH, CLASS_NAMES, BATCH_SIZE, LOGS_DIR, MODEL_THRESHOLD


# ----------------------------------------------------------
# Configuration
# ----------------------------------------------------------
THRESHOLD = MODEL_THRESHOLD
SWEEP_THRESHOLDS = np.arange(0.1, 1.0, 0.1)


# ----------------------------------------------------------
# Main Evaluation Function
# ----------------------------------------------------------
def evaluate_model():
    print("=" * 60)
    print("PHASE 7: MODEL EVALUATION")
    print("=" * 60)

    # -------------------------
    # Load Model
    # -------------------------
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"\nModel loaded: {MODEL_PATH}")

    # -------------------------
    # Load Test Dataset
    # -------------------------
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        batch_size=BATCH_SIZE,
        image_size=(224, 224),
        shuffle=False
    )

    # Apply MobileNetV2 preprocessing
    normalization = tf.keras.applications.mobilenet_v2.preprocess_input
    test_ds = test_ds.map(lambda x, y: (normalization(x), y))

    # -------------------------
    # Run Predictions
    # -------------------------
    print("\nRunning predictions...")

    y_true = []
    y_pred_proba = []

    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred_proba.extend(predictions.flatten())

    y_true = np.array(y_true).astype(int)
    y_pred_proba = np.array(y_pred_proba)
    y_pred = (y_pred_proba > THRESHOLD).astype(int)

    # -------------------------
    # Results
    # -------------------------
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    # Accuracy
    accuracy = accuracy_score(y_true, y_pred)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    print("\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              FAKE    REAL")
    print(f"Actual FAKE   {cm[0][0]:<6}  {cm[0][1]:<6}")
    print(f"       REAL   {cm[1][0]:<6}  {cm[1][1]:<6}")

    # Classification Report
    print("\nClassification Report:")
    report_text = classification_report(
        y_true, y_pred,
        target_names=["FAKE", "REAL"],
        digits=4
    )
    print(report_text)

    print(f"\nOverall Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Inference/Evaluation threshold: {THRESHOLD:.2f}")

    # -------------------------
    # ROC-AUC and PR-AUC
    # -------------------------
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = auc(recall_curve, precision_curve)
    avg_precision = average_precision_score(y_true, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    os.makedirs(LOGS_DIR, exist_ok=True)
    roc_path = os.path.join(LOGS_DIR, "roc_curve.png")
    plt.savefig(roc_path)
    plt.close()

    print(f"\nROC curve saved: {roc_path}")
    print(f"AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")

    # -------------------------
    # Threshold sweep (0.1 -> 0.9)
    # -------------------------
    sweep_results = []
    for threshold in SWEEP_THRESHOLDS:
        sweep_pred = (y_pred_proba > threshold).astype(int)
        sweep_f1 = f1_score(y_true, sweep_pred, average="weighted", zero_division=0)
        sweep_acc = accuracy_score(y_true, sweep_pred)
        sweep_results.append({
            "threshold": float(round(threshold, 2)),
            "accuracy": float(sweep_acc),
            "f1_weighted": float(sweep_f1),
        })

    best_threshold_result = max(sweep_results, key=lambda row: row["f1_weighted"])
    best_threshold = best_threshold_result["threshold"]
    best_f1 = best_threshold_result["f1_weighted"]
    print(f"\nBest threshold by weighted F1 (sweep): {best_threshold:.2f} (F1={best_f1:.4f})")

    # -------------------------
    # Confusion Matrix Plot
    # -------------------------
    plt.figure(figsize=(6, 6))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["FAKE", "REAL"])
    plt.yticks(tick_marks, ["FAKE", "REAL"])

    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, cm[i, j],
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()

    cm_path = os.path.join(LOGS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()

    print(f"Confusion matrix saved: {cm_path}")

    # -------------------------
    # Success Criteria
    # -------------------------
    print("\n" + "=" * 60)
    print("SUCCESS CRITERIA CHECK")
    print("=" * 60)

    report_dict = classification_report(
        y_true, y_pred,
        target_names=["FAKE", "REAL"],
        output_dict=True
    )

    fake_recall = report_dict["FAKE"]["recall"]
    real_recall = report_dict["REAL"]["recall"]
    fake_precision = report_dict["FAKE"]["precision"]
    weighted_f1_at_inference_threshold = report_dict["weighted avg"]["f1-score"]

    criteria = [
        (accuracy >= 0.90, f"Overall Accuracy >= 90%: {accuracy:.2%}"),
        (fake_recall >= 0.85, f"FAKE Recall >= 85%: {fake_recall:.2%}"),
        (real_recall >= 0.80, f"REAL Recall >= 80%: {real_recall:.2%}"),
        (fake_precision >= 0.85, f"FAKE Precision >= 85%: {fake_precision:.2%}"),
        (weighted_f1_at_inference_threshold >= 0.85, f"F1-Score >= 85%: {weighted_f1_at_inference_threshold:.2%}")
    ]

    for passed, message in criteria:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{status} {message}")

    if all(c[0] for c in criteria):
        print("\n[SUCCESS] Model meets all criteria!")
    else:
        print("\n[WARNING] Model needs improvement")

    # -------------------------
    # Save machine-readable metrics
    # -------------------------
    metrics_path = os.path.join(LOGS_DIR, "metrics.json")
    best_threshold_path = os.path.join(LOGS_DIR, "best_threshold.json")

    metrics_payload = {
        "model_path": MODEL_PATH,
        "inference_threshold": float(THRESHOLD),
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "average_precision": float(avg_precision),
        "f1_weighted_at_inference_threshold": float(weighted_f1_at_inference_threshold),
        "threshold_sweep": sweep_results,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    best_threshold_payload = {
        "best_threshold_by_weighted_f1": float(best_threshold),
        "best_weighted_f1": float(best_f1),
        "inference_threshold": float(THRESHOLD),
        "note": "Inference threshold remains config-driven to stay consistent with web inference."
    }
    with open(best_threshold_path, "w", encoding="utf-8") as f:
        json.dump(best_threshold_payload, f, indent=2)

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved best threshold summary: {best_threshold_path}")

    print("\n" + "=" * 60)
    print("PHASE 7 COMPLETE")
    print("=" * 60)

    return accuracy, report_dict


if __name__ == "__main__":
    evaluate_model()
