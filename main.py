"""
Predictive Modeling Using Machine Learning
--------------------------------------------
Goal: Predict whether a breast tumor is Malignant or Benign
using patient cell-measurement data.

Dataset : Breast Cancer Wisconsin (built into scikit-learn)
Models  : Logistic Regression, Decision Tree, Random Forest
Outputs : Accuracy scores, Confusion Matrices, ROC Curves (saved as PNGs)

Run:  python main.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    classification_report,
)

# ---------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------
data = load_breast_cancer()
X = data.data                # features (30 numeric measurements per tumor)
y = data.target              # 0 = malignant, 1 = benign
feature_names = data.feature_names
target_names = data.target_names   # ['malignant', 'benign']

print("Dataset shape:", X.shape)
print("Classes:", target_names)
print("Class balance:", np.bincount(y), "\n")

# ---------------------------------------------------------
# 2. Train / Test Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Scale features (helps Logistic Regression converge & perform well)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 3. Define Models
# ---------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
}

results = {}  # store accuracy, predictions, probabilities per model

# ---------------------------------------------------------
# 4. Train, Predict, Evaluate
# ---------------------------------------------------------
for name, model in models.items():
    print(f"\n{'='*50}")
    print(f"Training: {name}")
    print(f"{'='*50}")

    # Logistic Regression benefits from scaled data; tree models don't need it
    # but scaling doesn't hurt them, so we use scaled data everywhere for simplicity.
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]  # probability of class "1" (benign)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    results[name] = {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "accuracy": acc,
    }

# ---------------------------------------------------------
# 5. Accuracy Comparison Bar Chart
# ---------------------------------------------------------
plt.figure(figsize=(7, 5))
names = list(results.keys())
accuracies = [results[n]["accuracy"] for n in names]
bars = plt.bar(names, accuracies, color=["#4C72B0", "#DD8452", "#55A868"])
plt.ylim(0.8, 1.0)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.005, f"{acc:.3f}",
              ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "1_accuracy_comparison.png"), dpi=150)
plt.show()

# ---------------------------------------------------------
# 6. Confusion Matrices (one per model)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}\nAccuracy: {res['accuracy']:.3f}")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "2_confusion_matrices.png"), dpi=150)
plt.show()

# ---------------------------------------------------------
# 7. ROC Curves (all models on one plot)
# ---------------------------------------------------------
plt.figure(figsize=(7, 6))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    auc_score = roc_auc_score(y_test, res["y_proba"])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "3_roc_curves.png"), dpi=150)
plt.show()

# ---------------------------------------------------------
# 8. Feature Importance (Random Forest) - bonus insight
# ---------------------------------------------------------
rf_model = results["Random Forest"]["model"]
importances = rf_model.feature_importances_
top_n = 10
top_idx = np.argsort(importances)[-top_n:]

plt.figure(figsize=(8, 6))
plt.barh(np.array(feature_names)[top_idx], importances[top_idx], color="#55A868")
plt.xlabel("Importance")
plt.title(f"Top {top_n} Most Important Features (Random Forest)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "4_feature_importance.png"), dpi=150)
plt.show()

# ---------------------------------------------------------
# 9. Final Summary
# ---------------------------------------------------------
print("\n" + "=" * 50)
print("FINAL SUMMARY")
print("=" * 50)
best_model = max(results, key=lambda n: results[n]["accuracy"])
for name, res in results.items():
    print(f"{name:20s} -> Accuracy: {res['accuracy']:.4f}")
print(f"\nBest performing model: {best_model}")
print(f"All charts saved in the '{OUTPUT_DIR}/' folder.")
