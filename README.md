# Predictive Modeling Using Machine Learning

A simple supervised learning project that predicts whether a breast tumor
is **Malignant** or **Benign** based on 30 numeric cell-measurement features.

## Dataset
Breast Cancer Wisconsin dataset — built into scikit-learn, no download needed.
- 569 samples, 30 features, 2 classes (malignant / benign)

## Models Compared
1. Logistic Regression
2. Decision Tree
3. Random Forest

## What the Script Does
1. Loads the dataset and splits it into train (80%) / test (20%) sets
2. Scales features using `StandardScaler`
3. Trains all three models
4. Prints accuracy + a full classification report (precision/recall/F1) for each
5. Generates and saves 4 charts to the `outputs/` folder:
   - `1_accuracy_comparison.png` — bar chart comparing model accuracy
   - `2_confusion_matrices.png` — confusion matrix per model
   - `3_roc_curves.png` — ROC curves with AUC scores, all models overlaid
   - `4_feature_importance.png` — top 10 most predictive features (Random Forest)
6. Prints a final summary naming the best-performing model

## How to Run

```bash
# 1. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the project
python main.py
```

Each chart will pop up in a window (close it to move to the next one) and
will also be saved automatically inside `outputs/`.

## Key Concepts You'll Practice
- Train/test splitting and why we stratify on the target
- Feature scaling with `StandardScaler`
- Training multiple classifier types on the same data
- Evaluating with accuracy, precision, recall, F1-score
- Reading a confusion matrix (true positives/negatives, false positives/negatives)
- Reading an ROC curve and interpreting AUC
- Extracting feature importance from tree-based models

## Ideas to Extend
- Swap the dataset for your own CSV (just adjust the loading section)
- Add cross-validation (`cross_val_score`) instead of a single train/test split
- Try hyperparameter tuning with `GridSearchCV`
- Add more models (SVM, KNN, Gradient Boosting)
