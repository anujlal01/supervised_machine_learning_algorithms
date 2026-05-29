import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ══════════════════════════════════════════════════════════════════════
# LOGISTIC REGRESSION USING SKLEARN
#
# sklearn handles:
#   ✓ sigmoid function
#   ✓ cross entropy loss
#   ✓ gradient descent loop
#   ✓ W and b initialization
#   ✓ gradient computation
#   ✓ weight updates
#
# We still handle:
#   → data preparation
#   → normalization (StandardScaler)
#   → evaluation
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — DATASET
#
# Same dataset as our manual implementation.
# 10 students, 2 features: hours studied and hours slept.
# y = 1 means pass, y = 0 means fail.
# ──────────────────────────────────────────────────────────────────────

X_raw = np.array([
    [2, 5],
    [3, 4],
    [4, 6],
    [5, 7],
    [6, 6],
    [7, 8],
    [8, 7],
    [9, 8],
    [3, 3],
    [7, 5],
])

y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 1])

print("── STEP 1: Dataset ──")
print(f"  X_raw shape : {X_raw.shape}")
print(f"  y     shape : {y.shape}")
print(f"  Pass count  : {y.sum()}")
print(f"  Fail count  : {(1-y).sum()}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — NORMALIZE FEATURES
#
# StandardScaler does exactly (x - mean) / std
# fit_transform learns mean and std AND normalizes in one shot.
#
# IMPORTANT: always fit scaler on training data only.
# Later use scaler.transform (not fit_transform) on new data.
# fit_transform on new data would recalculate mean/std — wrong.
# ──────────────────────────────────────────────────────────────────────

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)    # shape stays (10, 2)

print("── STEP 2: After normalization ──")
print(f"  mean learned by scaler : {scaler.mean_}")
print(f"  std  learned by scaler : {scaler.scale_.round(2)}")
print(f"  X shape                : {X.shape}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — CREATE AND TRAIN THE MODEL
#
# LogisticRegression key parameters:
#
#   C             : inverse of regularization strength.
#                   Large C  = less regularization (more complex model)
#                   Small C  = more regularization (simpler model)
#                   default  = 1.0
#                   same concept as lambda but inverted: C = 1/lambda
#
#   max_iter      : maximum number of iterations (like epochs).
#                   default = 100. increase if model warns about convergence.
#
#   solver        : which optimization algorithm to use.
#                   'lbfgs'     = default, good for small datasets
#                   'saga'      = good for large datasets
#                   'liblinear' = good for binary classification
#
#   random_state  : makes results reproducible
# ──────────────────────────────────────────────────────────────────────

model = LogisticRegression(
    C=1.0,              # regularization strength (default)
    max_iter=1000,      # enough iterations to converge
    solver='lbfgs',     # optimization algorithm
    random_state=42     # reproducibility
)

# fit() is the entire training step
# sklearn internally handles sigmoid, cross entropy, gradients, updates
model.fit(X, y)

print("── STEP 3: Model trained ──")
print(f"  Converged in : {model.n_iter_[0]} iterations")
print(f"  W (coef_)    : {model.coef_}")
print(f"  b (intercept): {model.intercept_}\n")

# W and b interpretation
labels = ["studied", "slept"]
print("── W interpretation ──")
for name, w in zip(labels, model.coef_[0]):
    arrow = "↑ more likely pass" if w > 0 else "↓ less likely pass"
    print(f"  w_{name:<8}: {w:>8.4f}   {arrow}")
print()


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — PREDICT ON NEW STUDENTS
#
# Two types of prediction in sklearn:
#
#   predict()       → returns final class (0 or 1)
#                     applies 0.5 threshold automatically
#
#   predict_proba() → returns probability for each class
#                     shape: (n_samples, 2)
#                     column 0 = probability of class 0 (fail)
#                     column 1 = probability of class 1 (pass)
#
# Always normalize new data using scaler.transform
# NOT scaler.fit_transform (that would refit the scaler)
# ──────────────────────────────────────────────────────────────────────

print("── STEP 4: Predictions on new students ──")

new_students = np.array([
    [2, 4],    # low study, low sleep
    [5, 6],    # mid study, mid sleep
    [9, 8],    # high study, high sleep
    [8, 3],    # high study, low sleep
])

descriptions = [
    "low study,  low sleep ",
    "mid study,  mid sleep ",
    "high study, high sleep",
    "high study, low sleep ",
]

# normalize using SAME scaler — scaler.transform not fit_transform
new_students_scaled = scaler.transform(new_students)

# get probabilities — shape (4, 2)
# column 0 = P(fail), column 1 = P(pass)
probabilities = model.predict_proba(new_students_scaled)

# get final class predictions (0 or 1)
predictions = model.predict(new_students_scaled)

print(f"  {'Description':<26} {'P(fail)':>8} {'P(pass)':>8} {'Result':>10}")
print(f"  {'-'*56}")
for desc, prob, pred in zip(descriptions, probabilities, predictions):
    result = "PASS ✓" if pred == 1 else "FAIL ✗"
    print(f"  {desc:<26} {prob[0]:>8.3f} {prob[1]:>8.3f} {result:>10}")
print()


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — EVALUATE ON TRAINING DATA
#
# sklearn has built-in metrics. Let's use them all.
#
#   accuracy  = correct predictions / total predictions
#
#   confusion matrix:
#               Predicted 0    Predicted 1
#   Actual 0  [  True Neg   ,   False Pos  ]
#   Actual 1  [  False Neg  ,   True Pos   ]
#
#   precision = TP / (TP + FP)  — of all predicted pass, how many truly passed?
#   recall    = TP / (TP + FN)  — of all actual pass, how many did we catch?
#   f1        = 2 × (precision × recall) / (precision + recall)
# ──────────────────────────────────────────────────────────────────────

y_pred = model.predict(X)

accuracy  = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred)
recall    = recall_score(y, y_pred)
f1        = f1_score(y, y_pred)
cm        = confusion_matrix(y, y_pred)

print("── STEP 5: Evaluation ──")
print(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.1f}%)")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")
print(f"  F1 Score  : {f1:.4f}")

print(f"\n  Confusion Matrix:")
print(f"                Predicted Fail  Predicted Pass")
print(f"  Actual Fail        {cm[0][0]}                {cm[0][1]}")
print(f"  Actual Pass        {cm[1][0]}                {cm[1][1]}")

print(f"\n  Full classification report:")
print(classification_report(y, y_pred, target_names=["Fail", "Pass"]))


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — COMPARE MANUAL vs SKLEARN
#
# Both implementations should give similar W and b values.
# Small differences exist because:
#   - sklearn uses a more advanced optimizer (lbfgs vs basic gradient descent)
#   - sklearn's solver converges more precisely
# ──────────────────────────────────────────────────────────────────────

print("── STEP 6: Manual vs sklearn ──")
print(f"  Manual W   : [4.3342, 2.0420]")
print(f"  sklearn W  : {model.coef_[0].round(4)}")
print(f"  Manual b   : 1.2474")
print(f"  sklearn b  : {model.intercept_[0]:.4f}")
print(f"\n  Small differences are normal —")
print(f"  sklearn uses a more precise optimizer than basic gradient descent.")
