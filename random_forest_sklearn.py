import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.datasets import make_classification

# ══════════════════════════════════════════════════════════════════════
# RANDOM FOREST — SKLEARN IMPLEMENTATION
#
# Formulas sklearn handles automatically:
#
#   GINI IMPURITY:
#     G(p₁) = 2 × p₁ × (1-p₁)
#
#   GINI SPLIT CRITERION:
#     Gini_split = (n_left/n) × G(left) + (n_right/n) × G(right)
#     Pick split that MINIMIZES Gini_split
#
#   BOOTSTRAP SAMPLE:
#     Pick m indices randomly WITH replacement
#
#   RANDOM FEATURE SELECTION:
#     max_features = sqrt(n_features) at each split
#
#   FOREST PREDICTION:
#     P(class 1) = (1/T) × Σ P_t(class 1)
#     ŷ = 1 if P(class 1) >= 0.5 else 0
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — DATASET
# ──────────────────────────────────────────────────────────────────────

np.random.seed(42)

X, y = make_classification(
    n_samples=200,
    n_features=5,
    n_informative=3,
    n_redundant=2,
    n_classes=2,
    random_state=42
)

feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

m  = X_train.shape[0]
nf = X_train.shape[1]

print("── STEP 1: Dataset ──")
print(f"  X_train : {X_train.shape}")
print(f"  X_test  : {X_test.shape}")
print(f"  Features: {nf}  (3 informative, 2 redundant)\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — CREATE AND TRAIN THE MODEL
#
# RandomForestClassifier key parameters:
#
#   n_estimators      : number of trees  (default 100)
#                       more = better accuracy, slower training
#                       diminishing returns after ~200-500
#
#   criterion         : impurity measure at each split
#                       'gini'    → G(p₁) = 2×p₁×(1-p₁)  ← default
#                       'entropy' → H(p₁) = -p₁log₂p₁ - (1-p₁)log₂(1-p₁)
#
#   max_depth         : depth per tree  (default None = full tree)
#                       RF handles overfitting via averaging
#                       so full trees are often fine here
#
#   max_features      : features considered at EACH split
#                       'sqrt' → sqrt(n_features)  ← default
#                       'log2' → log2(n_features)
#                       int    → exact number
#                       This is what makes each tree different.
#
#   min_samples_split : min examples to split a node (default 2)
#
#   oob_score         : True → compute free OOB accuracy estimate
#                       Uses out-of-bag examples — no extra CV needed
#                       OOB ≈ cross validation score
#
#   n_jobs            : -1 → use all CPU cores (parallel training)
#
#   random_state      : seed for reproducibility
# ──────────────────────────────────────────────────────────────────────

print("── STEP 2: Create and train model ──\n")

model = RandomForestClassifier(
    n_estimators=100,          # build 100 trees
    criterion='gini',          # G(p₁) = 2×p₁×(1-p₁)
    max_depth=None,            # grow full trees
    max_features='sqrt',       # sqrt(n_features) at each split
    min_samples_split=2,
    oob_score=True,            # free accuracy estimate
    n_jobs=-1,                 # use all CPU cores
    random_state=42
)

# fit() runs the full Random Forest algorithm:
#   For each of 100 trees:
#     1. Bootstrap sample  ← randomness 1
#     2. Build tree with random features at each split  ← randomness 2
model.fit(X_train, y_train)

print(f"  Trees built : {model.n_estimators}")
print(f"  OOB score   : {model.oob_score_:.4f} ({model.oob_score_:.1%})")
print(f"  ← free accuracy estimate using out-of-bag examples\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — PREDICT
#
# predict()       → final class (0 or 1) using majority vote
# predict_proba() → probability per class using soft voting
#
# Soft voting formula:
#   P(class 1) = (1/T) × Σ P_t(class 1)
#   ŷ = 1 if P(class 1) >= 0.5 else 0
# ──────────────────────────────────────────────────────────────────────

print("── STEP 3: Predict ──\n")

predictions   = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]   # P(class 1)
accuracy      = accuracy_score(y_test, predictions)

print(f"  Test Accuracy : {accuracy:.4f} ({accuracy:.1%})\n")

print(f"  {'Ex':<6} {'Actual':>8} {'P(class1)':>12} "
      f"{'Predicted':>10} {'OK?':>6}")
print(f"  {'-'*46}")
for i in range(len(y_test)):
    actual = int(y_test[i])
    pred   = int(predictions[i])
    prob   = float(probabilities[i])
    mark   = "✓" if actual == pred else "✗"
    print(f"  ex{i+1:<4} {actual:>8} {prob:>12.4f} {pred:>10} {mark:>6}")


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — EVALUATE
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 4: Evaluation ──\n")
print(classification_report(y_test, predictions))


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — FEATURE IMPORTANCE
#
# Each feature gets a score = how much it reduced Gini impurity
# across all splits in all trees. Normalized to sum to 1.0.
#
# High score = feature was useful and used a lot.
# Low score  = feature barely contributed.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 5: Feature importance ──\n")

importances = model.feature_importances_
sorted_idx  = np.argsort(importances)[::-1]

for rank, fi in enumerate(sorted_idx, 1):
    imp = importances[fi]
    bar = "█" * int(imp * 40)
    print(f"  {rank}. {feature_names[fi]:<12}: {imp:.4f}  {bar}")


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — CROSS VALIDATION
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 6: Cross validation (5-fold) ──\n")

cv_scores = cross_val_score(
    RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    X_train, y_train,
    cv=5,
    scoring='accuracy'
)

print(f"  Fold scores : {cv_scores.round(4)}")
print(f"  Mean        : {cv_scores.mean():.4f} ({cv_scores.mean():.1%})")
print(f"  Std         : {cv_scores.std():.4f}")
print(f"  Reported as : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
print(f"\n  OOB score   : {model.oob_score_:.4f}  ← similar to CV, free")
print(f"  CV mean     : {cv_scores.mean():.4f}")
print(f"  Difference  : {abs(model.oob_score_ - cv_scores.mean()):.4f}"
      f"  ← should be small")


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — EFFECT OF n_estimators
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 7: Effect of n_estimators ──\n")
print(f"  {'n_trees':<10} {'Train Acc':>10} {'Test Acc':>10} {'OOB':>10}")
print(f"  {'-'*44}")

for n in [1, 5, 10, 50, 100, 200]:
    rf = RandomForestClassifier(
        n_estimators=n,
        oob_score=(n > 1),
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, rf.predict(X_train))
    test_acc_ = accuracy_score(y_test,  rf.predict(X_test))
    oob       = rf.oob_score_ if n > 1 else 0.0
    print(f"  {n:<10} {train_acc:>10.1%} {test_acc_:>10.1%} {oob:>10.4f}")

print(f"\n  More trees → test accuracy stabilizes → no overfitting risk")
print(f"  Unlike single Decision Trees — more trees never hurts")
