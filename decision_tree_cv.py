import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    cross_val_score,
    KFold,
    StratifiedKFold,
    GridSearchCV,
    train_test_split,
    learning_curve,
)
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import make_classification

# ══════════════════════════════════════════════════════════════════════
# CROSS VALIDATION TO TUNE max_depth FOR DECISION TREES
#
# The core problem:
#   Small max_depth → underfitting  → high bias
#   Large max_depth → overfitting   → high variance
#   We need to find the sweet spot.
#
# Cross validation solves this by:
#   1. Splitting data into K folds
#   2. Training on K-1 folds, testing on 1 fold
#   3. Repeating K times (every fold gets a turn as test)
#   4. Averaging scores across all K runs
#   5. Doing this for every candidate max_depth value
#   6. Picking the max_depth with best average score
#
# This gives an honest estimate of how the model performs
# on unseen data — not just the training data it memorized.
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — CREATE A LARGER DATASET
#
# Our obesity dataset (12 examples) is too small for cross validation.
# With K=5 folds, each fold has only 2-3 examples — unreliable.
#
# We use make_classification to generate a synthetic dataset:
#   m = 200 examples
#   n_features = 5 continuous features
#   n_informative = 3  (only 3 features actually matter)
#   n_redundant = 2    (2 features are noise)
#
# This simulates a realistic scenario where not all features
# are equally useful and overfitting is a real danger.
# ──────────────────────────────────────────────────────────────────────

np.random.seed(42)

X, y = make_classification(
    n_samples=200,        # m = 200 examples
    n_features=5,         # 5 continuous features
    n_informative=3,      # 3 features actually carry signal
    n_redundant=2,        # 2 features are noisy/redundant
    n_classes=2,          # binary classification (0 or 1)
    random_state=42
)

feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
m  = X.shape[0]
nf = X.shape[1]

print("── STEP 1: Dataset ──")
print(f"  X shape : {X.shape}  ({m} examples × {nf} features)")
print(f"  y shape : {y.shape}")
print(f"  Class 1 : {y.sum()} examples")
print(f"  Class 0 : {(1-y).sum()} examples")
print(f"  n_informative=3  n_redundant=2")
print(f"  ← 2 features are noise, overfitting is a real risk here\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — TRAIN/TEST SPLIT FIRST
#
# CRITICAL: always hold out a test set BEFORE any cross validation.
# The test set is touched ONCE at the very end only.
# Cross validation happens only on the training set.
#
# If you use the full dataset for cross validation AND test on it,
# you have data leakage — overly optimistic results.
#
# Split:
#   80% training set (160 examples) → used for cross validation
#   20% test set     (40 examples)  → touched only at the very end
# ──────────────────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for final test
    random_state=42,
    stratify=y          # keep class ratio same in both splits
)

print("── STEP 2: Train/Test split ──")
print(f"  X_train : {X_train.shape}  (used for cross validation)")
print(f"  X_test  : {X_test.shape}   (held out — touched only at the end)")
print(f"  RULE: never touch X_test until final evaluation\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — WHY WE NEED CROSS VALIDATION
#
# Show the problem: training accuracy vs true performance.
# A deep tree memorizes training data → looks perfect → fails on new data.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 3: The overfitting problem ──\n")
print(f"  {'max_depth':<12} {'Train Acc':>10} {'Test Acc':>10} {'Gap':>8}")
print(f"  {'-'*44}")

for d in [1, 3, 5, 10, None]:
    dt = DecisionTreeClassifier(criterion='entropy',
                                max_depth=d, random_state=42)
    dt.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, dt.predict(X_train))
    test_acc  = accuracy_score(y_test,  dt.predict(X_test))
    gap       = train_acc - test_acc
    d_str     = str(d) if d is not None else "None"

    warning = " ← overfitting!" if gap > 0.08 else ""
    print(f"  {d_str:<12} {train_acc:>10.1%} {test_acc:>10.1%} "
          f"{gap:>7.1%}{warning}")

print(f"\n  Problem: max_depth=None gets 100% train acc but poor test acc.")
print(f"  We need cross validation to find the right max_depth.\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — MANUAL K-FOLD CROSS VALIDATION
#
# Show what happens inside cross_val_score step by step.
#
# For each fold:
#   1. Split X_train into train_fold and val_fold
#   2. Train model on train_fold
#   3. Evaluate on val_fold
#   4. Record accuracy
# Average across all K folds → final cross-validation score
#
# This is the exact same process as shown in our Cross Validation lesson.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 4: Manual K-Fold walkthrough (K=5, max_depth=3) ──\n")

K  = 5
dt = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)

# StratifiedKFold keeps class ratio the same in each fold
# Important for imbalanced datasets — each fold sees both classes fairly
skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)

fold_scores = []

print(f"  {'Fold':<6} {'Train size':>12} {'Val size':>10} "
      f"{'Val Accuracy':>14}")
print(f"  {'-'*46}")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):

    # Split into fold-level train and validation
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    # Train on this fold's training portion
    dt.fit(X_tr, y_tr)

    # Evaluate on this fold's validation portion
    val_acc = accuracy_score(y_val, dt.predict(X_val))
    fold_scores.append(val_acc)

    print(f"  Fold {fold}  {len(y_tr):>12}  {len(y_val):>10}  {val_acc:>13.1%}")

mean_score = np.mean(fold_scores)
std_score  = np.std(fold_scores)

print(f"\n  Mean CV accuracy : {mean_score:.4f} ({mean_score:.1%})")
print(f"  Std  CV accuracy : {std_score:.4f}")
print(f"  Reported as      : {mean_score:.3f} ± {std_score:.3f}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — CROSS VALIDATION FOR EACH max_depth (the actual tuning)
#
# Now do what Step 4 showed — but for every candidate max_depth value.
# Pick the max_depth with the highest mean CV accuracy.
#
# cross_val_score() does the same thing as our manual loop above
# but in one line.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 5: Cross validation across all max_depth values ──\n")

# Candidate values to try
depth_candidates = [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, None]

cv_results = {}

print(f"  {'max_depth':<12} {'CV Mean':>10} {'CV Std':>10} "
      f"{'CV Score':>12}")
print(f"  {'-'*48}")

for d in depth_candidates:
    dt = DecisionTreeClassifier(criterion='entropy',
                                max_depth=d, random_state=42)

    # cross_val_score runs K-Fold internally
    # same as our manual loop in Step 4 — just one line
    scores = cross_val_score(
        dt,
        X_train, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='accuracy'
    )

    mean = scores.mean()
    std  = scores.std()
    cv_results[d] = {'mean': mean, 'std': std, 'scores': scores}

    d_str = str(d) if d is not None else "None"
    best_marker = " ← "  if mean == max(
        cv_results[k]['mean'] for k in cv_results) else ""
    print(f"  {d_str:<12} {mean:>10.4f} {std:>10.4f} "
          f"  {mean:.3f}±{std:.3f}{best_marker}")

# Find best max_depth
best_depth = max(cv_results, key=lambda d: cv_results[d]['mean'])
best_mean  = cv_results[best_depth]['mean']
best_std   = cv_results[best_depth]['std']

print(f"\n  Best max_depth : {best_depth}")
print(f"  Best CV score  : {best_mean:.3f} ± {best_std:.3f}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — GRID SEARCH CV (automated version of Step 5)
#
# GridSearchCV automates trying all combinations of hyperparameters.
# It runs cross validation for each combination and finds the best.
#
# Here we tune:
#   max_depth        : controls tree complexity
#   min_samples_split: minimum examples needed to split a node
#   criterion        : entropy vs gini
#
# GridSearchCV tries every combination:
#   11 depths × 3 min_samples × 2 criteria = 66 combinations
#   Each with 5-fold CV = 330 model fits total
# ──────────────────────────────────────────────────────────────────────

print("── STEP 6: GridSearchCV (tune multiple hyperparameters) ──\n")

param_grid = {
    'max_depth'         : [1, 2, 3, 4, 5, 6, 8, 10, None],
    'min_samples_split' : [2, 5, 10],
    'criterion'         : ['entropy', 'gini'],
}

grid_search = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='accuracy',
    n_jobs=-1,          # use all CPU cores
    verbose=0
)

grid_search.fit(X_train, y_train)

print(f"  Total combinations tried: "
      f"{len(grid_search.cv_results_['mean_test_score'])}")
print(f"\n  Best parameters:")
for param, val in grid_search.best_params_.items():
    print(f"    {param:<22}: {val}")
print(f"\n  Best CV accuracy: {grid_search.best_score_:.4f} "
      f"({grid_search.best_score_:.1%})")

# Show top 5 combinations
print(f"\n  Top 5 combinations:")
print(f"  {'Rank':<6} {'max_depth':<12} {'min_samples':<14} "
      f"{'criterion':<12} {'CV Score':>10}")
print(f"  {'-'*58}")

results = grid_search.cv_results_
sorted_idx = np.argsort(results['rank_test_score'])
for rank_i in sorted_idx[:5]:
    params = results['params'][rank_i]
    score  = results['mean_test_score'][rank_i]
    rank   = results['rank_test_score'][rank_i]
    d_str  = str(params['max_depth']) if params['max_depth'] else "None"
    print(f"  {rank:<6} {d_str:<12} {params['min_samples_split']:<14} "
          f"{params['criterion']:<12} {score:>10.4f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — TRAIN FINAL MODEL WITH BEST HYPERPARAMETERS
#
# Now that we know the best max_depth:
#   1. Train on the FULL training set (not just K-1 folds)
#   2. Evaluate on the held-out test set (touched for the first time)
#
# This gives the true generalization performance.
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 7: Final model with best hyperparameters ──\n")

best_model = grid_search.best_estimator_

# Evaluate on held-out test set — first time we touch X_test
test_acc = accuracy_score(y_test, best_model.predict(X_test))

print(f"  Best params : {grid_search.best_params_}")
print(f"  CV accuracy : {grid_search.best_score_:.4f}  "
      f"(estimated during tuning)")
print(f"  Test accuracy: {test_acc:.4f}  "
      f"(true generalization — first time using X_test)")
print(f"\n  CV accuracy ≈ Test accuracy → no data leakage ✓")

print(f"\n  Classification report on test set:")
print(classification_report(y_test, best_model.predict(X_test)))


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — BIAS VARIANCE TRADEOFF SUMMARY
#
# Show the full picture: train vs cv vs test for each max_depth
# ──────────────────────────────────────────────────────────────────────

print("── STEP 8: Bias-Variance tradeoff summary ──\n")
print(f"  {'max_depth':<12} {'Train Acc':>10} {'CV Acc':>10} "
      f"{'Test Acc':>10} {'Diagnosis':>18}")
print(f"  {'-'*64}")

for d in [1, 2, 3, 4, 5, 8, None]:
    dt = DecisionTreeClassifier(criterion='entropy',
                                max_depth=d, random_state=42)
    dt.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, dt.predict(X_train))
    test_acc_ = accuracy_score(y_test,  dt.predict(X_test))
    cv_acc    = cv_results.get(d, {}).get('mean', 0)

    gap = train_acc - test_acc_
    if gap > 0.1:
        diagnosis = "overfit (high variance)"
    elif train_acc < 0.80:
        diagnosis = "underfit (high bias)"
    else:
        diagnosis = "good fit"

    d_str = str(d) if d is not None else "None"
    print(f"  {d_str:<12} {train_acc:>10.1%} {cv_acc:>10.1%} "
          f"{test_acc_:>10.1%} {diagnosis:>18}")

print(f"""
  Reading the table:
    Train Acc >> CV Acc  → overfitting  → reduce max_depth
    Train Acc ≈ CV Acc   → good fit     → this is the sweet spot
    Train Acc low        → underfitting → increase max_depth
""")


# ──────────────────────────────────────────────────────────────────────
# STEP 9 — KEY RULES TO REMEMBER
# ──────────────────────────────────────────────────────────────────────

print("── STEP 9: Key rules ──\n")
print("""
  1. Always split train/test FIRST.
     Never touch test set during hyperparameter tuning.

  2. Use StratifiedKFold for classification.
     Keeps class ratio same across all folds.

  3. cross_val_score — quick way to evaluate one set of params.
     GridSearchCV   — try all combinations automatically.

  4. Report CV score as mean ± std.
     Large std → results are unstable → need more data or simpler model.

  5. Final evaluation on test set only ONCE.
     If you keep adjusting based on test set → data leakage.

  6. CV accuracy ≈ test accuracy → no leakage, model generalizes well.
     CV accuracy >> test accuracy → something went wrong.
""")
