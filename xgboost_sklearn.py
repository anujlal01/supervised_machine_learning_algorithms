import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    cross_val_score
)
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier
from scipy.stats import randint, uniform

# ══════════════════════════════════════════════════════════════════════
# XGBOOST — SKLEARN/XGBOOST LIBRARY IMPLEMENTATION
#
# Formulas XGBoost handles automatically:
#
#   INITIAL PREDICTION:
#     ŷ⁰ = log(p / (1-p))   where p = mean(y)
#
#   GRADIENT:  gᵢ = pᵢ - yᵢ
#   HESSIAN:   hᵢ = pᵢ × (1 - pᵢ)
#
#   LEAF WEIGHT:  wⱼ* = -Gⱼ / (Hⱼ + λ)
#
#   SPLIT GAIN:
#     Gain = (1/2)[GL²/(HL+λ) + GR²/(HR+λ) - (GL+GR)²/(HL+HR+λ)] - γ
#
#   UPDATE:  ŷᵢ = ŷᵢ + η × fₜ(xᵢ)
#
#   EARLY STOPPING:
#     Stop when val_loss hasn't improved for `early_stopping_rounds`
#
#   LOG LOSS:
#     J = -(1/m) Σ [y·log(p) + (1-y)·log(1-p)]
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — DATASET
# Same as scratch implementation for direct comparison.
# ──────────────────────────────────────────────────────────────────────

np.random.seed(42)

X, y = make_classification(
    n_samples=500,
    n_features=10,
    n_informative=5,
    n_redundant=3,
    n_classes=2,
    random_state=42
)

# Three-way split: train / val / test
# Train → learning
# Val   → early stopping
# Test  → final honest evaluation (touched ONCE at the end)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("── STEP 1: Dataset ──")
print(f"  X_train : {X_train.shape}")
print(f"  X_val   : {X_val.shape}   ← early stopping monitors this")
print(f"  X_test  : {X_test.shape}   ← final evaluation only")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — ALL XGBOOST HYPERPARAMETERS EXPLAINED
# ──────────────────────────────────────────────────────────────────────

print("""
── STEP 2: XGBoost hyperparameters ──

  BOOSTING PARAMETERS (control the ensemble):
  ─────────────────────────────────────────────────────────────────────
  n_estimators      : number of trees to build
                      more trees + smaller lr = better accuracy
                      use early stopping to find the right number

  learning_rate (η) : shrinkage factor per tree
                      Formula: ŷ += η × fₜ(x)
                      smaller η → need more trees → better generalization
                      typical range: 0.01 to 0.3
                      rule: halve lr → double n_estimators

  TREE PARAMETERS (control each individual tree):
  ─────────────────────────────────────────────────────────────────────
  max_depth         : maximum depth of each tree
                      XGBoost trees are SHALLOW  (3-6 typical)
                      unlike Random Forest where full trees work
                      deeper → more complex → more overfitting risk

  min_child_weight  : minimum sum of hessians in a child node
                      Formula: Hⱼ = Σ hᵢ = Σ pᵢ(1-pᵢ) in leaf j
                      larger → more conservative → less overfitting
                      similar to min_samples_leaf in sklearn

  gamma (γ)         : minimum gain required to make a split
                      Formula: Gain must be > γ to split
                      larger γ → more pruning → simpler trees

  REGULARIZATION PARAMETERS:
  ─────────────────────────────────────────────────────────────────────
  reg_lambda (λ)    : L2 regularization on leaf weights
                      Formula: wⱼ* = -Gⱼ / (Hⱼ + λ)
                      larger λ → smaller leaf weights → less overfitting

  reg_alpha         : L1 regularization on leaf weights
                      pushes some leaf weights to exactly zero
                      useful when many features are irrelevant

  SAMPLING PARAMETERS (add randomness like Random Forest):
  ─────────────────────────────────────────────────────────────────────
  subsample         : fraction of training examples per tree
                      0.8 means 80% of rows sampled each round
                      adds randomness, reduces overfitting

  colsample_bytree  : fraction of features per tree
                      like max_features in Random Forest

  colsample_bylevel : fraction of features per depth level
  colsample_bynode  : fraction of features per split node

  EARLY STOPPING:
  ─────────────────────────────────────────────────────────────────────
  early_stopping_rounds : stop if val metric hasn't improved
                          for this many consecutive rounds
                          keeps model from best round automatically
""")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — BASELINE MODEL WITH EARLY STOPPING
#
# Start with reasonable defaults.
# Use early stopping to find the right n_estimators automatically.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 3: Baseline with early stopping ──\n")

baseline_model = XGBClassifier(
    # Boosting params
    n_estimators=1000,         # set high — early stopping will reduce this
    learning_rate=0.1,         # η: ŷᵢ += 0.1 × fₜ(xᵢ)

    # Tree params
    max_depth=3,               # shallow trees (XGBoost standard)
    min_child_weight=1,        # minimum Σhᵢ in leaf

    # Regularization
    gamma=0,                   # no pruning at start
    reg_lambda=1.0,            # L2: wⱼ* = -Gⱼ/(Hⱼ+1.0)
    reg_alpha=0,               # no L1

    # Sampling
    subsample=0.8,             # 80% rows per tree
    colsample_bytree=0.8,      # 80% features per tree

    # System
    eval_metric='logloss',     # monitor log loss on val set
    early_stopping_rounds=20,  # stop if no improvement for 20 rounds
    random_state=42,
    verbosity=0
)

# Pass validation set via eval_set
# Early stopping monitors val loss and keeps best round
baseline_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

print(f"  Best round (n_estimators): {baseline_model.best_iteration + 1}")
print(f"  Best val log loss        : {baseline_model.best_score:.6f}")

baseline_preds = baseline_model.predict(X_test)
baseline_acc   = accuracy_score(y_test, baseline_preds)
baseline_loss  = log_loss(y_test, baseline_model.predict_proba(X_test))
print(f"  Test accuracy            : {baseline_acc:.4f} ({baseline_acc:.1%})")
print(f"  Test log loss            : {baseline_loss:.4f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — LEARNING RATE vs N_ESTIMATORS RELATIONSHIP
#
# The golden rule:
#   Smaller learning rate + more trees = better generalization
#   early_stopping finds the right n_estimators automatically
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 4: Learning rate vs n_estimators ──\n")
print(f"  {'LR':<8} {'Best Round':>12} {'Val Loss':>12} {'Test Acc':>10}")
print(f"  {'-'*46}")

for lr in [0.3, 0.1, 0.05, 0.01]:
    m = XGBClassifier(
        n_estimators=2000,
        learning_rate=lr,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        eval_metric='logloss',
        early_stopping_rounds=20,
        random_state=42,
        verbosity=0
    )
    m.fit(X_train, y_train,
          eval_set=[(X_val, y_val)],
          verbose=False)

    test_acc = accuracy_score(y_test, m.predict(X_test))
    print(f"  {lr:<8} {m.best_iteration+1:>12} "
          f"{m.best_score:>12.6f} {test_acc:>10.1%}")

print(f"\n  Lower LR needs more rounds but often achieves better results.")
print(f"  Early stopping finds the right n automatically every time.")


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — RANDOMIZED SEARCH FOR HYPERPARAMETER TUNING
#
# Why RandomizedSearchCV over GridSearchCV?
#   XGBoost has many hyperparameters.
#   Full grid = too many combinations.
#   Random search: sample N random combinations.
#   Finds near-optimal result in fraction of the time.
#
# Note: We combine RandomizedSearchCV with early stopping by:
#   - Setting n_estimators high
#   - Using early_stopping_rounds inside XGBClassifier
#   - fit_params passes eval_set to every CV fold
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 5: Randomized search hyperparameter tuning ──\n")

# Define search space — ranges to sample from
param_distributions = {
    'learning_rate'    : uniform(0.01, 0.29),   # sample from [0.01, 0.30]
    'max_depth'        : randint(2, 7),          # sample from [2, 6]
    'min_child_weight' : randint(1, 10),         # sample from [1, 9]
    'gamma'            : uniform(0, 0.5),        # sample from [0.0, 0.5]
    'reg_lambda'       : uniform(0.5, 4.5),      # sample from [0.5, 5.0]
    'reg_alpha'        : uniform(0, 1.0),        # sample from [0.0, 1.0]
    'subsample'        : uniform(0.6, 0.4),      # sample from [0.6, 1.0]
    'colsample_bytree' : uniform(0.6, 0.4),      # sample from [0.6, 1.0]
}

# Base model for search
# n_estimators set high — early stopping handles it
xgb_for_search = XGBClassifier(
    n_estimators=500,
    eval_metric='logloss',
    early_stopping_rounds=15,
    random_state=42,
    verbosity=0
)

# RandomizedSearchCV samples n_iter random combinations
# Each combination is evaluated with 3-fold CV
random_search = RandomizedSearchCV(
    estimator=xgb_for_search,
    param_distributions=param_distributions,
    n_iter=20,              # try 20 random combinations
    cv=3,                   # 3-fold cross validation
    scoring='neg_log_loss', # minimize log loss
    n_jobs=-1,              # use all cores
    random_state=42,
    verbose=0
)

# fit_params passes eval_set to XGBoost inside each CV fold
# This enables early stopping during cross validation
print(f"  Running RandomizedSearchCV (20 combinations × 3 folds = 60 fits)")
print(f"  This may take a moment...\n")

random_search.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

print(f"  Best CV score (neg_log_loss): {random_search.best_score_:.6f}")
print(f"\n  Best hyperparameters found:")
for param, val in sorted(random_search.best_params_.items()):
    if isinstance(val, float):
        print(f"    {param:<22}: {val:.4f}")
    else:
        print(f"    {param:<22}: {val}")

# Show top 5 combinations
print(f"\n  Top 5 combinations:")
results = random_search.cv_results_
sorted_idx = np.argsort(results['rank_test_score'])
print(f"  {'Rank':<6} {'LR':<8} {'Depth':<7} {'Lambda':<8} "
      f"{'Subsample':<11} {'CV Score':>10}")
print(f"  {'-'*54}")
for i in sorted_idx[:5]:
    p     = results['params'][i]
    score = results['mean_test_score'][i]
    rank  = results['rank_test_score'][i]
    print(f"  {rank:<6} {p['learning_rate']:<8.3f} "
          f"{p['max_depth']:<7} {p['reg_lambda']:<8.3f} "
          f"{p['subsample']:<11.3f} {score:>10.6f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — FINAL MODEL WITH BEST PARAMS + EARLY STOPPING
#
# Retrain on full training set using best hyperparameters.
# Use early stopping to find final n_estimators.
# Evaluate on test set ONCE.
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 6: Final model with best params ──\n")

best_params = random_search.best_params_

final_model = XGBClassifier(
    n_estimators=1000,                              # high — early stop handles it
    learning_rate=best_params['learning_rate'],
    max_depth=best_params['max_depth'],
    min_child_weight=best_params['min_child_weight'],
    gamma=best_params['gamma'],
    reg_lambda=best_params['reg_lambda'],
    reg_alpha=best_params['reg_alpha'],
    subsample=best_params['subsample'],
    colsample_bytree=best_params['colsample_bytree'],
    eval_metric='logloss',
    early_stopping_rounds=20,
    random_state=42,
    verbosity=0
)

final_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

print(f"  Best round  : {final_model.best_iteration + 1}")
print(f"  Val loss    : {final_model.best_score:.6f}")

final_preds = final_model.predict(X_test)
final_proba = final_model.predict_proba(X_test)
final_acc   = accuracy_score(y_test, final_preds)
final_loss  = log_loss(y_test, final_proba)

print(f"  Test accuracy : {final_acc:.4f} ({final_acc:.1%})")
print(f"  Test log loss : {final_loss:.6f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — FEATURE IMPORTANCE
#
# XGBoost provides three types of feature importance:
#
#   'weight'  : how many times a feature is used to split
#   'gain'    : average gain from splits using this feature
#               ← most meaningful, use this one
#   'cover'   : average number of examples covered by splits
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 7: Feature importance (by gain) ──\n")

importances = final_model.get_booster().get_score(importance_type='gain')
feature_names = [f'feature_{i}' for i in range(X.shape[1])]

# Sort by importance
sorted_imp = sorted(importances.items(),
                    key=lambda x: x[1], reverse=True)

print(f"  {'Feature':<14} {'Gain':>10}  Bar")
print(f"  {'-'*45}")
max_imp = max(v for _, v in sorted_imp)
for feat, gain in sorted_imp:
    bar = "█" * int(gain / max_imp * 30)
    print(f"  {feat:<14} {gain:>10.2f}  {bar}")


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — MONITORING TRAINING CURVES
#
# Show train vs val loss per round to understand:
#   - when overfitting starts
#   - where early stopping fired
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 8: Training curve ──\n")
print(f"  {'Round':<8} {'Train Loss':>12} {'Val Loss':>12} {'Status':>12}")
print(f"  {'-'*48}")

evals_result = final_model.evals_result()
train_losses = evals_result['validation_0']['logloss']
best_round   = final_model.best_iteration

rounds_to_show = list(range(0, min(len(train_losses), 20), 2))
if best_round not in rounds_to_show:
    rounds_to_show.append(best_round)
rounds_to_show.sort()

for r in rounds_to_show:
    if r < len(train_losses):
        t_loss = train_losses[r]
        status = "← BEST" if r == best_round else ""
        print(f"  {r+1:<8} {t_loss:>12.6f} {'N/A':>12} {status:>12}")

print(f"\n  Final model uses round {best_round+1} (best val loss)")


# ──────────────────────────────────────────────────────────────────────
# STEP 9 — FULL COMPARISON TABLE
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 9: Full comparison ──\n")
print(f"  {'Model':<35} {'Test Acc':>10} {'Test Loss':>12}")
print(f"  {'-'*60}")

models_results = [
    ("Baseline (defaults + early stop)", baseline_acc, baseline_loss),
    ("Best params + early stop",         final_acc,    final_loss),
]

for name, acc, loss in models_results:
    print(f"  {name:<35} {acc:>10.1%} {loss:>12.6f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 10 — SUMMARY OF KEY WORKFLOW
# ──────────────────────────────────────────────────────────────────────

print(f"""
── STEP 10: Key workflow rules ──

  1. ALWAYS use early stopping
     → Set n_estimators=1000, let early_stopping find the right round
     → Never guess n_estimators manually

  2. Tune learning_rate and max_depth first
     → Biggest impact on accuracy
     → Lower lr + more rounds = almost always better

  3. Use RandomizedSearchCV not GridSearchCV
     → XGBoost has too many parameters for full grid
     → 20-50 random combinations finds near-optimal solution

  4. Monitor both train AND val loss
     → Train loss always goes down
     → Val loss going up = overfitting = early stop fires

  5. Three-way split: train / val / test
     → Val set for early stopping
     → Test set touched ONCE at the very end
     → Never tune based on test set

  6. Typical starting hyperparameters:
     learning_rate    = 0.05-0.1
     max_depth        = 3-5        ← shallow trees for XGBoost
     subsample        = 0.8
     colsample_bytree = 0.8
     reg_lambda       = 1.0
     early_stopping   = 20-50 rounds
""")
