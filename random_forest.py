import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.datasets import make_classification

# ══════════════════════════════════════════════════════════════════════
# RANDOM FOREST — TWO IMPLEMENTATIONS SIDE BY SIDE
#
# Part 1: From scratch — so you understand every step
# Part 2: sklearn    — so you can use it in practice
#
# Formulas used:
#
#   BOOTSTRAP SAMPLE:
#     Pick m indices randomly WITH replacement from [0..m-1]
#
#   GINI IMPURITY (at each node split):
#     G(p₁) = 2 × p₁ × (1-p₁)
#
#   GINI SPLIT CRITERION:
#     Gini_split = (n_left/n) × G(left) + (n_right/n) × G(right)
#     Pick split that MINIMIZES Gini_split
#
#   RANDOM FEATURE SELECTION:
#     max_features = sqrt(n_features)   ← at each split, not each tree
#
#   LEAF PREDICTION (classification):
#     ŷ = majority class in leaf
#     P(class 1) = n_class1 / n_total in leaf
#
#   FOREST PREDICTION:
#     ŷ = majority vote across all T trees
#     P(class 1) = (1/T) × Σ P_t(class 1)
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


# ══════════════════════════════════════════════════════════════════════
# PART 1 — FROM SCRATCH IMPLEMENTATION
# ══════════════════════════════════════════════════════════════════════

print("=" * 62)
print("  PART 1 — FROM SCRATCH")
print("=" * 62)


# ──────────────────────────────────────────────────────────────────────
# SCRATCH FUNCTION 1 — GINI IMPURITY
#
# Formula: G(p₁) = 2 × p₁ × (1-p₁)
#
# p₁ = fraction of class 1 examples in node
# Returns 0 for pure node, 0.5 for 50/50 split
# ──────────────────────────────────────────────────────────────────────

def gini(y):
    """
    Formula: G(p₁) = 2 × p₁ × (1-p₁)

    Returns gini impurity of node.
    0.0 = perfectly pure
    0.5 = maximally impure
    """
    n = len(y)
    if n == 0:
        return 0.0
    p1 = np.sum(y == 1) / n    # fraction of class 1
    return 2 * p1 * (1 - p1)  # G(p₁) = 2p₁(1-p₁)


# ──────────────────────────────────────────────────────────────────────
# SCRATCH FUNCTION 2 — GINI SPLIT CRITERION
#
# Formula:
#   Gini_split = (n_left/n) × G(left) + (n_right/n) × G(right)
#
# We want to MINIMIZE this — lower means purer children.
# ──────────────────────────────────────────────────────────────────────

def gini_split(y_left, y_right):
    """
    Formula: Gini_split = (n_left/n)×G(left) + (n_right/n)×G(right)

    Returns weighted gini after splitting into left and right.
    Lower = better split.
    """
    n       = len(y_left) + len(y_right)
    w_left  = len(y_left)  / n
    w_right = len(y_right) / n
    return w_left * gini(y_left) + w_right * gini(y_right)


# ──────────────────────────────────────────────────────────────────────
# SCRATCH FUNCTION 3 — BOOTSTRAP SAMPLE
#
# Pick m indices randomly WITH replacement.
# On average ~63% unique examples appear, ~37% are out-of-bag.
# ──────────────────────────────────────────────────────────────────────

def bootstrap_sample(X, y):
    """
    Picks m examples WITH replacement.
    Returns sample and the indices used (to track out-of-bag).
    """
    m = X.shape[0]
    # randomly pick m indices WITH replacement
    # some indices appear multiple times, some never appear
    indices = np.random.choice(m, size=m, replace=True)
    return X[indices], y[indices], indices


# ──────────────────────────────────────────────────────────────────────
# SCRATCH FUNCTION 4 — BEST SPLIT FOR ONE NODE
#
# At each node:
#   1. Randomly select max_features features  ← KEY randomness
#   2. Try all midpoint thresholds per feature
#   3. Pick feature+threshold with lowest Gini_split
# ──────────────────────────────────────────────────────────────────────

def best_split(X, y, max_features):
    """
    Finds best feature and threshold to split on.
    Only considers max_features randomly selected features.

    Formula:
      For each selected feature and each midpoint threshold:
        Gini_split = (n_left/n)×G(left) + (n_right/n)×G(right)
      Pick minimum Gini_split.
    """
    n_features  = X.shape[1]
    best_feat   = None
    best_thresh = None
    best_gini   = float('inf')

    # ── KEY: randomly select max_features features ───────────────────
    # This is what makes each tree different from others.
    # Different random subset at every node of every tree.
    selected_features = np.random.choice(
        n_features, size=max_features, replace=False
    )

    for feat_idx in selected_features:
        X_col       = X[:, feat_idx]
        sorted_vals = np.sort(np.unique(X_col))

        # Try every midpoint between adjacent values as threshold
        # midpoint = (x[i] + x[i+1]) / 2
        for i in range(len(sorted_vals) - 1):
            threshold = (sorted_vals[i] + sorted_vals[i+1]) / 2

            left_mask  = X_col <= threshold
            right_mask = X_col >  threshold

            y_left  = y[left_mask]
            y_right = y[right_mask]

            if len(y_left) == 0 or len(y_right) == 0:
                continue

            # Gini_split = (n_left/n)×G(left) + (n_right/n)×G(right)
            gs = gini_split(y_left, y_right)

            if gs < best_gini:
                best_gini   = gs
                best_feat   = feat_idx
                best_thresh = threshold

    return best_feat, best_thresh


# ──────────────────────────────────────────────────────────────────────
# SCRATCH FUNCTION 5 — DECISION TREE NODE
# ──────────────────────────────────────────────────────────────────────

class Node:
    """One node in the decision tree."""
    def __init__(self, feature=None, threshold=None,
                 left=None, right=None, value=None, proba=0.0):
        self.feature   = feature    # feature index to split on
        self.threshold = threshold  # split threshold
        self.left      = left       # left child  (≤ threshold)
        self.right     = right      # right child (> threshold)
        self.value     = value      # prediction (leaf only)
        self.proba     = proba      # P(class 1) (leaf only)

    def is_leaf(self):
        return self.value is not None


# ──────────────────────────────────────────────────────────────────────
# SCRATCH FUNCTION 6 — BUILD ONE DECISION TREE
#
# Same as a regular decision tree EXCEPT:
#   Only considers max_features at each split  ← random forest change
# ──────────────────────────────────────────────────────────────────────

def build_tree(X, y, max_features, max_depth, depth=0, min_samples=2):
    """
    Recursively builds one decision tree.

    Stopping conditions:
      - depth >= max_depth
      - len(y) < min_samples
      - all examples same class (gini=0)

    At each split:
      - randomly select max_features features
      - find best split among those only
    """
    n = len(y)

    # ── Stopping conditions → create leaf node ───────────────────────
    if depth >= max_depth or n < min_samples or gini(y) == 0:
        # Leaf prediction:
        #   majority class  = round(mean(y))
        #   P(class 1)      = mean(y)
        majority = int(np.round(np.mean(y)))
        p1       = float(np.mean(y))
        return Node(value=majority, proba=p1)

    # ── Find best split using random subset of features ───────────────
    feat, thresh = best_split(X, y, max_features)

    if feat is None:    # no valid split found
        majority = int(np.round(np.mean(y)))
        p1       = float(np.mean(y))
        return Node(value=majority, proba=p1)

    # ── Split and recurse ────────────────────────────────────────────
    left_mask  = X[:, feat] <= thresh
    right_mask = X[:, feat] >  thresh

    left  = build_tree(X[left_mask],  y[left_mask],
                       max_features, max_depth, depth+1, min_samples)
    right = build_tree(X[right_mask], y[right_mask],
                       max_features, max_depth, depth+1, min_samples)

    return Node(feature=feat, threshold=thresh,
                left=left, right=right)


# ──────────────────────────────────────────────────────────────────────
# SCRATCH FUNCTION 7 — PREDICT WITH ONE TREE
# ──────────────────────────────────────────────────────────────────────

def predict_tree(node, x):
    """Walk root to leaf, return (class, probability)."""
    if node.is_leaf():
        return node.value, node.proba
    if x[node.feature] <= node.threshold:
        return predict_tree(node.left,  x)
    else:
        return predict_tree(node.right, x)


# ──────────────────────────────────────────────────────────────────────
# SCRATCH FUNCTION 8 — BUILD RANDOM FOREST
#
# Algorithm:
#   FOR each of n_trees:
#     1. Bootstrap sample  ← randomness 1
#     2. Build tree with random features  ← randomness 2
#     3. Add to forest
# ──────────────────────────────────────────────────────────────────────

def build_random_forest(X, y, n_trees=100, max_depth=10,
                        max_features=None, min_samples=2):
    """
    Builds a random forest.

    Randomness 1: each tree trained on bootstrap sample
    Randomness 2: each split considers only max_features features

    Formula for max_features:
      Classification: sqrt(n_features)  ← default
    """
    if max_features is None:
        # Formula: max_features = sqrt(n_features)
        max_features = max(1, int(np.sqrt(X.shape[1])))

    forest = []

    for t in range(n_trees):
        # Randomness 1 — bootstrap sample
        # Pick m examples WITH replacement
        X_sample, y_sample, _ = bootstrap_sample(X, y)

        # Randomness 2 — build tree (random features at each split)
        tree = build_tree(X_sample, y_sample,
                          max_features, max_depth, min_samples=min_samples)
        forest.append(tree)

    return forest


# ──────────────────────────────────────────────────────────────────────
# SCRATCH FUNCTION 9 — PREDICT WITH FOREST
#
# Classification:
#   ŷ = majority vote across all T trees
#   P(class 1) = (1/T) × Σ P_t(class 1)
# ──────────────────────────────────────────────────────────────────────

def predict_forest(forest, X):
    """
    For each example:
      1. Get prediction from every tree
      2. Average probabilities  ← soft voting
      3. Threshold at 0.5

    Formula:
      P(class 1) = (1/T) × Σ P_t(class 1)
      ŷ = 1 if P(class 1) >= 0.5 else 0
    """
    all_probas = []

    for tree in forest:
        probas = [predict_tree(tree, x)[1] for x in X]
        all_probas.append(probas)

    # Average probabilities across all trees
    # Formula: P(class 1) = (1/T) × Σ P_t(class 1)
    mean_probas = np.mean(all_probas, axis=0)   # shape (n_examples,)

    # Apply threshold
    predictions = (mean_probas >= 0.5).astype(int)
    return predictions, mean_probas


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — TRAIN AND EVALUATE FROM SCRATCH
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 2: Training from scratch ──")
print(f"  n_trees=50, max_depth=10, max_features=sqrt({nf})={int(np.sqrt(nf))}")

forest = build_random_forest(
    X_train, y_train,
    n_trees=50,
    max_depth=10,
    max_features=None    # uses sqrt(n_features) automatically
)

print(f"  Trees built: {len(forest)}")

# Predict
scratch_preds, scratch_probas = predict_forest(forest, X_test)
scratch_acc = accuracy_score(y_test, scratch_preds)

print(f"\n── STEP 3: Results from scratch ──")
print(f"  Test Accuracy : {scratch_acc:.4f} ({scratch_acc:.1%})")
print(f"\n  {'Ex':<6} {'Actual':>8} {'P(class1)':>12} "
      f"{'Predicted':>10} {'OK?':>6}")
print(f"  {'-'*46}")
for i in range(min(10, len(y_test))):
    actual = int(y_test[i])
    pred   = int(scratch_preds[i])
    prob   = float(scratch_probas[i])
    mark   = "✓" if actual == pred else "✗"
    print(f"  ex{i+1:<4} {actual:>8} {prob:>12.4f} {pred:>10} {mark:>6}")
print(f"  ... (showing first 10 of {len(y_test)})")


# ══════════════════════════════════════════════════════════════════════
# PART 2 — SKLEARN IMPLEMENTATION
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 62}")
print("  PART 2 — SKLEARN")
print(f"{'=' * 62}")

print("""
  sklearn RandomForestClassifier parameters:

  n_estimators   : number of trees  (default 100)
                   more = better accuracy + slower training

  criterion      : 'gini' (default) or 'entropy'
                   formula: G(p₁) = 2×p₁×(1-p₁)

  max_depth      : max depth per tree  (default None = full tree)
                   Random Forest handles overfitting via averaging
                   so full trees are often fine

  max_features   : features at each split
                   'sqrt' → sqrt(n_features)   ← default, classification
                   'log2' → log2(n_features)
                   int    → exact number
                   float  → fraction of features

  min_samples_split : min examples to split a node  (default 2)

  oob_score      : True → compute free OOB accuracy  (default False)
                   Uses out-of-bag examples for honest eval.
                   No extra cross validation needed.

  n_jobs         : -1 → use all CPU cores  (parallel tree building)

  random_state   : seed for reproducibility
""")

# ──────────────────────────────────────────────────────────────────────
# STEP 4 — CREATE AND TRAIN SKLEARN MODEL
# ──────────────────────────────────────────────────────────────────────

print("── STEP 4: sklearn training ──\n")

rf_sklearn = RandomForestClassifier(
    n_estimators=100,          # build 100 trees
    criterion='gini',          # G(p₁) = 2×p₁×(1-p₁)
    max_depth=None,            # grow full trees
    max_features='sqrt',       # sqrt(n_features) at each split
    min_samples_split=2,
    oob_score=True,            # free cross validation estimate
    n_jobs=-1,                 # use all CPU cores
    random_state=42
)

rf_sklearn.fit(X_train, y_train)

print(f"  Trees built      : {rf_sklearn.n_estimators}")
print(f"  OOB score        : {rf_sklearn.oob_score_:.4f} "
      f"({rf_sklearn.oob_score_:.1%})")
print(f"  ← free accuracy estimate, no extra CV needed")


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — PREDICT AND EVALUATE SKLEARN
# ──────────────────────────────────────────────────────────────────────

sk_preds  = rf_sklearn.predict(X_test)
sk_probas = rf_sklearn.predict_proba(X_test)[:, 1]   # P(class 1)
sk_acc    = accuracy_score(y_test, sk_preds)

print(f"\n── STEP 5: sklearn results ──")
print(f"  Test Accuracy : {sk_acc:.4f} ({sk_acc:.1%})")

print(f"\n  {'Ex':<6} {'Actual':>8} {'P(class1)':>12} "
      f"{'Predicted':>10} {'OK?':>6}")
print(f"  {'-'*46}")
for i in range(min(10, len(y_test))):
    actual = int(y_test[i])
    pred   = int(sk_preds[i])
    prob   = float(sk_probas[i])
    mark   = "✓" if actual == pred else "✗"
    print(f"  ex{i+1:<4} {actual:>8} {prob:>12.4f} {pred:>10} {mark:>6}")
print(f"  ... (showing first 10 of {len(y_test)})")

print(f"\n── Classification report ──\n")
print(classification_report(y_test, sk_preds))


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — FEATURE IMPORTANCE
#
# How it works:
#   For each feature, measure how much it reduced Gini impurity
#   across all splits in all trees.
#   Normalized to sum to 1.0.
#
#   High importance = this feature was used a lot AND reduced
#   impurity a lot when used.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 6: Feature importance ──\n")
print("  How much each feature reduced Gini across all trees:")
print()

importances = rf_sklearn.feature_importances_
sorted_idx  = np.argsort(importances)[::-1]

for rank, fi in enumerate(sorted_idx, 1):
    imp = importances[fi]
    bar = "█" * int(imp * 40)
    print(f"  {rank}. {feature_names[fi]:<12}: {imp:.4f}  {bar}")


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — CROSS VALIDATION
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 7: Cross validation ──\n")

cv_scores = cross_val_score(
    RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    X_train, y_train,
    cv=5,
    scoring='accuracy'
)

print(f"  5-fold CV scores: {cv_scores.round(4)}")
print(f"  Mean            : {cv_scores.mean():.4f} ({cv_scores.mean():.1%})")
print(f"  Std             : {cv_scores.std():.4f}")
print(f"  Reported as     : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
print(f"\n  OOB score  : {rf_sklearn.oob_score_:.4f}  "
      f"← similar to CV, computed for free")
print(f"  CV mean    : {cv_scores.mean():.4f}")
print(f"  Difference : {abs(rf_sklearn.oob_score_ - cv_scores.mean()):.4f}  "
      f"← should be small")


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — EFFECT OF n_estimators (number of trees)
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 8: Effect of n_estimators ──\n")
print(f"  {'n_trees':<10} {'Train Acc':>10} {'Test Acc':>10} {'OOB Score':>11}")
print(f"  {'-'*44}")

for n in [1, 5, 10, 50, 100, 200]:
    rf = RandomForestClassifier(
        n_estimators=n,
        oob_score=(n > 1),   # OOB needs at least 2 trees
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, rf.predict(X_train))
    test_acc_ = accuracy_score(y_test,  rf.predict(X_test))
    oob       = rf.oob_score_ if n > 1 else 0.0
    print(f"  {n:<10} {train_acc:>10.1%} {test_acc_:>10.1%} {oob:>11.4f}")

print(f"\n  More trees → test accuracy stabilizes → no overfitting")
print(f"  Unlike Decision Trees, more depth/trees never hurts RF")


# ──────────────────────────────────────────────────────────────────────
# STEP 9 — SCRATCH vs SKLEARN COMPARISON
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 9: From scratch vs sklearn ──\n")
print(f"  Test Accuracy:")
print(f"    From scratch : {scratch_acc:.4f} ({scratch_acc:.1%})")
print(f"    sklearn      : {sk_acc:.4f} ({sk_acc:.1%})")
print(f"    Difference   : {abs(scratch_acc-sk_acc):.4f}")
print(f"    ← small gap due to sklearn's optimizations\n")

print("""
  WHAT                    FROM SCRATCH          SKLEARN
  ──────────────────────────────────────────────────────────────────
  Gini formula            gini()                criterion='gini'
  Gini split              gini_split()          automatic
  Bootstrap sample        bootstrap_sample()    automatic
  Random features         np.random.choice()    max_features='sqrt'
  Build one tree          build_tree()          automatic
  Build forest            build_random_forest() model.fit(X, y)
  Predict probabilities   predict_forest()      predict_proba()
  Feature importance      not built in          feature_importances_
  OOB score               not built in          oob_score=True
  Parallel training       no                    n_jobs=-1
  Lines of code           ~130 lines            ~10 lines
  ──────────────────────────────────────────────────────────────────
""")
