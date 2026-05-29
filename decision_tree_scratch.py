import numpy as np

# ══════════════════════════════════════════════════════════════════════
# DECISION TREE FROM SCRATCH — CONTINUOUS FEATURES
#
# All formulas used:
#
#   ENTROPY:
#     H(p₁) = -p₁ log₂(p₁) - (1-p₁) log₂(1-p₁)
#     where p₁ = fraction of class 1 examples in node
#
#   INFORMATION GAIN:
#     IG = H(parent) - [ (n_left/n) × H(left) + (n_right/n) × H(right) ]
#
#   THRESHOLD (continuous features):
#     Try every midpoint between adjacent sorted values.
#     midpoint = (x[i] + x[i+1]) / 2
#     Pick threshold with highest IG.
#
#   PREDICTION:
#     Follow branches from root to leaf.
#     Leaf predicts majority class.
#
# Dataset: predict whether a person is obese (1) or not (0)
# Features: weight (kg), height (cm), age (years)  ← all continuous
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — DATASET
#
# All three features are continuous with large ranges:
#   weight : 50–120 kg
#   height : 155–195 cm
#   age    : 20–60 years
#
# X shape: (m, n_features) = (12, 3)
# y shape: (m,)             = (12,)
#   y = 1 → obese
#   y = 0 → not obese
# ──────────────────────────────────────────────────────────────────────

X = np.array([
    # weight  height  age
    [  55,    175,    25],
    [  60,    180,    30],
    [  65,    170,    22],
    [  70,    165,    35],
    [  75,    160,    40],
    [  80,    155,    45],
    [  85,    170,    28],
    [  90,    165,    50],
    [  95,    175,    38],
    [ 100,    160,    55],
    [ 110,    168,    42],
    [ 120,    162,    48],
], dtype=float)

y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1])

feature_names = ['weight', 'height', 'age']
m  = X.shape[0]   # 12 examples
nf = X.shape[1]   # 3 features

print("── STEP 1: Dataset ──")
print(f"  X shape : {X.shape}  (m={m} examples × {nf} features)")
print(f"  y shape : {y.shape}")
print(f"  Class 1 (obese)    : {y.sum():.0f} examples")
print(f"  Class 0 (not obese): {(1-y).sum():.0f} examples")
print(f"\n  Features: {feature_names}  ← all continuous")
print(f"  weight range: {X[:,0].min():.0f}–{X[:,0].max():.0f} kg")
print(f"  height range: {X[:,1].min():.0f}–{X[:,1].max():.0f} cm")
print(f"  age    range: {X[:,2].min():.0f}–{X[:,2].max():.0f} years\n")


# ══════════════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# FUNCTION 1 — ENTROPY
#
# Formula:
#   H(p₁) = -p₁ log₂(p₁) - (1-p₁) log₂(1-p₁)
#
# where:
#   p₁ = number of class 1 examples / total examples in node
#
# Intuition:
#   H = 0.0  →  all same class  →  perfectly pure
#   H = 1.0  →  50/50 split     →  maximally impure
#
# Edge cases:
#   p₁ = 0  →  log₂(0) is undefined → treat as 0 (0 × log(0) = 0)
#   p₁ = 1  →  log₂(1) = 0          → second term = 0
# ──────────────────────────────────────────────────────────────────────

def entropy(y):
    """
    Formula: H(p₁) = -p₁ log₂(p₁) - (1-p₁) log₂(1-p₁)

    Args:
        y: array of class labels (0 or 1)
    Returns:
        entropy value between 0 and 1
    """
    n = len(y)
    if n == 0:
        return 0.0

    # p₁ = fraction of class 1 examples
    p1 = np.sum(y == 1) / n

    # Edge cases: pure node — entropy = 0
    if p1 == 0 or p1 == 1:
        return 0.0

    # H(p₁) = -p₁ log₂(p₁) - (1-p₁) log₂(1-p₁)
    p0 = 1 - p1
    H  = -p1 * np.log2(p1) - p0 * np.log2(p0)
    return H

print("── Entropy sanity check ──")
print(f"  All class 0       : H = {entropy(np.array([0,0,0,0])):.4f}  (expected 0)")
print(f"  50/50 split       : H = {entropy(np.array([0,0,1,1])):.4f}  (expected 1)")
print(f"  All class 1       : H = {entropy(np.array([1,1,1,1])):.4f}  (expected 0)")
print(f"  3 class1, 1 class0: H = {entropy(np.array([1,1,1,0])):.4f}")
print()


# ──────────────────────────────────────────────────────────────────────
# FUNCTION 2 — INFORMATION GAIN FOR ONE THRESHOLD
#
# Formula:
#   IG = H(parent) - [ (n_left/n) × H(left) + (n_right/n) × H(right) ]
#
# where:
#   H(parent)  = entropy of all examples at this node
#   n_left     = number of examples going left  (feature ≤ threshold)
#   n_right    = number of examples going right (feature > threshold)
#   H(left)    = entropy of left group
#   H(right)   = entropy of right group
#   n_left/n   = weight of left child  (fraction of examples)
#   n_right/n  = weight of right child (fraction of examples)
#
# Weighted average because larger groups matter more.
# ──────────────────────────────────────────────────────────────────────

def information_gain(y_parent, y_left, y_right):
    """
    Formula: IG = H(parent) - [(n_left/n)×H(left) + (n_right/n)×H(right)]

    Args:
        y_parent: labels at current node (before split)
        y_left:   labels going left  (feature ≤ threshold)
        y_right:  labels going right (feature > threshold)
    Returns:
        information gain — higher is better
    """
    n       = len(y_parent)
    n_left  = len(y_left)
    n_right = len(y_right)

    # Avoid splitting into empty groups
    if n_left == 0 or n_right == 0:
        return 0.0

    # H(parent) — entropy before split
    H_parent = entropy(y_parent)

    # Weighted child entropies
    # (n_left/n) × H(left) + (n_right/n) × H(right)
    w_left  = n_left  / n
    w_right = n_right / n
    H_children = w_left * entropy(y_left) + w_right * entropy(y_right)

    # IG = H(parent) - weighted child entropy
    IG = H_parent - H_children
    return IG


# ──────────────────────────────────────────────────────────────────────
# FUNCTION 3 — FIND BEST SPLIT FOR ONE FEATURE (continuous)
#
# For continuous features:
#   1. Sort examples by feature value
#   2. Try every midpoint between adjacent values as threshold
#      midpoint = (x[i] + x[i+1]) / 2
#   3. For each threshold, calculate information gain
#   4. Return threshold with highest information gain
#
# Why midpoints?
#   Using midpoints ensures the boundary sits cleanly between
#   two different values. This avoids splitting at a value that
#   belongs to one group.
# ──────────────────────────────────────────────────────────────────────

def best_threshold_for_feature(X_col, y):
    """
    Finds the best threshold for one continuous feature.

    Args:
        X_col: feature values for all examples  shape (m,)
        y:     class labels                      shape (m,)
    Returns:
        best_threshold: float — the winning split point
        best_ig:        float — information gain at that threshold
    """
    # Step 1 — Get all unique sorted values
    sorted_values = np.sort(np.unique(X_col))

    best_threshold = None
    best_ig        = -1.0

    # Step 2 — Try every midpoint between adjacent sorted values
    # midpoint = (x[i] + x[i+1]) / 2
    for i in range(len(sorted_values) - 1):
        threshold = (sorted_values[i] + sorted_values[i+1]) / 2

        # Step 3 — Split examples at this threshold
        # Left:  feature ≤ threshold
        # Right: feature > threshold
        left_mask  = X_col <= threshold
        right_mask = X_col >  threshold

        y_left  = y[left_mask]
        y_right = y[right_mask]

        # Step 4 — Calculate information gain for this threshold
        # IG = H(parent) - [(n_left/n)×H(left) + (n_right/n)×H(right)]
        ig = information_gain(y, y_left, y_right)

        # Step 5 — Keep the threshold with highest IG
        if ig > best_ig:
            best_ig        = ig
            best_threshold = threshold

    return best_threshold, best_ig


# ──────────────────────────────────────────────────────────────────────
# FUNCTION 4 — FIND BEST SPLIT ACROSS ALL FEATURES
#
# For each feature:
#   Find best threshold → get best IG for that feature
# Pick the feature+threshold with highest IG overall.
# ──────────────────────────────────────────────────────────────────────

def best_split(X, y, feature_names):
    """
    Finds the best feature AND threshold to split on.

    Returns:
        best_feature_idx: column index of winning feature
        best_threshold:   winning threshold value
        best_ig:          information gain of this split
    """
    best_feature_idx = None
    best_threshold   = None
    best_ig          = -1.0

    # Try every feature
    for feature_idx in range(X.shape[1]):
        X_col = X[:, feature_idx]   # all values for this feature

        # Find best threshold for this feature
        threshold, ig = best_threshold_for_feature(X_col, y)

        # Keep the best across all features
        if ig > best_ig:
            best_ig          = ig
            best_threshold   = threshold
            best_feature_idx = feature_idx

    return best_feature_idx, best_threshold, best_ig


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — SHOW BEST SPLIT AT ROOT (verbose walkthrough)
#
# Walk through what the algorithm does at the root node.
# Try all three features and all their thresholds.
# Show which wins.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 2: Best split search at root ──\n")

H_root = entropy(y)
print(f"  Root node: {m} examples, {int(y.sum())} class-1, {int((1-y).sum())} class-0")
print(f"  H(root) = {H_root:.4f}\n")

for fi, fname in enumerate(feature_names):
    X_col  = X[:, fi]
    sorted_vals = np.sort(np.unique(X_col))
    print(f"  Feature: {fname}")
    print(f"  Sorted values: {sorted_vals}")

    best_t, best_ig_f = best_threshold_for_feature(X_col, y)

    # Show a few midpoints explicitly
    midpoints = [(sorted_vals[i]+sorted_vals[i+1])/2
                 for i in range(len(sorted_vals)-1)]
    print(f"  Midpoints tried: {[round(mp,1) for mp in midpoints]}")
    print(f"  Best threshold : {fname} > {best_t:.1f}")
    print(f"  Best IG        : {best_ig_f:.4f}\n")

# Overall best
best_fi, best_t, best_ig = best_split(X, y, feature_names)
print(f"  ══ WINNER: '{feature_names[best_fi]} > {best_t:.1f}'")
print(f"     Information Gain = {best_ig:.4f}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — THE DECISION TREE NODE
#
# Each node stores:
#   feature_idx  : which feature to split on
#   threshold    : the split value  (feature ≤ threshold → left)
#   left         : left child node  (feature ≤ threshold)
#   right        : right child node (feature > threshold)
#   value        : majority class (only set for leaf nodes)
#   depth        : depth of this node in the tree
# ──────────────────────────────────────────────────────────────────────

class Node:
    """
    Represents one node in the decision tree.

    Internal node: has feature_idx, threshold, left, right
    Leaf node    : has value (majority class prediction)
    """
    def __init__(self,
                 feature_idx=None,
                 threshold=None,
                 left=None,
                 right=None,
                 value=None,
                 depth=0,
                 ig=0.0,
                 n_samples=0):

        self.feature_idx = feature_idx  # which feature to split on
        self.threshold   = threshold    # split value
        self.left        = left         # left child  (≤ threshold)
        self.right       = right        # right child (> threshold)
        self.value       = value        # prediction (leaf nodes only)
        self.depth       = depth        # depth in tree
        self.ig          = ig           # information gain of this split
        self.n_samples   = n_samples    # number of examples at this node

    def is_leaf(self):
        return self.value is not None


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — BUILD THE TREE (recursive)
#
# Algorithm:
#   build_tree(X, y, depth):
#     1. Check stopping conditions
#        - Max depth reached
#        - Too few examples
#        - Node is already pure (H=0)
#     2. If stopping → create leaf node → predict majority class
#     3. Else → find best split (feature + threshold)
#     4. Split examples into left and right groups
#     5. Recursively build left and right subtrees
#     6. Return internal node
# ──────────────────────────────────────────────────────────────────────

def build_tree(X, y, depth=0, max_depth=3, min_samples=2, verbose=True):
    """
    Recursively builds the decision tree.

    Stopping conditions:
      - depth >= max_depth
      - len(y) < min_samples
      - entropy(y) == 0  (pure node)

    Args:
        X:           features at this node  shape (n, n_features)
        y:           labels at this node    shape (n,)
        depth:       current depth
        max_depth:   maximum allowed depth
        min_samples: minimum examples to split
        verbose:     print the build process
    Returns:
        Node object
    """
    n = len(y)
    H = entropy(y)

    indent = "  " * depth   # visual indentation

    if verbose:
        p1 = np.sum(y==1)/n if n > 0 else 0
        print(f"{indent}Depth {depth} | n={n} | H={H:.3f} | p1={p1:.2f}")

    # ── STOPPING CONDITIONS ─────────────────────────────────────────
    # 1. Max depth reached
    # 2. Too few examples to split
    # 3. Node is already pure (H=0) → no gain from splitting further
    if depth >= max_depth or n < min_samples or H == 0:
        # Leaf node — predict majority class
        # majority = class with more examples
        majority_class = int(np.round(np.mean(y)))
        if verbose:
            reason = ("max_depth" if depth >= max_depth else
                      "min_samples" if n < min_samples else "pure")
            print(f"{indent}→ LEAF (reason: {reason}) "
                  f"predict={majority_class}")
        return Node(value=majority_class, depth=depth, n_samples=n)

    # ── FIND BEST SPLIT ─────────────────────────────────────────────
    # For each feature: try all midpoint thresholds
    # Pick feature+threshold with highest information gain
    # IG = H(parent) - [(n_left/n)×H(left) + (n_right/n)×H(right)]
    best_fi, best_t, best_ig = best_split(X, y, feature_names)

    if verbose:
        print(f"{indent}→ SPLIT on '{feature_names[best_fi]} > {best_t:.1f}'"
              f"  IG={best_ig:.4f}")

    # ── SPLIT EXAMPLES ──────────────────────────────────────────────
    # Left:  feature ≤ threshold
    # Right: feature > threshold
    left_mask  = X[:, best_fi] <= best_t
    right_mask = X[:, best_fi] >  best_t

    X_left,  y_left  = X[left_mask],  y[left_mask]
    X_right, y_right = X[right_mask], y[right_mask]

    if verbose:
        print(f"{indent}  Left  (≤ {best_t:.1f}): n={len(y_left)}")
        print(f"{indent}  Right (>  {best_t:.1f}): n={len(y_right)}")

    # ── RECURSIVELY BUILD SUBTREES ───────────────────────────────────
    left_child  = build_tree(X_left,  y_left,
                             depth+1, max_depth, min_samples, verbose)
    right_child = build_tree(X_right, y_right,
                             depth+1, max_depth, min_samples, verbose)

    return Node(
        feature_idx = best_fi,
        threshold   = best_t,
        left        = left_child,
        right       = right_child,
        depth       = depth,
        ig          = best_ig,
        n_samples   = n
    )


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — PREDICTION
#
# To predict for a new example:
#   Start at root.
#   At each internal node:
#     if feature ≤ threshold → go left
#     if feature >  threshold → go right
#   When leaf is reached → return leaf's value
# ──────────────────────────────────────────────────────────────────────

def predict_one(node, x):
    """
    Predicts class for one example x by traversing the tree.

    Args:
        node: current Node (start with root)
        x:    feature vector for one example  shape (n_features,)
    Returns:
        predicted class (0 or 1)
    """
    # Base case: leaf node → return prediction
    if node.is_leaf():
        return node.value

    # Follow branch based on feature value vs threshold
    if x[node.feature_idx] <= node.threshold:
        return predict_one(node.left,  x)   # go left
    else:
        return predict_one(node.right, x)   # go right

def predict(root, X):
    """Predicts class for all examples in X."""
    return np.array([predict_one(root, x) for x in X])


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — PRINT TREE STRUCTURE
# ──────────────────────────────────────────────────────────────────────

def print_tree(node, indent=""):
    """Prints the tree in a readable format."""
    if node.is_leaf():
        label = "obese" if node.value == 1 else "not obese"
        print(f"{indent}PREDICT: {label} (class {node.value})  "
              f"[n={node.n_samples}]")
        return

    fname = feature_names[node.feature_idx]
    print(f"{indent}[{fname} > {node.threshold:.1f}?]  "
          f"IG={node.ig:.4f}  n={node.n_samples}")
    print(f"{indent}├── YES (right) →")
    print_tree(node.right, indent + "│   ")
    print(f"{indent}└── NO  (left)  →")
    print_tree(node.left,  indent + "    ")


# ──────────────────────────────────────────────────────────────────────
# RUN EVERYTHING
# ──────────────────────────────────────────────────────────────────────

print("── STEP 5: Building the tree ──\n")
root = build_tree(X, y, depth=0, max_depth=3, min_samples=2, verbose=True)

print("\n── STEP 6: Tree structure ──\n")
print_tree(root)

print("\n── STEP 7: Predictions ──\n")
preds = predict(root, X)
correct  = np.sum(preds == y)
accuracy = correct / m * 100

print(f"  {'Ex':<6} {'Weight':>8} {'Height':>8} {'Age':>6} "
      f"{'Actual':>8} {'Predicted':>10} {'OK?':>6}")
print(f"  {'-'*58}")
for i in range(m):
    actual = int(y[i])
    pred   = int(preds[i])
    mark   = "✓" if actual == pred else "✗"
    a_label = "obese" if actual == 1 else "not"
    p_label = "obese" if pred   == 1 else "not"
    print(f"  ex{i+1:<4} {X[i,0]:>8.0f} {X[i,1]:>8.0f} {X[i,2]:>6.0f} "
          f"{a_label:>8} {p_label:>10} {mark:>6}")

print(f"\n  Correct: {correct}/{m}  Accuracy: {accuracy:.1f}%")


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — PREDICT A NEW PERSON
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 8: Predict new person ──\n")

test_cases = [
    ([58, 172, 27],  "light person, tall, young"),
    ([105, 163, 50], "heavy person, short, older"),
    ([78, 168, 35],  "borderline case"),
]

for features, desc in test_cases:
    x_new  = np.array(features, dtype=float)
    pred   = predict_one(root, x_new)
    label  = "OBESE" if pred == 1 else "NOT OBESE"
    print(f"  {desc}")
    print(f"  weight={features[0]}kg  height={features[1]}cm  age={features[2]}yr")
    print(f"  Prediction: {label}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 9 — SHOW ENTROPY AND IG CALCULATIONS AT ROOT EXPLICITLY
#
# This makes the formulas visible with real numbers.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 9: Formula walkthrough at root ──\n")

print(f"  Root: {m} examples, {int(y.sum())} obese, {int((1-y).sum())} not obese")
p1_root = y.sum() / m
print(f"  p₁ = {int(y.sum())}/{m} = {p1_root:.4f}")
print(f"  H(root) = -p₁×log₂(p₁) - (1-p₁)×log₂(1-p₁)")
print(f"          = -{p1_root:.4f}×log₂({p1_root:.4f}) "
      f"- {1-p1_root:.4f}×log₂({1-p1_root:.4f})")
print(f"          = {H_root:.4f}\n")

# Show IG for winning split (weight > 82.5)
fi = 0   # weight
best_t_w = 82.5

left_mask  = X[:, fi] <= best_t_w
right_mask = X[:, fi] >  best_t_w
y_left  = y[left_mask]
y_right = y[right_mask]

H_left  = entropy(y_left)
H_right = entropy(y_right)
w_l = len(y_left)  / m
w_r = len(y_right) / m
IG  = H_root - (w_l * H_left + w_r * H_right)

print(f"  Best split: weight > {best_t_w}")
print(f"  Left  (weight ≤ {best_t_w}): {list(y_left.astype(int))}  n={len(y_left)}")
print(f"  Right (weight >  {best_t_w}): {list(y_right.astype(int))}  n={len(y_right)}")
print(f"\n  H(left)  = {H_left:.4f}")
print(f"  H(right) = {H_right:.4f}")
print(f"\n  IG = H(root) - [(n_left/n)×H(left) + (n_right/n)×H(right)]")
print(f"     = {H_root:.4f} - [({len(y_left)}/{m})×{H_left:.4f} + "
      f"({len(y_right)}/{m})×{H_right:.4f}]")
print(f"     = {H_root:.4f} - [{w_l:.4f}×{H_left:.4f} + "
      f"{w_r:.4f}×{H_right:.4f}]")
print(f"     = {H_root:.4f} - {w_l*H_left + w_r*H_right:.4f}")
print(f"     = {IG:.4f}")
