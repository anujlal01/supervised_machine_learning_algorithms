import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════════
# DECISION TREE USING SKLEARN
#
# Same dataset and formulas as our manual implementation.
#
# Formulas sklearn handles automatically:
#
#   ENTROPY:
#     H(p₁) = -p₁ log₂(p₁) - (1-p₁) log₂(1-p₁)
#
#   INFORMATION GAIN:
#     IG = H(parent) - [(n_left/n)×H(left) + (n_right/n)×H(right)]
#
#   THRESHOLD (continuous):
#     Try every midpoint between adjacent sorted values.
#     Pick threshold with highest IG.
#
# sklearn handles ALL of the above automatically.
# We only write:
#   1. Define the model
#   2. Fit
#   3. Predict
#   4. Evaluate
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — DATASET
# Exact same data as our manual implementation.
# sklearn uses (m, n_features) — examples as rows. Same as TensorFlow.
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

feature_names  = ['weight', 'height', 'age']
class_names    = ['not obese', 'obese']

print("── STEP 1: Dataset ──")
print(f"  X shape : {X.shape}")
print(f"  y shape : {y.shape}")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — THE 5 LINES
#
# This is the entire manual implementation replaced by sklearn.
#
# Manual code had:
#   entropy()                    ~10 lines
#   information_gain()           ~12 lines
#   best_threshold_for_feature() ~20 lines
#   best_split()                 ~15 lines
#   build_tree()                 ~40 lines
#   predict_one()                ~10 lines
#   predict()                    ~ 3 lines
#   Total:                      ~110 lines
#
# sklearn replaces all of that with 5 lines below.
#
# DecisionTreeClassifier key parameters:
#
#   criterion    : formula to measure impurity at each split
#                  'entropy'  → H(p₁) = -p₁log₂p₁ - (1-p₁)log₂(1-p₁)
#                  'gini'     → G = 1 - (p₁² + p₀²)  ← sklearn default
#                  We use 'entropy' to match our manual implementation.
#
#   max_depth    : maximum depth of tree
#                  None = grow until all leaves are pure
#                  int  = stop at that depth (prevents overfitting)
#
#   min_samples_split : minimum examples needed to split a node
#                       smaller = more complex tree (overfitting risk)
#
#   min_samples_leaf  : minimum examples required at a leaf node
#                       larger = simpler tree (underfitting risk)
#
#   random_state : seed for reproducibility
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 2: The 5 lines ──\n")

# Line 1 — Define the model
model = DecisionTreeClassifier(
    criterion='entropy',      # use entropy + information gain
    max_depth=3,              # prevent overfitting
    min_samples_split=2,      # same as our manual implementation
    random_state=42
)

# Line 2 — Train (finds best splits automatically using IG formula)
model.fit(X, y)

# Line 3 — Predict
predictions = model.predict(X)

# Line 4 — Probabilities (optional)
probabilities = model.predict_proba(X)   # shape (m, 2): [P(class0), P(class1)]

# Line 5 — Evaluate
accuracy = accuracy_score(y, predictions)

print("  model = DecisionTreeClassifier(criterion='entropy', max_depth=3)")
print("  model.fit(X, y)")
print("  predictions  = model.predict(X)")
print("  probabilities = model.predict_proba(X)")
print("  accuracy = accuracy_score(y, predictions)")
print(f"\n  → Accuracy: {accuracy:.1%}")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — WHAT SKLEARN LEARNED
#
# After fitting, we can inspect:
#   model.tree_.feature    → which feature each node splits on
#   model.tree_.threshold  → threshold at each node
#   model.feature_importances_ → how much each feature contributed
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 3: What sklearn learned ──")

print(f"\n  Feature importances:")
print(f"  (how much each feature reduced entropy across all splits)")
for name, imp in zip(feature_names, model.feature_importances_):
    bar = "█" * int(imp * 30)
    print(f"  {name:<10}: {imp:.4f}  {bar}")

print(f"\n  Tree depth used : {model.get_depth()}")
print(f"  Number of leaves: {model.get_n_leaves()}")


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — PRINT TREE STRUCTURE (text)
#
# export_text shows the exact same structure as our manual print_tree()
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 4: Tree structure ──\n")
tree_text = export_text(model, feature_names=feature_names)
print(tree_text)


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — PREDICTIONS TABLE
# ──────────────────────────────────────────────────────────────────────

print("── STEP 5: Predictions ──\n")
print(f"  {'Ex':<6} {'Weight':>8} {'Height':>8} {'Age':>6} "
      f"{'Actual':>10} {'Pred':>10} {'P(obese)':>10} {'OK?':>5}")
print(f"  {'-'*65}")

for i in range(len(y)):
    actual = int(y[i])
    pred   = int(predictions[i])
    prob   = float(probabilities[i, 1])
    mark   = "✓" if actual == pred else "✗"
    a_lbl  = class_names[actual]
    p_lbl  = class_names[pred]
    print(f"  ex{i+1:<4} {X[i,0]:>8.0f} {X[i,1]:>8.0f} {X[i,2]:>6.0f} "
          f"{a_lbl:>10} {p_lbl:>10} {prob:>10.3f} {mark:>5}")


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — CLASSIFICATION REPORT
#
# Shows precision, recall, F1 per class.
# Recall from our earlier discussion:
#   Precision = TP / (TP + FP)  — of predicted obese, how many truly obese?
#   Recall    = TP / (TP + FN)  — of all actual obese, how many caught?
#   F1        = 2×(P×R)/(P+R)  — balance of precision and recall
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 6: Classification report ──\n")
print(classification_report(y, predictions, target_names=class_names))


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — PREDICT NEW PEOPLE
# ──────────────────────────────────────────────────────────────────────

print("── STEP 7: Predict new people ──\n")

new_people = np.array([
    [58,  172, 27],   # light, tall, young
    [105, 163, 50],   # heavy, short, older
    [78,  168, 35],   # borderline
])
descriptions = [
    "light person, tall, young",
    "heavy person, short, older",
    "borderline case",
]

new_preds = model.predict(new_people)
new_probs = model.predict_proba(new_people)

for desc, x, pred, prob in zip(descriptions, new_people,
                                new_preds, new_probs):
    label = class_names[pred]
    print(f"  {desc}")
    print(f"  weight={x[0]:.0f}kg  height={x[1]:.0f}cm  age={x[2]:.0f}yr")
    print(f"  P(not obese)={prob[0]:.3f}  P(obese)={prob[1]:.3f}")
    print(f"  Prediction: {label.upper()}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — VISUALIZE THE TREE
#
# Saves a PNG of the decision tree diagram.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 8: Saving tree diagram ──")

fig, ax = plt.subplots(figsize=(12, 6))
plot_tree(
    model,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,          # color nodes by class
    rounded=True,         # rounded corners
    fontsize=11,
    ax=ax
)
ax.set_title("Decision Tree — Obesity Prediction", fontsize=14, pad=20)
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/decision_tree.png", dpi=150,
            bbox_inches='tight')
plt.close()
print("  Saved: decision_tree.png\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 9 — MANUAL vs SKLEARN COMPARISON
# ──────────────────────────────────────────────────────────────────────

print("── STEP 9: Manual vs sklearn ──\n")
print("""
  WHAT                        MANUAL CODE           SKLEARN
  ────────────────────────────────────────────────────────────────
  Entropy formula             entropy()             criterion='entropy'
  Information gain            information_gain()    automatic
  Find best threshold         best_threshold_for_   automatic
                              feature()
  Try all features            best_split()          automatic
  Build tree recursively      build_tree()          model.fit(X, y)
  Stopping conditions         depth/samples check   max_depth,
                                                    min_samples_split
  Predict one example         predict_one()         model.predict()
  Get probabilities           manual count          model.predict_proba()
  Feature importance          not built in          model.feature_importances_
  Visualize tree              print_tree()          plot_tree()
  Lines of code               ~110 lines            5 lines
  ────────────────────────────────────────────────────────────────
""")

print("── STEP 10: Effect of max_depth ──\n")
print(f"  {'max_depth':<12} {'Leaves':>8} {'Train Accuracy':>16}")
print(f"  {'-'*40}")
for d in [1, 2, 3, None]:
    dt = DecisionTreeClassifier(criterion='entropy',
                                max_depth=d, random_state=42)
    dt.fit(X, y)
    acc  = accuracy_score(y, dt.predict(X))
    lvs  = dt.get_n_leaves()
    d_str = str(d) if d else "None (full)"
    print(f"  {d_str:<12} {lvs:>8} {acc:>15.1%}")

print(f"\n  Deeper tree = more leaves = fits training data better.")
print(f"  But too deep = overfitting = fails on new data.")
print(f"  max_depth is the key regularization parameter.")
