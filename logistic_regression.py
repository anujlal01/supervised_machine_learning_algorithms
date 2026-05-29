import numpy as np

# ══════════════════════════════════════════════════════════════════════
# LOGISTIC REGRESSION FROM SCRATCH
# Following Coursera convention exactly.
#
# Formula summary:
#
#   sigmoid  : g(z)   = 1 / (1 + e⁻ᶻ)
#   predict  : f(x)   = g( W · x + b )
#   loss     : L      = -[ y×log(f(x)) + (1-y)×log(1-f(x)) ]
#   cost     : J(w,b) = (1/m) × Σ L⁽ⁱ⁾
#   grad_W   : ∂J/∂w  = (1/m) × Σ ( f(x⁽ⁱ⁾) - y⁽ⁱ⁾ ) × x⁽ⁱ⁾
#   grad_b   : ∂J/∂b  = (1/m) × Σ ( f(x⁽ⁱ⁾) - y⁽ⁱ⁾ )
#
# Dataset: predict whether a student passes (1) or fails (0)
# based on hours studied and hours slept.
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — DATASET
#
# X_raw  shape: (10, 2)  — 10 students, 2 features each
# y      shape: (10,)    — 1 = pass, 0 = fail
#
#   X_raw looks like this:
#
#         hours_studied   hours_slept
#   S1  [     2,               5     ]   → fail (0)
#   S2  [     3,               4     ]   → fail (0)
#   S3  [     4,               6     ]   → fail (0)
#   S4  [     5,               7     ]   → pass (1)
#   S5  [     6,               6     ]   → pass (1)
#   S6  [     7,               8     ]   → pass (1)
#   S7  [     8,               7     ]   → pass (1)
#   S8  [     9,               8     ]   → pass (1)
#   S9  [     3,               3     ]   → fail (0)
#   S10 [     7,               5     ]   → pass (1)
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

m = len(y)    # number of training examples = 10

print("── STEP 1: Dataset ──")
print(f"  X_raw shape : {X_raw.shape}    (10 students × 2 features)")
print(f"  y     shape : {y.shape}        (10 labels: 1=pass, 0=fail)")
print(f"  Pass  count : {y.sum()}")
print(f"  Fail  count : {(1-y).sum()}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — NORMALIZE FEATURES
#
# Same reason as linear regression.
# hours_studied (2–9) and hours_slept (3–8) are on different scales.
# Normalization puts them on equal footing.
#
# Formula:  x_norm = (x - mean) / std
#
# After normalization X looks like this:
#
#         studied   slept
#   S1  [ -1.566,  -0.488 ]
#   S2  [ -1.045,  -0.977 ]
#   S3  [ -0.522,   0.000 ]
#   S4  [  0.000,   0.488 ]
#   S5  [  0.522,   0.000 ]
#   S6  [  1.045,   0.977 ]
#   S7  [  1.566,   0.488 ]
#   S8  [  2.088,   0.977 ]
#   S9  [ -1.045,  -1.465 ]
#   S10 [  1.045,  -0.488 ]
# ──────────────────────────────────────────────────────────────────────

feature_mean = X_raw.mean(axis=0)
feature_std  = X_raw.std(axis=0)

X = (X_raw - feature_mean) / feature_std   # shape stays (10, 2)

print("── STEP 2: After normalization ──")
print(f"  feature_mean : {feature_mean}")
print(f"  feature_std  : {feature_std.round(2)}")
print(f"  X shape      : {X.shape}   (unchanged, values rescaled)\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — SIGMOID FUNCTION
#
# This is what makes logistic regression different from linear.
# It squashes any number into a value between 0 and 1.
#
# Formula:  g(z) = 1 / (1 + e⁻ᶻ)
#
# Examples:
#   g(-10) = 0.00005  → almost certainly class 0
#   g(-2)  = 0.119    → probably class 0
#   g( 0)  = 0.500    → 50/50
#   g( 2)  = 0.881    → probably class 1
#   g( 10) = 0.99995  → almost certainly class 1
#
# This output IS the probability:
#   f(x) = 0.85 means "85% chance this student passes"
# ──────────────────────────────────────────────────────────────────────

def sigmoid(z):
    """
    Applies sigmoid to z element-wise.
    z can be a scalar, vector, or matrix.
    Always returns values between 0 and 1.
    """
    return 1 / (1 + np.exp(-z))

print("── STEP 3: Sigmoid sanity check ──")
test_values = [-10, -2, 0, 2, 10]
for z in test_values:
    print(f"  sigmoid({z:>4}) = {sigmoid(z):.5f}")
print()


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — INITIALIZE W and b
#
# W  shape: (2,)   — one weight per feature [w_studied, w_slept]
# b  shape: scalar — single bias value
#
# Start at zero. Gradient descent will find the right values.
# Zero init is safe for logistic regression (no symmetry problem).
#
#   W = [ w_studied,  w_slept ]
#       [    0.0,       0.0   ]
# ──────────────────────────────────────────────────────────────────────

W = np.zeros(2)
b = 0.0

print("── STEP 4: Initial W and b ──")
print(f"  W : {W}   shape: {W.shape}")
print(f"  b : {b}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — UNDERSTAND THE SHAPES
#
#   W        shape: (2,)      — 2 weights
#   X        shape: (10, 2)   — 10 students, 2 features
#   X.T      shape: (2, 10)   — flipped: 2 features, 10 students
#
#   W @ X.T  → (2,) @ (2,10) = (10,)   ✓
#               ↑      ↑
#           these 2s must match
#
# X.T looks like this (features are rows, students are columns):
#
#           S1      S2      S3  ...  S10
# studied [-1.566, -1.045, -0.522 ... 1.045]
# slept   [-0.488, -0.977,  0.000 ... -0.488]
#
# W slides across each column (each student) → one prediction per student
# Then sigmoid squashes each prediction into a probability.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 5: Shape check ──")
print(f"  W   shape : {W.shape}")
print(f"  X   shape : {X.shape}")
print(f"  X.T shape : {X.T.shape}")
print(f"  W @ X.T   → {W.shape} @ {X.T.shape} = (10,)  ✓\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — TRAINING LOOP (GRADIENT DESCENT)
#
# Each epoch:
#
#   a) PREDICT    — z = W · X.T + b
#                   f(x) = sigmoid(z)        ← key difference from linear
#
#   b) COST       — J(w,b) = -(1/m) × Σ [ y×log(f) + (1-y)×log(1-f) ]
#                   This is Binary Cross Entropy loss.
#                   NOT MSE — MSE breaks with sigmoid.
#
#   c) GRADIENTS  — ∂J/∂w = (1/m) × Σ ( f(x⁽ⁱ⁾) - y⁽ⁱ⁾ ) × x⁽ⁱ⁾
#                   ∂J/∂b = (1/m) × Σ ( f(x⁽ⁱ⁾) - y⁽ⁱ⁾ )
#                   Identical to linear regression gradients!
#                   Only difference: f(x) now includes sigmoid.
#
#   d) UPDATE     — W and b step downhill
# ──────────────────────────────────────────────────────────────────────

learning_rate = 0.1
epochs        = 1000
cost_history  = []

print("── STEP 6: Training ──")

for epoch in range(epochs):

    # ── a) PREDICT ────────────────────────────────────────────
    # Step 1: linear part  z = W · X.T + b
    #   W     shape: (2,)
    #   X.T   shape: (2, 10)
    #   z     shape: (10,)   — one z value per student
    #
    z = W @ X.T + b                        # shape: (10,)

    # Step 2: sigmoid squash  f(x) = sigmoid(z)
    #   f_x   shape: (10,)   — one probability per student
    #   values between 0 and 1
    #
    f_x = sigmoid(z)                       # shape: (10,)

    # ── b) COST — Binary Cross Entropy ────────────────────────
    # J(w,b) = -(1/m) × Σ [ y×log(f(x)) + (1-y)×log(1-f(x)) ]
    #
    # Why two terms?
    #   When y=1: only  y×log(f(x))     matters → want f(x) close to 1
    #   When y=0: only (1-y)×log(1-f(x)) matters → want f(x) close to 0
    #
    # np.log is natural log (ln). Adding 1e-15 avoids log(0) error.
    #
    cost = -(1/m) * np.sum(
        y * np.log(f_x + 1e-15) + (1 - y) * np.log(1 - f_x + 1e-15)
    )
    cost_history.append(cost)

    # ── c) GRADIENTS ──────────────────────────────────────────
    # errors = f(x⁽ⁱ⁾) - y⁽ⁱ⁾   shape: (10,)
    # how wrong the prediction was for each student
    #
    errors = f_x - y                       # shape: (10,)

    # ∂J/∂w = (1/m) × Σ ( error × x⁽ⁱ⁾ )
    # errors shape: (10,)
    # X      shape: (10, 2)
    # errors @ X → (10,) @ (10,2) = (2,)
    # dot product does the Σ automatically — one gradient per weight
    #
    grad_W = (1/m) * errors @ X            # shape: (2,)

    # ∂J/∂b = (1/m) × Σ errors
    # no feature to dot against, so np.sum() does the Σ manually
    #
    grad_b = (1/m) * np.sum(errors)        # scalar

    # ── d) UPDATE ─────────────────────────────────────────────
    # Move opposite to gradient direction (downhill)
    #
    W -= learning_rate * grad_W
    b -= learning_rate * grad_b

    if epoch % 100 == 0:
        print(f"  Epoch {epoch:4d} | Cost J(w,b): {cost:.6f}")

print(f"  Epoch  999 | Cost J(w,b): {cost_history[-1]:.6f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — LEARNED W AND b
#
# After training W looks like this:
#
#   [ w_studied,  w_slept ]
#   [  positive,  positive ]
#
# Both positive makes sense:
#   more studying → higher chance of passing  ↑
#   more sleep    → higher chance of passing  ↑
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 7: Learned parameters ──")
print(f"  W : {W.round(4)}   shape: {W.shape}")
print(f"  b : {b:.4f}")
labels = ["studied", "slept"]
for name, w in zip(labels, W):
    arrow = "↑ more likely pass" if w > 0 else "↓ less likely pass"
    print(f"  w_{name:<8}: {w:>8.4f}   {arrow}")


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — PREDICT A NEW STUDENT
#
# For a new student:
#   1. Normalize using SAME mean and std from training
#   2. z     = W · x + b          (linear part)
#   3. f(x)  = sigmoid(z)         (probability)
#   4. class = 1 if f(x) >= 0.5   (decision threshold)
#
# threshold = 0.5 means:
#   probability >= 50% → predict pass (1)
#   probability <  50% → predict fail (0)
# ──────────────────────────────────────────────────────────────────────

def predict(hours_studied, hours_slept, threshold=0.5):
    """
    Predict pass (1) or fail (0) for a new student.
    Returns both the probability and the final class.
    """
    x_new        = np.array([hours_studied, hours_slept])
    x_norm       = (x_new - feature_mean) / feature_std   # normalize same way
    z            = W @ x_norm + b                          # linear part
    probability  = sigmoid(z)                              # f(x) = sigmoid(z)
    prediction   = 1 if probability >= threshold else 0    # apply threshold
    return probability, prediction

print("\n── STEP 8: Predictions ──")
test_students = [
    (2, 4,  "low study, low sleep"),
    (5, 6,  "mid study, mid sleep"),
    (9, 8,  "high study, high sleep"),
    (8, 3,  "high study, low sleep"),
]

for studied, slept, description in test_students:
    prob, pred = predict(studied, slept)
    result = "PASS ✓" if pred == 1 else "FAIL ✗"
    print(f"  {description:<28} → prob: {prob:.3f}  → {result}")


# ──────────────────────────────────────────────────────────────────────
# STEP 9 — EVALUATE ON TRAINING DATA
#
# For classification we use different metrics than regression.
#
# Accuracy = how many predictions were correct out of total
#
# We compare:
#   predicted class (0 or 1 after threshold)
#   vs actual class (0 or 1 from y)
# ──────────────────────────────────────────────────────────────────────

# Get predictions for all training students
z_all          = W @ X.T + b
probs_all      = sigmoid(z_all)                          # probabilities
predictions    = (probs_all >= 0.5).astype(int)          # apply threshold → 0 or 1

correct        = np.sum(predictions == y)                # count correct
accuracy       = correct / m * 100

print(f"\n── STEP 9: Training Evaluation ──")
print(f"  Correct predictions : {correct} / {m}")
print(f"  Accuracy            : {accuracy:.1f}%")

print(f"\n── Actual vs Predicted ──")
print(f"  {'Student':<10} {'Actual':>8} {'Prob':>8} {'Predicted':>10} {'Correct?':>10}")
print(f"  {'-'*50}")
for i, (actual, prob, pred) in enumerate(zip(y, probs_all, predictions)):
    actual_label = "pass" if actual == 1 else "fail"
    pred_label   = "pass" if pred   == 1 else "fail"
    correct_mark = "✓" if actual == pred else "✗"
    print(f"  S{i+1:<9} {actual_label:>8} {prob:>8.3f} {pred_label:>10} {correct_mark:>10}")
