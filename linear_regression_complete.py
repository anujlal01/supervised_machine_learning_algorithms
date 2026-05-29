import numpy as np

# ══════════════════════════════════════════════════════════════════════
# LINEAR REGRESSION FROM SCRATCH
# Formula (Coursera convention):
#
#   f(x) = W · X + b
#   J(w,b) = (1/2m) × Σ ( f(x⁽ⁱ⁾) - y⁽ⁱ⁾ )²
#   ∂J/∂w  = (1/m)  × Σ ( f(x⁽ⁱ⁾) - y⁽ⁱ⁾ ) × x⁽ⁱ⁾
#   ∂J/∂b  = (1/m)  × Σ ( f(x⁽ⁱ⁾) - y⁽ⁱ⁾ )
#
# Predicting house prices from 3 features:
#   size (sq ft), bedrooms, age (years)
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — RAW DATASET
#
#   X_raw  shape: (8, 3)   — 8 houses, 3 features each
#   y      shape: (8,)     — 8 prices, one per house
#
#   X_raw looks like this:
#
#         size   beds   age
#   H1  [ 1400,   3,    10 ]
#   H2  [ 1600,   3,     5 ]
#   H3  [ 1700,   4,     8 ]
#   H4  [ 1875,   4,     3 ]
#   H5  [ 1100,   2,    15 ]
#   H6  [ 1550,   3,     7 ]
#   H7  [ 2000,   4,     2 ]
#   H8  [ 1300,   3,    12 ]
# ──────────────────────────────────────────────────────────────────────

X_raw = np.array([
    [1400, 3, 10],
    [1600, 3,  5],
    [1700, 4,  8],
    [1875, 4,  3],
    [1100, 2, 15],
    [1550, 3,  7],
    [2000, 4,  2],
    [1300, 3, 12],
])

y = np.array([245000, 312000, 279000, 308000,
              199000, 219000, 405000, 179000])

m = len(y)    # number of training examples = 8

print("── STEP 1: Raw dataset ──")
print(f"  X_raw shape : {X_raw.shape}   (8 houses × 3 features)")
print(f"  y     shape : {y.shape}       (8 prices)\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — NORMALIZE X
#
# Problem: size ranges 1100–2000, age ranges 2–15.
# These different scales make gradient descent unstable.
# Normalize so every feature has mean=0 and std=1.
#
# Formula:  x_norm = (x - mean) / std
#
# After normalization X looks like this:
#
#         size    beds    age
#   H1  [-0.596, -0.378,  0.539]
#   H2  [ 0.124, -0.378, -0.659]
#   H3  [ 0.483,  1.134,  0.060]
#   H4  [ 1.113,  1.134, -1.138]
#   H5  [-1.674, -1.890,  1.736]
#   H6  [-0.056, -0.378, -0.180]
#   H7  [ 1.562,  1.134, -1.377]
#   H8  [-0.955, -0.378,  1.018]
#
# We SAVE mean and std — needed later to normalize new houses
# using the same scale as training data.
# ──────────────────────────────────────────────────────────────────────

feature_mean = X_raw.mean(axis=0)   # mean of each column: [1565.6, 3.2, 7.8]
feature_std  = X_raw.std(axis=0)    # std  of each column: [278.1,  0.7, 4.2]

X = (X_raw - feature_mean) / feature_std   # shape stays (8, 3)

print("── STEP 2: After normalization ──")
print(f"  feature_mean : {feature_mean.round(1)}")
print(f"  feature_std  : {feature_std.round(1)}")
print(f"  X shape      : {X.shape}   (unchanged, values rescaled)")
print(f"  X[0]         : {X[0].round(3)}  (house 1 normalized)\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — INITIALIZE W and b
#
# W is our weight vector — one weight per feature.
# b is our bias — a single number.
#
#   W  shape: (3,)    — [w_size, w_beds, w_age]
#   b  shape: scalar  — just 0.0
#
#   W looks like this:
#
#   [ w_size,  w_beds,  w_age ]
#   [   0.0,    0.0,    0.0  ]   ← start all zeros
#
# Gradient descent will find the right values.
# ──────────────────────────────────────────────────────────────────────

W = np.zeros(3)   # [0.0, 0.0, 0.0]
b = 0.0

print("── STEP 3: Initial W and b ──")
print(f"  W : {W}   shape: {W.shape}")
print(f"  b : {b}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — UNDERSTAND THE SHAPES BEFORE TRAINING
#
# Coursera formula says:  f(x) = W · X + b
# But we have 8 houses at once, not just one.
# So we need to compute predictions for ALL houses in one shot.
#
# Here is the shape problem:
#
#   W        shape: (3,)      — 3 weights
#   X        shape: (8, 3)    — 8 houses, 3 features
#
#   W @ X  → (3,) @ (8,3)  — INVALID ✗
#              ↑       ↑
#              3 ≠ 8   inner dims must match
#
# Solution: transpose X so houses become COLUMNS not rows.
#
#   X.T      shape: (3, 8)    — 3 features, 8 houses
#
#   W @ X.T → (3,) @ (3,8)  → (8,)   VALID ✓
#               ↑      ↑
#               3 = 3  inner dims match!
#               result = one prediction per house
#
# X.T looks like this (features are now rows, houses are columns):
#
#          H1      H2      H3      H4      H5      H6      H7      H8
# size  [-0.596,  0.124,  0.483,  1.113, -1.674, -0.056,  1.562, -0.955]
# beds  [-0.378, -0.378,  1.134,  1.134, -1.890, -0.378,  1.134, -0.378]
# age   [ 0.539, -0.659,  0.060, -1.138,  1.736, -0.180, -1.377,  1.018]
#
# W dots against each COLUMN of X.T (each column = one house)
# giving one prediction per house.
# ──────────────────────────────────────────────────────────────────────

print("── STEP 4: Shape check ──")
print(f"  W   shape : {W.shape}")
print(f"  X   shape : {X.shape}")
print(f"  X.T shape : {X.T.shape}")
print(f"  W @ X.T   → {W.shape} @ {X.T.shape} = (8,)  ✓\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — TRAINING LOOP (GRADIENT DESCENT)
#
# Each epoch does 4 things:
#
#   a) PREDICT    — f(x) = W · X.T + b
#   b) COST       — J(w,b) = (1/2m) × Σ errors²
#   c) GRADIENTS  — ∂J/∂w and ∂J/∂b
#   d) UPDATE     — W and b take one step downhill
# ──────────────────────────────────────────────────────────────────────

learning_rate = 0.01
epochs        = 1000
cost_history  = []

print("── STEP 5: Training ──")

for epoch in range(epochs):

    # ── a) PREDICT ────────────────────────────────────────────
    # f(x) = W · X.T + b   (Coursera formula, all houses at once)
    #
    # W     shape: (3,)
    # X.T   shape: (3, 8)
    # W @ X.T shape: (8,)  — one prediction per house
    # + b adds scalar bias to every prediction
    #
    predictions = W @ X.T + b              # shape: (8,)

    # ── b) COMPUTE ERROR AND COST ─────────────────────────────
    # error per house = f(x⁽ⁱ⁾) - y⁽ⁱ⁾
    #
    errors = predictions - y               # shape: (8,)

    # J(w,b) = (1/2m) × Σ errors²
    # The (1/2m) instead of (1/m) is deliberate —
    # it cancels the 2 from the derivative cleanly.
    #
    cost = (1 / (2 * m)) * np.sum(errors ** 2)
    cost_history.append(cost)

    # ── c) COMPUTE GRADIENTS ──────────────────────────────────
    # ∂J/∂w = (1/m) × Σ ( error × x⁽ⁱ⁾ )
    #
    # errors shape: (8,)
    # X      shape: (8, 3)
    # errors @ X → (8,) @ (8,3) = (3,)
    # gives one gradient per weight — exactly Σ(error × x⁽ⁱ⁾)
    #
    grad_W = (1 / m) * errors @ X         # shape: (3,)

    # ∂J/∂b = (1/m) × Σ errors
    # just sum all errors and divide by m
    #
    grad_b = (1 / m) * np.sum(errors)     # scalar

    # ── d) UPDATE W AND b ─────────────────────────────────────
    # Move opposite to gradient direction (downhill)
    # learning_rate controls step size
    #
    W -= learning_rate * grad_W
    b -= learning_rate * grad_b

    if epoch % 100 == 0:
        print(f"  Epoch {epoch:4d} | Cost J(w,b): {cost:>18,.0f}")

print(f"  Epoch  999 | Cost J(w,b): {cost_history[-1]:>18,.0f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — LEARNED W AND b
#
# After training W looks like this:
#
#   [ w_size,   w_beds,   w_age  ]
#   [ 55532,   -19551,  -22682  ]
#
# Positive w_size  → bigger house = higher price  ↑
# Negative w_beds  → more beds    = lower price   ↓  (surprising but it's a small dataset)
# Negative w_age   → older house  = lower price   ↓  (makes sense)
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 6: Learned parameters ──")
print(f"  W : {W.round(2)}   shape: {W.shape}")
print(f"  b : {b:.2f}")
print()
labels = ["size", "beds", "age"]
for name, w in zip(labels, W):
    arrow = "↑ price up" if w > 0 else "↓ price down"
    print(f"  w_{name:<5}: {w:>10,.2f}   {arrow}")


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — PREDICT A NEW HOUSE
#
# For a new house we must:
#   1. Normalize using the SAME mean and std from training
#   2. Apply  f(x) = W · x + b
#
# We do NOT transpose here because x_new is just one house
# (a single vector), not a full matrix.
#
#   x_new        shape: (3,)   — [size, beds, age] normalized
#   W            shape: (3,)
#   W · x_new  → scalar        — one prediction
# ──────────────────────────────────────────────────────────────────────

def predict(size, bedrooms, age):
    x_new      = np.array([size, bedrooms, age])
    x_norm     = (x_new - feature_mean) / feature_std  # normalize same way
    prediction = W @ x_norm + b                         # f(x) = W · x + b
    return prediction

print("\n── STEP 7: Predict new house ──")
price = predict(1800, 3, 6)
print(f"  House: 1800 sqft, 3 beds, 6 years old")
print(f"  Predicted price: ${price:,.0f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — EVALUATE ON TRAINING DATA
# ──────────────────────────────────────────────────────────────────────

final_preds  = W @ X.T + b
final_errors = final_preds - y
mae          = np.mean(np.abs(final_errors))
rmse         = np.sqrt(np.mean(final_errors ** 2))

print("\n── STEP 8: Training evaluation ──")
print(f"  MAE  (avg dollars off) : ${mae:>10,.0f}")
print(f"  RMSE                   : ${rmse:>10,.0f}")

print("\n── Actual vs Predicted ──")
print(f"  {'Actual':>10}  {'Predicted':>10}  {'Error':>10}")
print(f"  {'-'*36}")
for actual, pred in zip(y, final_preds):
    err  = pred - actual
    sign = "+" if err > 0 else ""
    print(f"  ${actual:>9,.0f}  ${pred:>9,.0f}  {sign}${err:>8,.0f}")
