import numpy as np

# ══════════════════════════════════════════════════════════════
# LINEAR REGRESSION FROM SCRATCH — MULTIPLE FEATURES
# We are predicting house prices based on 3 features:
#   - Size in square feet
#   - Number of bedrooms
#   - Age of house in years
# ══════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────
# STEP 1 — CREATE THE DATASET
#
# X_raw holds our input features. Each row is one house.
# Each column is one feature (size, bedrooms, age).
#
# y holds the actual prices — what we want to predict.
# ──────────────────────────────────────────────────────────────

X_raw = np.array([
    # size,  bedrooms,  age
    [1400,      3,       10],
    [1600,      3,        5],
    [1700,      4,        8],
    [1875,      4,        3],
    [1100,      2,       15],
    [1550,      3,        7],
    [2000,      4,        2],
    [1300,      3,       12],
])

y = np.array([245000, 312000, 279000, 308000,
              199000, 219000, 405000, 179000])

print("── Raw Dataset ──")
print(f"Number of houses  : {X_raw.shape[0]}")
print(f"Number of features: {X_raw.shape[1]}")
print(f"Features shape    : {X_raw.shape}")   # (8 rows, 3 columns)
print(f"Prices shape      : {y.shape}\n")     # (8,) — one price per house


# ──────────────────────────────────────────────────────────────
# STEP 2 — NORMALIZE THE FEATURES
#
# Problem: size is in thousands (1400, 1600...)
#          age is in single digits (2, 15...)
#          bedrooms is in small numbers (2, 3, 4...)
#
# These very different scales confuse gradient descent.
# The gradient for "size" would dominate just because
# the numbers are bigger — not because it matters more.
#
# Fix: rescale every feature so they all live on a
# similar scale. We use "standard normalization":
#
#   normalized = (value - mean) / std
#
# After this, every feature has:
#   mean = 0  (centered around zero)
#   std  = 1  (spread of one unit)
#
# We also SAVE the mean and std. We'll need them later
# when predicting on new houses — we must normalize
# those the exact same way.
# ──────────────────────────────────────────────────────────────

# Calculate mean and std for each feature (column)
feature_mean = X_raw.mean(axis=0)   # axis=0 means "per column"
feature_std  = X_raw.std(axis=0)

# Normalize: shift by mean, scale by std
X = (X_raw - feature_mean) / feature_std

print("── After Normalization ──")
print(f"Feature means (should be ~0): {X.mean(axis=0).round(6)}")
print(f"Feature stds  (should be ~1): {X.std(axis=0).round(6)}\n")


# ──────────────────────────────────────────────────────────────
# STEP 3 — ADD A BIAS COLUMN
#
# Our prediction equation looks like:
#   price = w1*size + w2*bedrooms + w3*age + bias
#
# The bias (also called intercept) shifts the line
# up or down. Without it, the line is forced through
# the origin — which is almost never right.
#
# Trick: instead of treating bias separately, we add
# a column of all 1s to X. Now bias becomes just
# another weight: bias * 1 = bias.
#
# Before: X shape is (8, 3)  — 8 houses, 3 features
# After:  X shape is (8, 4)  — 8 houses, 3 features + bias column
# ──────────────────────────────────────────────────────────────

n_samples  = X.shape[0]                        # 8 houses
bias_col   = np.ones((n_samples, 1))           # column of 1s, shape (8,1)
X          = np.hstack([bias_col, X])          # glue it to the left of X

print("── After Adding Bias Column ──")
print(f"X shape is now: {X.shape}")            # should be (8, 4)
print(f"First row of X: {X[0].round(3)}\n")   # [1.0, normalized_size, ...]


# ──────────────────────────────────────────────────────────────
# STEP 4 — INITIALIZE WEIGHTS
#
# Weights are what the model learns. One weight per column.
# We have 4 columns (bias + 3 features), so 4 weights.
#
#   weights[0] = bias weight
#   weights[1] = size weight
#   weights[2] = bedrooms weight
#   weights[3] = age weight
#
# We start them all at zero. Gradient descent will
# figure out the right values during training.
# ──────────────────────────────────────────────────────────────

n_features = X.shape[1]                        # 4 (bias + 3 features)
weights    = np.zeros(n_features)              # [0, 0, 0, 0]

print("── Initial Weights ──")
print(f"Weights: {weights}\n")


# ──────────────────────────────────────────────────────────────
# STEP 5 — SET HYPERPARAMETERS
#
# learning_rate: how big each step is during gradient descent.
#   Too large  → overshoots, loss bounces around or explodes.
#   Too small  → converges correctly but very slowly.
#   0.01 is a safe starting point.
#
# epochs: how many times we loop through the full dataset.
#   More epochs = more learning (up to a point).
#   After enough epochs, the model stops improving.
# ──────────────────────────────────────────────────────────────

learning_rate = 0.01
epochs        = 1000


# ──────────────────────────────────────────────────────────────
# STEP 6 — TRAINING LOOP (GRADIENT DESCENT)
#
# This is the core of the algorithm. Each epoch does:
#
#   a) FORWARD PASS   — use current weights to predict prices
#   b) COMPUTE LOSS   — measure how wrong those predictions are
#   c) COMPUTE GRADIENT — figure out which direction to nudge weights
#   d) UPDATE WEIGHTS — take one small step in that direction
#
# Repeat thousands of times. Weights slowly improve.
# ──────────────────────────────────────────────────────────────

loss_history = []   # track loss over time so we can watch it improve

print("── Training ──")

for epoch in range(epochs):

    # ── a) FORWARD PASS ──────────────────────────────────────
    # Multiply each house's features by the weights and sum them up.
    # This gives our predicted price for every house.
    #
    # X @ weights is a dot product:
    #   For house 1: pred = 1*w0 + size*w1 + beds*w2 + age*w3
    #   For house 2: pred = 1*w0 + size*w1 + beds*w2 + age*w3
    #   ... for all 8 houses at once
    #
    # Result shape: (8,) — one prediction per house
    predictions = X @ weights

    # ── b) COMPUTE ERROR AND LOSS ─────────────────────────────
    # Error = how far off each prediction is from the real price.
    # Positive error = we predicted too high.
    # Negative error = we predicted too low.
    errors = predictions - y                   # shape: (8,)

    # Loss = Mean Squared Error (MSE)
    # We square the errors so negatives don't cancel positives.
    # We take the mean so loss doesn't grow with dataset size.
    loss = (1 / n_samples) * np.sum(errors ** 2)
    loss_history.append(loss)

    # ── c) COMPUTE GRADIENT ───────────────────────────────────
    # The gradient tells us: for each weight, if we increase it
    # slightly, does the loss go up or down? And by how much?
    #
    # Formula: (2/n) * X.T @ errors
    #
    # X.T is X transposed — shape goes from (8,4) to (4,8).
    # Multiplying (4,8) @ (8,) gives us (4,) — one gradient per weight.
    #
    # If gradient[1] is positive → increasing w1 increases loss
    #                            → so we should DECREASE w1
    # If gradient[1] is negative → increasing w1 decreases loss
    #                            → so we should INCREASE w1
    gradient = (2 / n_samples) * X.T @ errors  # shape: (4,)

    # ── d) UPDATE WEIGHTS ─────────────────────────────────────
    # Move weights in the OPPOSITE direction of the gradient.
    # "Opposite" because gradient points uphill, we want downhill.
    # learning_rate controls how big a step we take.
    weights = weights - learning_rate * gradient

    # Print progress every 100 epochs
    if epoch % 100 == 0:
        print(f"  Epoch {epoch:4d} | Loss: {loss:>20,.0f}")

print(f"  Epoch  999 | Loss: {loss_history[-1]:>20,.0f}")


# ──────────────────────────────────────────────────────────────
# STEP 7 — INSPECT LEARNED WEIGHTS
#
# After training, each weight tells us how much that feature
# influences the price — in terms of normalized units.
#
# Positive weight → feature increases price
# Negative weight → feature decreases price
# Larger absolute value → stronger influence
# ──────────────────────────────────────────────────────────────

print("\n── Learned Weights ──")
feature_names = ["Bias", "Size (sqft)", "Bedrooms", "Age (years)"]
for name, w in zip(feature_names, weights):
    direction = "↑ price goes up" if w > 0 else "↓ price goes down"
    print(f"  {name:<15}: {w:>12,.2f}   {direction}")


# ──────────────────────────────────────────────────────────────
# STEP 8 — PREDICT ON A NEW HOUSE
#
# To predict, we must normalize the new house using the
# SAME mean and std we calculated from the training data.
#
# Using different numbers would put the new house on a
# completely different scale → model would give garbage output.
# ──────────────────────────────────────────────────────────────

def predict_price(size, bedrooms, age):
    """
    Predict house price given size, bedrooms, and age.
    Normalizes inputs using training data statistics.
    """

    # Put the new house into an array
    new_house = np.array([size, bedrooms, age])

    # Normalize using TRAINING mean and std (not new house's own)
    new_house_normalized = (new_house - feature_mean) / feature_std

    # Add the bias term (the 1 we prepend to every row)
    new_house_with_bias = np.insert(new_house_normalized, 0, 1)

    # Dot product with learned weights = predicted price
    predicted = new_house_with_bias @ weights

    return predicted


# Test it
size     = 1800
bedrooms = 3
age      = 6

price = predict_price(size, bedrooms, age)

print(f"\n── Prediction ──")
print(f"  House: {size} sqft, {bedrooms} bedrooms, {age} years old")
print(f"  Predicted Price: ${price:,.0f}")


# ──────────────────────────────────────────────────────────────
# STEP 9 — EVALUATE ON TRAINING DATA
#
# Check how well the model does on the data it was trained on.
# We use two metrics:
#
#   MAE  (Mean Absolute Error) — average dollar amount we're off by
#   RMSE (Root Mean Squared Error) — similar but penalizes big errors more
# ──────────────────────────────────────────────────────────────

final_predictions = X @ weights
final_errors      = final_predictions - y

mae  = np.mean(np.abs(final_errors))
rmse = np.sqrt(np.mean(final_errors ** 2))

print(f"\n── Model Evaluation on Training Data ──")
print(f"  MAE  (avg dollars off): ${mae:>10,.0f}")
print(f"  RMSE (penalizes big errors more): ${rmse:>10,.0f}")

print("\n── Actual vs Predicted ──")
print(f"  {'Actual':>10}  {'Predicted':>10}  {'Error':>10}")
print(f"  {'-'*36}")
for actual, pred in zip(y, final_predictions):
    error = pred - actual
    sign  = "+" if error > 0 else ""
    print(f"  ${actual:>9,.0f}  ${pred:>9,.0f}  {sign}${error:>8,.0f}")
