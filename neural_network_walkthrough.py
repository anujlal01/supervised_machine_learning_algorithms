import numpy as np

# ══════════════════════════════════════════════════════════════════════
# NEURAL NETWORK — STEP BY STEP WALKTHROUGH
# Using exact Coursera notation
#
# Architecture:
#   Layer 0 (input)  : n0 = 2  features  (x1, x2)
#   Layer 1 (hidden) : n1 = 2  neurons   ReLU
#   Layer 2 (output) : n2 = 1  neuron    Sigmoid
#   L = 2
#
# ONE training example:
#   x1 = 2.0,  x2 = 3.0,  y = 1
#
# Coursera convention:
#   X     shape: (n0, m) = (2, 1)   features as rows, examples as columns
#   Y     shape: (1,  m) = (1, 1)
#   W[l]  shape: (n_l, n_{l-1})
#   b[l]  shape: (n_l, 1)
#   Z[l]  shape: (n_l, m)
#   A[l]  shape: (n_l, m)
# ══════════════════════════════════════════════════════════════════════

np.set_printoptions(precision=4, suppress=True)

print("=" * 62)
print("  NEURAL NETWORK WALKTHROUGH — COURSERA NOTATION")
print("=" * 62)


# ──────────────────────────────────────────────────────────────────────
# INPUT DATA
#
# X = A[0]  shape: (n0, m) = (2, 1)
#   features are ROWS, examples are COLUMNS
#
#   X = [ x1 ]  =  [ 2.0 ]
#       [ x2 ]     [ 3.0 ]
#
# Y  shape: (1, m) = (1, 1)
#   Y = [ 1 ]   ← true label
# ──────────────────────────────────────────────────────────────────────

X = np.array([[2.0],
              [3.0]])    # shape (2, 1)

Y = np.array([[1]])      # shape (1, 1)

m = 1    # one training example

print(f"\n{'─'*62}")
print("  INPUT")
print(f"{'─'*62}")
print(f"\n  X = A[0]  shape: {X.shape}  (n0=2 features × m=1 example)")
print(f"  X =\n{X}")
print(f"\n  Y  shape: {Y.shape}")
print(f"  Y = {Y}   (true label = 1)")


# ──────────────────────────────────────────────────────────────────────
# PARAMETERS
#
# W[1]  shape: (n1, n0) = (2, 2)
#   Row 1 = weights going into neuron 1 of layer 1
#   Row 2 = weights going into neuron 2 of layer 1
#
# b[1]  shape: (n1, 1) = (2, 1)
#
# W[2]  shape: (n2, n1) = (1, 2)
#   Row 1 = weights going into the single output neuron
#
# b[2]  shape: (n2, 1) = (1, 1)
# ──────────────────────────────────────────────────────────────────────

W1 = np.array([[ 0.5,  0.2],
               [ 0.3, -0.1]])   # shape (2, 2)

b1 = np.array([[0.1],
               [0.2]])           # shape (2, 1)

W2 = np.array([[0.4, 0.6]])      # shape (1, 2)

b2 = np.array([[0.05]])          # shape (1, 1)

print(f"\n{'─'*62}")
print("  PARAMETERS")
print(f"{'─'*62}")
print(f"\n  W[1]  shape: {W1.shape}  (n1=2 neurons × n0=2 inputs)")
print(f"  W[1] =\n{W1}")
print(f"\n  b[1]  shape: {b1.shape}  (n1=2 neurons × 1)")
print(f"  b[1] =\n{b1}")
print(f"\n  W[2]  shape: {W2.shape}  (n2=1 neuron × n1=2 inputs)")
print(f"  W[2] =\n{W2}")
print(f"\n  b[2]  shape: {b2.shape}  (n2=1 neuron × 1)")
print(f"  b[2] =\n{b2}")


# ══════════════════════════════════════════════════════════════════════
# FORWARD PROPAGATION
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 62}")
print("  FORWARD PROPAGATION")
print(f"{'=' * 62}")


# ──────────────────────────────────────────────────────────────────────
# LAYER 1 — Hidden layer (ReLU)
#
# Formula: Z[1] = W[1] A[0] + b[1]
#
# Shapes:
#   W[1]    : (2, 2)
#   A[0]=X  : (2, 1)
#   W[1]×X  : (2, 2) × (2, 1) = (2, 1)
#   b[1]    : (2, 1)  ← added directly, same shape
#   Z[1]    : (2, 1)
# ──────────────────────────────────────────────────────────────────────

print(f"\n{'─'*62}")
print("  LAYER 1 — Linear step")
print(f"{'─'*62}")
print("""
  Formula: Z[1] = W[1] A[0] + b[1]

  Shapes:
    W[1]  (2,2) × A[0] (2,1)  →  (2,1)
    + b[1] (2,1)
    = Z[1] (2,1)
""")

A0 = X    # A[0] = X

Z1 = W1 @ A0 + b1    # shape (2, 1)

print(f"  W[1] @ A[0]:")
print(f"    row1: {W1[0,0]}×{A0[0,0]} + {W1[0,1]}×{A0[1,0]} = {W1[0,0]*A0[0,0]} + {W1[0,1]*A0[1,0]} = {W1[0,0]*A0[0,0] + W1[0,1]*A0[1,0]}")
print(f"    row2: {W1[1,0]}×{A0[0,0]} + {W1[1,1]}×{A0[1,0]} = {W1[1,0]*A0[0,0]} + {W1[1,1]*A0[1,0]} = {W1[1,0]*A0[0,0] + W1[1,1]*A0[1,0]}")
print(f"\n  + b[1]: {b1.T}")
print(f"\n  Z[1] = W[1] A[0] + b[1] =\n{Z1}")
print(f"  Z[1] shape: {Z1.shape}")


# ──────────────────────────────────────────────────────────────────────
# LAYER 1 — Activation (ReLU)
#
# Formula: A[1] = g[1]( Z[1] )
#   g[1] = ReLU
#   ReLU(z) = max(0, z)
#
# Shapes:
#   Z[1] : (2, 1)
#   A[1] : (2, 1)  ← same shape, applied elementwise
# ──────────────────────────────────────────────────────────────────────

print(f"\n{'─'*62}")
print("  LAYER 1 — Activation step")
print(f"{'─'*62}")
print("""
  Formula: A[1] = g[1]( Z[1] )
    g[1] = ReLU = max(0, z)  applied elementwise

  ReLU rule:
    if z > 0 → output z unchanged
    if z ≤ 0 → output 0
""")

A1 = np.maximum(0, Z1)    # shape (2, 1)

print(f"  Z[1][0] = {Z1[0,0]:.4f}  →  ReLU = max(0, {Z1[0,0]:.4f}) = {A1[0,0]:.4f}")
print(f"  Z[1][1] = {Z1[1,0]:.4f}  →  ReLU = max(0, {Z1[1,0]:.4f}) = {A1[1,0]:.4f}")
print(f"\n  A[1] = g[1]( Z[1] ) =\n{A1}")
print(f"  A[1] shape: {A1.shape}")


# ──────────────────────────────────────────────────────────────────────
# LAYER 2 — Output layer (Sigmoid)
#
# Formula: Z[2] = W[2] A[1] + b[2]
#
# Shapes:
#   W[2]  : (1, 2)
#   A[1]  : (2, 1)
#   W[2]×A[1] : (1, 2) × (2, 1) = (1, 1)
#   b[2]  : (1, 1)
#   Z[2]  : (1, 1)
# ──────────────────────────────────────────────────────────────────────

print(f"\n{'─'*62}")
print("  LAYER 2 — Linear step")
print(f"{'─'*62}")
print("""
  Formula: Z[2] = W[2] A[1] + b[2]

  Shapes:
    W[2]  (1,2) × A[1] (2,1)  →  (1,1)
    + b[2] (1,1)
    = Z[2] (1,1)
""")

Z2 = W2 @ A1 + b2    # shape (1, 1)

print(f"  W[2] @ A[1]:")
print(f"    {W2[0,0]}×{A1[0,0]:.4f} + {W2[0,1]}×{A1[1,0]:.4f} = {W2[0,0]*A1[0,0]:.4f} + {W2[0,1]*A1[1,0]:.4f} = {W2[0,0]*A1[0,0] + W2[0,1]*A1[1,0]:.4f}")
print(f"\n  + b[2] = {b2[0,0]}")
print(f"\n  Z[2] = W[2] A[1] + b[2] =\n{Z2}")
print(f"  Z[2] shape: {Z2.shape}")


# ──────────────────────────────────────────────────────────────────────
# LAYER 2 — Activation (Sigmoid)
#
# Formula: A[2] = g[2]( Z[2] )
#   g[2] = Sigmoid = 1 / (1 + e⁻ᶻ)
#
# A[2] = ŷ = final prediction
# ──────────────────────────────────────────────────────────────────────

print(f"\n{'─'*62}")
print("  LAYER 2 — Activation step")
print(f"{'─'*62}")
print("""
  Formula: A[2] = g[2]( Z[2] )
    g[2] = Sigmoid = 1 / (1 + e⁻ᶻ)

  A[2] = ŷ = final prediction (probability)
""")

A2 = 1 / (1 + np.exp(-Z2))    # shape (1, 1)

print(f"  sigmoid({Z2[0,0]:.4f}) = 1 / (1 + e^(-{Z2[0,0]:.4f}))")
print(f"                        = 1 / (1 + {np.exp(-Z2[0,0]):.4f})")
print(f"                        = 1 / {1 + np.exp(-Z2[0,0]):.4f}")
print(f"                        = {A2[0,0]:.4f}")
print(f"\n  A[2] = ŷ =\n{A2}")
print(f"  A[2] shape: {A2.shape}")
print(f"\n  Prediction: {A2[0,0]:.4f}  → {A2[0,0]*100:.1f}% probability of class 1")


# ══════════════════════════════════════════════════════════════════════
# COST FUNCTION
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 62}")
print("  COST FUNCTION")
print(f"{'=' * 62}")
print("""
  Formula: J = -(1/m) Σ [ Y·log(A[2]) + (1-Y)·log(1-A[2]) ]

  Y = 1  →  (1-Y) = 0  →  second term vanishes

  J = -[ 1 × log(A[2]) + 0 × log(1-A[2]) ]
    = -log(A[2])
""")

J = -float(Y[0,0] * np.log(A2[0,0]) + (1-Y[0,0]) * np.log(1-A2[0,0]))

print(f"  J = -log({A2[0,0]:.4f})")
print(f"    = -({np.log(A2[0,0]):.4f})")
print(f"    = {J:.4f}")
print(f"\n  Cost J = {J:.4f}")
print(f"  (Lower is better. Perfect prediction → J → 0)")


# ══════════════════════════════════════════════════════════════════════
# BACKWARD PROPAGATION
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 62}")
print("  BACKWARD PROPAGATION")
print(f"{'=' * 62}")


# ──────────────────────────────────────────────────────────────────────
# OUTPUT LAYER — dZ[2]
#
# Formula: dZ[L] = A[L] - Y
#   = dZ[2] = A[2] - Y
#
# This clean formula comes from combining:
#   ∂J/∂A[2]  = -Y/A[2] + (1-Y)/(1-A[2])
#   ∂A[2]/∂Z[2] = A[2] × (1 - A[2])   ← sigmoid derivative
# They multiply and cancel to give simply A[2] - Y
#
# Shape: (n2, m) = (1, 1)
# ──────────────────────────────────────────────────────────────────────

print(f"\n{'─'*62}")
print("  OUTPUT LAYER — dZ[2]")
print(f"{'─'*62}")
print("""
  Formula: dZ[L] = A[L] - Y
           dZ[2] = A[2] - Y

  Why so clean?
    ∂J/∂Z[2] = ∂J/∂A[2] × ∂A[2]/∂Z[2]
             = [-Y/A[2] + (1-Y)/(1-A[2])] × [A[2](1-A[2])]
             = A[2] - Y    ← everything cancels
""")

dZ2 = A2 - Y    # shape (1, 1)

print(f"  dZ[2] = A[2] - Y = {A2[0,0]:.4f} - {Y[0,0]} = {dZ2[0,0]:.4f}")
print(f"  dZ[2] =\n{dZ2}")
print(f"  dZ[2] shape: {dZ2.shape}")
print(f"\n  Negative value ({dZ2[0,0]:.4f}) means prediction was too LOW.")
print(f"  Gradient descent will INCREASE weights to push prediction UP.")


# ──────────────────────────────────────────────────────────────────────
# OUTPUT LAYER — dW[2] and db[2]
#
# Formula: dW[2] = (1/m) dZ[2] (A[1])ᵀ
#
# Shapes:
#   dZ[2]   : (1, 1)
#   (A[1])ᵀ : (1, 2)    ← A[1] was (2,1), transpose gives (1,2)
#   result  : (1, 1) × (1, 2) = (1, 2)  ← same shape as W[2] ✓
#
# Formula: db[2] = (1/m) np.sum(dZ[2], axis=1, keepdims=True)
#   shape: (1, 1)  ← same shape as b[2] ✓
# ──────────────────────────────────────────────────────────────────────

print(f"\n{'─'*62}")
print("  OUTPUT LAYER — dW[2] and db[2]")
print(f"{'─'*62}")
print("""
  Formula: dW[2] = (1/m) dZ[2] (A[1])ᵀ

  Shapes:
    dZ[2]   : (1,1)
    (A[1])ᵀ : (1,2)   ← A[1] transposed from (2,1) to (1,2)
    result  : (1,2)   ← same shape as W[2] ✓
""")

dW2 = (1/m) * dZ2 @ A1.T    # shape (1, 2)

print(f"  dZ[2] @ (A[1])ᵀ:")
print(f"    {dZ2[0,0]:.4f} × {A1[0,0]:.4f} = {dZ2[0,0]*A1[0,0]:.4f}  (gradient for W[2][0,0])")
print(f"    {dZ2[0,0]:.4f} × {A1[1,0]:.4f} = {dZ2[0,0]*A1[1,0]:.4f}  (gradient for W[2][0,1])")
print(f"\n  dW[2] = (1/{m}) × dZ[2] (A[1])ᵀ =\n{dW2}")
print(f"  dW[2] shape: {dW2.shape}  ← same as W[2] {W2.shape} ✓")

print(f"""
  Formula: db[2] = (1/m) np.sum(dZ[2], axis=1, keepdims=True)
    sum across m examples (axis=1)
    keepdims=True keeps shape (1,1) not (1,)
""")

db2 = (1/m) * np.sum(dZ2, axis=1, keepdims=True)    # shape (1, 1)

print(f"  db[2] = {db2[0,0]:.4f}")
print(f"  db[2] shape: {db2.shape}  ← same as b[2] {b2.shape} ✓")


# ──────────────────────────────────────────────────────────────────────
# HIDDEN LAYER — dZ[1]
#
# Formula: dZ[1] = (W[2])ᵀ dZ[2]  *  g'[1]( Z[1] )
#
# Two parts:
#   Part 1: (W[2])ᵀ dZ[2]
#     (W[2])ᵀ : (2, 1)    ← W[2] was (1,2), transpose gives (2,1)
#     dZ[2]   : (1, 1)
#     result  : (2, 1)
#
#   Part 2: g'[1]( Z[1] )
#     ReLU derivative: 1 if Z[1] > 0, else 0
#     Z[1] shape: (2, 1)
#     result   : (2, 1)
#
#   * = element-wise multiplication
#   final dZ[1] shape: (2, 1)  ← same shape as Z[1] ✓
# ──────────────────────────────────────────────────────────────────────

print(f"\n{'─'*62}")
print("  HIDDEN LAYER — dZ[1]")
print(f"{'─'*62}")
print("""
  Formula: dZ[1] = (W[2])ᵀ dZ[2]  *  g'[1]( Z[1] )
                   ──────────────     ──────────────
                   pass error back    chain rule ×
                   to hidden layer    ReLU derivative

  Part 1: (W[2])ᵀ dZ[2]
    (W[2])ᵀ : (2,1)  ← W[2] transposed from (1,2) to (2,1)
    dZ[2]   : (1,1)
    result  : (2,1)

  Part 2: g'[1]( Z[1] )
    ReLU derivative: 1 if Z > 0, else 0
    Z[1] shape: (2,1) → derivative shape: (2,1)

  * = element-wise multiplication (NOT dot product)
""")

# Part 1
part1 = W2.T @ dZ2    # shape (2, 1)
print(f"  Part 1: (W[2])ᵀ dZ[2]")
print(f"    neuron1: {W2[0,0]} × {dZ2[0,0]:.4f} = {W2[0,0]*dZ2[0,0]:.4f}")
print(f"    neuron2: {W2[0,1]} × {dZ2[0,0]:.4f} = {W2[0,1]*dZ2[0,0]:.4f}")
print(f"  result =\n{part1}")

# Part 2 — ReLU derivative
relu_deriv_Z1 = (Z1 > 0).astype(float)    # shape (2, 1)
print(f"\n  Part 2: g'[1]( Z[1] ) = ReLU'( Z[1] )")
print(f"    Z[1][0] = {Z1[0,0]:.4f} > 0  →  g'= {relu_deriv_Z1[0,0]:.0f}")
print(f"    Z[1][1] = {Z1[1,0]:.4f} > 0  →  g'= {relu_deriv_Z1[1,0]:.0f}")
print(f"  g'[1](Z[1]) =\n{relu_deriv_Z1}")

# Element-wise multiply
dZ1 = part1 * relu_deriv_Z1    # shape (2, 1)
print(f"\n  dZ[1] = Part1 * Part2  (element-wise)")
print(f"    neuron1: {part1[0,0]:.4f} × {relu_deriv_Z1[0,0]:.0f} = {dZ1[0,0]:.4f}")
print(f"    neuron2: {part1[1,0]:.4f} × {relu_deriv_Z1[1,0]:.0f} = {dZ1[1,0]:.4f}")
print(f"\n  dZ[1] =\n{dZ1}")
print(f"  dZ[1] shape: {dZ1.shape}  ← same as Z[1] {Z1.shape} ✓")


# ──────────────────────────────────────────────────────────────────────
# HIDDEN LAYER — dW[1] and db[1]
#
# Formula: dW[1] = (1/m) dZ[1] (A[0])ᵀ
#   Note: A[0] = X
#
# Shapes:
#   dZ[1]   : (2, 1)
#   (A[0])ᵀ : (1, 2)    ← X was (2,1), transpose gives (1,2)
#   result  : (2, 1) × (1, 2) = (2, 2)  ← same shape as W[1] ✓
#
# Formula: db[1] = (1/m) np.sum(dZ[1], axis=1, keepdims=True)
#   shape: (2, 1)  ← same shape as b[1] ✓
# ──────────────────────────────────────────────────────────────────────

print(f"\n{'─'*62}")
print("  HIDDEN LAYER — dW[1] and db[1]")
print(f"{'─'*62}")
print("""
  Formula: dW[1] = (1/m) dZ[1] (A[0])ᵀ
    Note: A[0] = X

  Shapes:
    dZ[1]   : (2,1)
    (A[0])ᵀ : (1,2)   ← X transposed from (2,1) to (1,2)
    result  : (2,2)   ← same shape as W[1] ✓
""")

dW1 = (1/m) * dZ1 @ A0.T    # shape (2, 2)

print(f"  dZ[1] @ (A[0])ᵀ:")
print(f"    [{dZ1[0,0]:.4f}] × [{A0[0,0]:.1f}, {A0[1,0]:.1f}]")
print(f"    [{dZ1[1,0]:.4f}] × [{A0[0,0]:.1f}, {A0[1,0]:.1f}]")
print(f"\n  dW[1] = (1/{m}) × dZ[1] (A[0])ᵀ =\n{dW1}")
print(f"  dW[1] shape: {dW1.shape}  ← same as W[1] {W1.shape} ✓")

print(f"""
  Formula: db[1] = (1/m) np.sum(dZ[1], axis=1, keepdims=True)
""")

db1 = (1/m) * np.sum(dZ1, axis=1, keepdims=True)    # shape (2, 1)

print(f"  db[1] =\n{db1}")
print(f"  db[1] shape: {db1.shape}  ← same as b[1] {b1.shape} ✓")


# ══════════════════════════════════════════════════════════════════════
# WEIGHT UPDATE
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 62}")
print("  WEIGHT UPDATE")
print(f"{'=' * 62}")
print("""
  Formula:
    W[l] = W[l] - α × dW[l]
    b[l] = b[l] - α × db[l]

  α = 0.1  (learning rate)
  Subtracting gradient moves weights toward lower cost.
""")

alpha = 0.1

W1_new = W1 - alpha * dW1
b1_new = b1 - alpha * db1
W2_new = W2 - alpha * dW2
b2_new = b2 - alpha * db2

print(f"  W[2] update:")
print(f"    before : {W2}")
print(f"    - α×dW[2]: {alpha} × {dW2}")
print(f"    after  : {W2_new}")

print(f"\n  b[2] update:")
print(f"    before : {b2[0,0]:.4f}")
print(f"    after  : {b2_new[0,0]:.4f}")

print(f"\n  W[1] update:")
print(f"    before :\n{W1}")
print(f"    - α×dW[1]:\n{alpha * dW1}")
print(f"    after  :\n{W1_new}")

print(f"\n  b[1] update:")
print(f"    before :\n{b1}")
print(f"    after  :\n{b1_new}")


# ══════════════════════════════════════════════════════════════════════
# VERIFY — RUN FORWARD PASS WITH UPDATED WEIGHTS
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 62}")
print("  VERIFY — Forward pass with updated weights")
print(f"{'=' * 62}")

Z1_new = W1_new @ X + b1_new
A1_new = np.maximum(0, Z1_new)
Z2_new = W2_new @ A1_new + b2_new
A2_new = 1 / (1 + np.exp(-Z2_new))
J_new  = -float(Y[0,0] * np.log(A2_new[0,0]) + (1-Y[0,0]) * np.log(1-A2_new[0,0]))

print(f"""
  Before update:  ŷ = A[2] = {A2[0,0]:.4f}   J = {J:.4f}
  After  update:  ŷ = A[2] = {A2_new[0,0]:.4f}   J = {J_new:.4f}
""")
print(f"  Prediction moved from {A2[0,0]:.4f} → {A2_new[0,0]:.4f}")
print(f"  Cost dropped from {J:.4f} → {J_new:.4f}")
print(f"  One step of gradient descent improved the prediction.")


# ══════════════════════════════════════════════════════════════════════
# SUMMARY OF ALL GRADIENTS
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 62}")
print("  SUMMARY — All gradients in order")
print(f"{'=' * 62}")
print(f"""
  FORWARD
  ────────────────────────────────────────────
  Z[1] = W[1] A[0] + b[1]     = {Z1.T}
  A[1] = ReLU( Z[1] )          = {A1.T}
  Z[2] = W[2] A[1] + b[2]     = {Z2}
  A[2] = sigmoid( Z[2] )       = {A2[0,0]:.4f}   ← ŷ

  COST
  ────────────────────────────────────────────
  J    = -log(A[2])             = {J:.4f}

  BACKWARD
  ────────────────────────────────────────────
  dZ[2] = A[2] - Y              = {dZ2[0,0]:.4f}
  dW[2] = (1/m) dZ[2] (A[1])ᵀ  = {dW2}
  db[2] = (1/m) Σ dZ[2]         = {db2[0,0]:.4f}
  dZ[1] = (W[2])ᵀ dZ[2] * ReLU'(Z[1])
        = {dZ1.T}
  dW[1] = (1/m) dZ[1] (A[0])ᵀ
        =\n{dW1}
  db[1] = (1/m) Σ dZ[1]         = {db1.T}

  UPDATE  (α = {alpha})
  ────────────────────────────────────────────
  W[l] = W[l] - α × dW[l]
  b[l] = b[l] - α × db[l]
""")
