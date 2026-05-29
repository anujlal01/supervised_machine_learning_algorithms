import numpy as np

# ══════════════════════════════════════════════════════════════════════
# NEURAL NETWORK FROM SCRATCH
# Using exact Coursera notation:
#
#   FORWARD:
#     Z[l] = W[l] A[l-1] + b[l]
#     A[l] = g[l]( Z[l] )
#
#   COST:
#     J = -(1/m) Σ [ Y·log(A[L]) + (1-Y)·log(1-A[L]) ]
#
#   BACKWARD:
#     dZ[L]   = A[L] - Y
#     dW[l]   = (1/m) dZ[l] (A[l-1])ᵀ
#     db[l]   = (1/m) np.sum(dZ[l], axis=1, keepdims=True)
#     dZ[l-1] = (W[l])ᵀ dZ[l]  *  g'[l-1]( Z[l-1] )
#
#   UPDATE:
#     W[l] = W[l] - α × dW[l]
#     b[l] = b[l] - α × db[l]
#
# Network architecture:
#   Layer 0 (input)  : 2 features
#   Layer 1 (hidden) : 4 neurons, ReLU
#   Layer 2 (output) : 1 neuron,  Sigmoid
#
# Task: binary classification (predict 0 or 1)
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — DATASET
#
# X shape: (n0, m) = (2, 10)
#   features are ROWS, examples are COLUMNS  ← Coursera convention
#   This is different from sklearn where rows are examples.
#
# Y shape: (1, m) = (1, 10)
#   one label per example
#
# X looks like this:
#
#           ex1   ex2   ex3  ...  ex10
# feature1 [ 1.2, -0.5,  2.1 ...  0.8 ]
# feature2 [ 0.3,  1.4, -0.2 ... -1.1 ]
# ──────────────────────────────────────────────────────────────────────

np.random.seed(42)

X = np.array([
    [ 1.2, -0.5,  2.1,  0.8, -1.3,  1.7, -0.2,  0.9,  1.5, -0.8],
    [ 0.3,  1.4, -0.2, -1.1,  0.7, -0.5,  1.2,  0.4, -0.9,  0.6]
])

Y = np.array([[1, 0, 1, 0, 0, 1, 0, 1, 1, 0]])

m  = X.shape[1]    # number of training examples = 10
n0 = X.shape[0]    # input features = 2

print("── STEP 1: Dataset ──")
print(f"  X shape : {X.shape}   (n0 features × m examples)")
print(f"  Y shape : {Y.shape}    (1 × m examples)")
print(f"  m = {m} training examples")
print(f"  n0 = {n0} input features\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — NETWORK ARCHITECTURE
#
# layer_dims defines the number of neurons per layer.
# Index 0 = input layer (no computation, just features)
# Index 1 = first hidden layer
# Index 2 = output layer
#
# layer_dims = [n0, n1, n2] = [2, 4, 1]
#   n0 = 2  input features
#   n1 = 4  hidden neurons
#   n2 = 1  output neuron (binary classification)
# ──────────────────────────────────────────────────────────────────────

layer_dims = [2, 4, 1]
L = len(layer_dims) - 1    # L = 2  (number of layers, not counting input)

print("── STEP 2: Architecture ──")
print(f"  layer_dims : {layer_dims}")
print(f"  L = {L} layers (hidden + output, not counting input)\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — INITIALIZE PARAMETERS
#
# For each layer l:
#   W[l]  shape: (n_l, n_{l-1})
#   b[l]  shape: (n_l, 1)
#
# W[1] shape: (n1, n0) = (4, 2)    ← 4 hidden neurons, 2 inputs each
# b[1] shape: (n1, 1)  = (4, 1)
# W[2] shape: (n2, n1) = (1, 4)    ← 1 output neuron, 4 inputs
# b[2] shape: (n2, 1)  = (1, 1)
#
# We use He initialization for W:
#   W[l] = random × sqrt(2 / n_{l-1})
#   This keeps activations in a healthy range.
#   Prevents vanishing/exploding gradients from the start.
#
# b[l] initialized to zeros — safe for all layers.
# ──────────────────────────────────────────────────────────────────────

def initialize_parameters(layer_dims):
    """
    Initialize W and b for all layers.
    Returns a dictionary: params['W1'], params['b1'], params['W2'], params['b2']
    """
    params = {}
    L = len(layer_dims) - 1

    for l in range(1, L + 1):
        n_l      = layer_dims[l]        # neurons in current layer
        n_l_prev = layer_dims[l - 1]    # neurons in previous layer

        # W[l] shape: (n_l, n_{l-1})
        # He initialization: * sqrt(2 / n_{l-1})
        params[f'W{l}'] = np.random.randn(n_l, n_l_prev) * np.sqrt(2 / n_l_prev)

        # b[l] shape: (n_l, 1)
        params[f'b{l}'] = np.zeros((n_l, 1))

    return params

params = initialize_parameters(layer_dims)

print("── STEP 3: Initialized parameters ──")
for l in range(1, L + 1):
    print(f"  W[{l}] shape: {params[f'W{l}'].shape}   b[{l}] shape: {params[f'b{l}'].shape}")
print()


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — ACTIVATION FUNCTIONS AND DERIVATIVES
#
# Forward pass uses the function itself.
# Backward pass uses the derivative.
#
# Sigmoid:
#   g(z)  = 1 / (1 + e⁻ᶻ)
#   g'(z) = A[l] * (1 - A[l])
#
# ReLU:
#   g(z)  = max(0, z)
#   g'(z) = 1 if z > 0, else 0
# ──────────────────────────────────────────────────────────────────────

def sigmoid(Z):
    """
    Formula: g(Z) = 1 / (1 + e⁻ᶻ)
    Output always between 0 and 1.
    Used in output layer for binary classification.
    """
    return 1 / (1 + np.exp(-Z))

def sigmoid_derivative(Z):
    """
    Formula: g'(Z) = A * (1 - A)   where A = sigmoid(Z)
    Maximum value is 0.25 at Z=0.
    Approaches 0 at extremes — causes vanishing gradient.
    """
    A = sigmoid(Z)
    return A * (1 - A)

def relu(Z):
    """
    Formula: g(Z) = max(0, Z)
    Used in hidden layers.
    Passes positive values unchanged, kills negatives.
    """
    return np.maximum(0, Z)

def relu_derivative(Z):
    """
    Formula: g'(Z) = 1 if Z > 0, else 0
    Gradient = 1 for positive Z → does NOT shrink gradient.
    This is why ReLU solves vanishing gradient for hidden layers.
    """
    return (Z > 0).astype(float)


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — FORWARD PROPAGATION
#
# Formula per layer:
#   Z[l] = W[l] A[l-1] + b[l]    ← linear step
#   A[l] = g[l]( Z[l] )           ← activation step
#
# Shapes:
#   W[l]    : (n_l, n_{l-1})
#   A[l-1]  : (n_{l-1}, m)
#   W[l] × A[l-1] → (n_l, m)
#   b[l]    : (n_l, 1) broadcast to (n_l, m)
#   Z[l]    : (n_l, m)
#   A[l]    : (n_l, m)
#
# We save Z[l] and A[l] in a cache.
# We need them during backpropagation.
# ──────────────────────────────────────────────────────────────────────

def forward_propagation(X, params, layer_dims):
    """
    Runs forward pass through all layers.
    Returns final prediction A[L] and cache of all Z and A values.

    Cache is needed for backpropagation:
      cache['A0'] = X
      cache['Z1'], cache['A1']   ← hidden layer
      cache['Z2'], cache['A2']   ← output layer
    """
    cache = {}
    L = len(layer_dims) - 1

    # A[0] = X  (input layer — no computation)
    cache['A0'] = X

    for l in range(1, L + 1):
        W = params[f'W{l}']       # shape: (n_l, n_{l-1})
        b = params[f'b{l}']       # shape: (n_l, 1)
        A_prev = cache[f'A{l-1}'] # shape: (n_{l-1}, m)

        # ── Formula: Z[l] = W[l] A[l-1] + b[l] ──────────────────────
        # W[l] × A[l-1] → (n_l, n_{l-1}) × (n_{l-1}, m) = (n_l, m)
        # b[l] is (n_l, 1) → numpy broadcasts it across all m columns
        Z = W @ A_prev + b                  # shape: (n_l, m)

        # ── Formula: A[l] = g[l]( Z[l] ) ─────────────────────────────
        # Hidden layers use ReLU
        # Output layer uses Sigmoid
        if l == L:
            A = sigmoid(Z)                  # output layer → sigmoid
        else:
            A = relu(Z)                     # hidden layers → ReLU

        cache[f'Z{l}'] = Z
        cache[f'A{l}'] = A

    A_L = cache[f'A{L}']    # final prediction ŷ = A[L]
    return A_L, cache

A_L, cache = forward_propagation(X, params, layer_dims)

print("── STEP 5: Forward propagation ──")
for l in range(1, L + 1):
    print(f"  Z[{l}] shape: {cache[f'Z{l}'].shape}   A[{l}] shape: {cache[f'A{l}'].shape}")
print(f"  A[L] = ŷ shape: {A_L.shape}   (predictions for all {m} examples)")
print(f"  First 5 predictions: {A_L[0, :5].round(4)}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — COST FUNCTION
#
# Formula:
#   J = -(1/m) Σ [ Y * log(A[L]) + (1-Y) * log(1 - A[L]) ]
#
# Why this formula?
#   When Y=1: only  Y * log(A[L])      matters → want A[L] close to 1
#   When Y=0: only (1-Y)·log(1-A[L])  matters → want A[L] close to 0
#
# Adding 1e-15 inside log() prevents log(0) which is undefined.
# ──────────────────────────────────────────────────────────────────────

def compute_cost(A_L, Y, m):
    """
    Formula: J = -(1/m) Σ [ Y·log(A[L]) + (1-Y)·log(1-A[L]) ]
    Returns a scalar — single cost value for all m examples.
    """
    J = -(1/m) * np.sum(
        Y * np.log(A_L + 1e-15) + (1 - Y) * np.log(1 - A_L + 1e-15)
    )
    return J

J = compute_cost(A_L, Y, m)
print(f"── STEP 6: Cost ──")
print(f"  J = {J:.6f}\n")


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — BACKWARD PROPAGATION
#
# We go backwards from layer L to layer 1.
#
# Step 1 — Output layer error:
#   dZ[L] = A[L] - Y
#
# Step 2 — For each layer l = L down to 1:
#
#   dW[l]   = (1/m) dZ[l] (A[l-1])ᵀ
#
#   db[l]   = (1/m) np.sum(dZ[l], axis=1, keepdims=True)
#
#   dZ[l-1] = (W[l])ᵀ dZ[l]  *  g'[l-1]( Z[l-1] )
#              ───────────────    ─────────────────
#              pass error back    multiply by activation derivative
#              to previous layer  (chain rule)
#
# Note:
#   *  = element-wise multiplication (NOT dot product)
#   ᵀ  = transpose
#   keepdims=True keeps shape (n_l, 1) instead of collapsing to (n_l,)
# ──────────────────────────────────────────────────────────────────────

def backward_propagation(A_L, Y, params, cache, layer_dims, m):
    """
    Runs backward pass through all layers.
    Returns gradients dictionary:
      grads['dW1'], grads['db1']
      grads['dW2'], grads['db2']
    """
    grads = {}
    L = len(layer_dims) - 1

    # ── Formula: dZ[L] = A[L] - Y ─────────────────────────────────────
    # Output layer error.
    # This clean formula comes from combining:
    #   derivative of cross entropy w.r.t A[L]
    #   × derivative of sigmoid w.r.t Z[L]
    # They cancel beautifully leaving just A[L] - Y.
    dZ = A_L - Y                            # shape: (n_L, m) = (1, 10)

    for l in range(L, 0, -1):

        A_prev = cache[f'A{l-1}']           # shape: (n_{l-1}, m)
        W      = params[f'W{l}']            # shape: (n_l, n_{l-1})

        # ── Formula: dW[l] = (1/m) dZ[l] (A[l-1])ᵀ ──────────────────
        # dZ[l]   shape: (n_l, m)
        # A[l-1]ᵀ shape: (m, n_{l-1})
        # result  shape: (n_l, n_{l-1})  ← same as W[l]
        dW = (1/m) * dZ @ A_prev.T          # shape: (n_l, n_{l-1})

        # ── Formula: db[l] = (1/m) np.sum(dZ[l], axis=1, keepdims=True)
        # Sum across all m examples (axis=1 = sum across columns)
        # keepdims=True keeps shape (n_l, 1) not (n_l,)
        db = (1/m) * np.sum(dZ, axis=1, keepdims=True)   # shape: (n_l, 1)

        # ── Formula: dZ[l-1] = (W[l])ᵀ dZ[l]  *  g'[l-1]( Z[l-1] ) ──
        # First part: (W[l])ᵀ dZ[l]
        #   W[l]ᵀ shape: (n_{l-1}, n_l)
        #   dZ[l] shape: (n_l, m)
        #   result shape: (n_{l-1}, m)  ← passes error back to previous layer
        #
        # Second part: g'[l-1]( Z[l-1] )
        #   Derivative of the activation function at layer l-1
        #   * means element-wise multiplication (chain rule)
        #
        # We only compute dZ[l-1] if there is a previous layer to update
        if l > 1:
            Z_prev = cache[f'Z{l-1}']       # shape: (n_{l-1}, m)

            # all hidden layers used ReLU → use ReLU derivative
            dZ = W.T @ dZ * relu_derivative(Z_prev)   # shape: (n_{l-1}, m)

        grads[f'dW{l}'] = dW
        grads[f'db{l}'] = db

    return grads

grads = backward_propagation(A_L, Y, params, cache, layer_dims, m)

print("── STEP 7: Backward propagation ──")
for l in range(1, L + 1):
    print(f"  dW[{l}] shape: {grads[f'dW{l}'].shape}   db[{l}] shape: {grads[f'db{l}'].shape}")
print()


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — UPDATE PARAMETERS
#
# Formula:
#   W[l] = W[l] - α × dW[l]
#   b[l] = b[l] - α × db[l]
#
# α = learning rate (step size for gradient descent)
# Subtracting gradient moves weights in direction of lower cost.
# ──────────────────────────────────────────────────────────────────────

def update_parameters(params, grads, alpha, L):
    """
    Formula:
      W[l] = W[l] - α × dW[l]
      b[l] = b[l] - α × db[l]
    """
    for l in range(1, L + 1):
        params[f'W{l}'] = params[f'W{l}'] - alpha * grads[f'dW{l}']
        params[f'b{l}'] = params[f'b{l}'] - alpha * grads[f'db{l}']
    return params


# ──────────────────────────────────────────────────────────────────────
# STEP 9 — TRAINING LOOP
#
# Each iteration:
#   1. Forward  → Z[l] = W[l] A[l-1] + b[l],  A[l] = g[l](Z[l])
#   2. Cost     → J = -(1/m) Σ [Y·log(A[L]) + (1-Y)·log(1-A[L])]
#   3. Backward → dZ[L]=A[L]-Y, dW[l], db[l], dZ[l-1]
#   4. Update   → W[l] = W[l] - α×dW[l],  b[l] = b[l] - α×db[l]
# ──────────────────────────────────────────────────────────────────────

alpha        = 0.1     # learning rate
iterations   = 2000
cost_history = []

params = initialize_parameters(layer_dims)    # fresh start

print("── STEP 9: Training ──")

for i in range(iterations):

    # 1. Forward propagation
    # Formula: Z[l] = W[l] A[l-1] + b[l],  A[l] = g[l](Z[l])
    A_L, cache = forward_propagation(X, params, layer_dims)

    # 2. Compute cost
    # Formula: J = -(1/m) Σ [Y·log(A[L]) + (1-Y)·log(1-A[L])]
    J = compute_cost(A_L, Y, m)
    cost_history.append(J)

    # 3. Backward propagation
    # Formula: dZ[L]=A[L]-Y, dW[l]=(1/m)dZ[l](A[l-1])ᵀ, db[l], dZ[l-1]
    grads = backward_propagation(A_L, Y, params, cache, layer_dims, m)

    # 4. Update parameters
    # Formula: W[l] = W[l] - α×dW[l],  b[l] = b[l] - α×db[l]
    params = update_parameters(params, grads, alpha, L)

    if i % 200 == 0:
        print(f"  Iteration {i:5d} | Cost J: {J:.6f}")

print(f"  Iteration  1999 | Cost J: {cost_history[-1]:.6f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 10 — PREDICT AND EVALUATE
#
# Run forward propagation one final time with learned parameters.
# Apply threshold 0.5 to convert probability to class label.
#   A[L] >= 0.5  → predict 1
#   A[L] <  0.5  → predict 0
# ──────────────────────────────────────────────────────────────────────

def predict(X, params, layer_dims, threshold=0.5):
    """
    Forward propagation → probabilities → threshold → class labels.
    Returns both probabilities and binary predictions.
    """
    A_L, _ = forward_propagation(X, params, layer_dims)
    predictions = (A_L >= threshold).astype(int)
    return A_L, predictions

probs, preds = predict(X, params, layer_dims)

correct  = np.sum(preds == Y)
accuracy = correct / m * 100

print(f"\n── STEP 10: Final evaluation ──")
print(f"  Correct predictions : {correct} / {m}")
print(f"  Accuracy            : {accuracy:.1f}%")

print(f"\n── Actual vs Predicted ──")
print(f"  {'Example':<10} {'Actual':>8} {'Prob':>8} {'Predicted':>10} {'Correct?':>10}")
print(f"  {'-'*50}")
for i in range(m):
    actual = int(Y[0, i])
    prob   = float(probs[0, i])
    pred   = int(preds[0, i])
    mark   = "✓" if actual == pred else "✗"
    print(f"  ex{i+1:<8} {actual:>8} {prob:>8.3f} {pred:>10} {mark:>10}")


# ──────────────────────────────────────────────────────────────────────
# STEP 11 — FINAL LEARNED PARAMETERS
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 11: Learned parameters ──")
for l in range(1, L + 1):
    print(f"\n  W[{l}] shape {params[f'W{l}'].shape}:")
    print(f"  {params[f'W{l}'].round(4)}")
    print(f"  b[{l}] shape {params[f'b{l}'].shape}:")
    print(f"  {params[f'b{l}'].round(4)}")
