import numpy as np
import tensorflow as tf

# ══════════════════════════════════════════════════════════════════════
# NEURAL NETWORK USING TENSORFLOW
# Coursera notation throughout.
#
# Architecture (same as our manual implementation):
#   Layer 0 (input)  : n[0] = 2  features
#   Layer 1 (hidden) : n[1] = 2  neurons   ReLU
#   Layer 2 (output) : n[2] = 1  neuron    Sigmoid
#   L = 2
#
# Coursera formulas TensorFlow handles automatically:
#
#   FORWARD:
#     Z[l] = W[l] A[l-1] + b[l]      → Dense layer
#     A[l] = g[l]( Z[l] )             → activation='relu' or 'sigmoid'
#
#   COST:
#     J = -(1/m) Σ [Y·log(A[L]) + (1-Y)·log(1-A[L])]
#                                      → BinaryCrossentropy loss
#
#   BACKWARD:
#     dZ[L]   = A[L] - Y
#     dW[l]   = (1/m) dZ[l] (A[l-1])ᵀ   → tf.GradientTape
#     db[l]   = (1/m) np.sum(dZ[l])      → tf.GradientTape
#     dZ[l-1] = (W[l])ᵀ dZ[l] * g'(Z[l-1]) → tf.GradientTape
#
#   UPDATE:
#     W[l] = W[l] - α × dW[l]         → Adam optimizer
#     b[l] = b[l] - α × db[l]         → Adam optimizer
# ══════════════════════════════════════════════════════════════════════

print("TensorFlow version:", tf.__version__)


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — DATASET
#
# IMPORTANT: TensorFlow uses a DIFFERENT convention from Coursera.
#
# Coursera convention (what we used manually):
#   X shape: (n[0], m)  — features as ROWS, examples as COLUMNS
#
# TensorFlow convention:
#   X shape: (m, n[0])  — examples as ROWS, features as COLUMNS
#
# This is the only difference. All formulas remain the same.
# ──────────────────────────────────────────────────────────────────────

X_train = np.array([
    [2.0,  3.0],
    [-0.5, 1.4],
    [2.1, -0.2],
    [0.8, -1.1],
    [-1.3, 0.7],
    [1.7, -0.5],
    [-0.2, 1.2],
    [0.9,  0.4],
    [1.5, -0.9],
    [-0.8, 0.6],
], dtype=np.float32)

Y_train = np.array([[1],[0],[1],[0],[0],[1],[0],[1],[1],[0]],
                   dtype=np.float32)

m  = X_train.shape[0]
n0 = X_train.shape[1]

print("\n── STEP 1: Dataset ──")
print(f"  X_train shape : {X_train.shape}  (m={m} × n[0]={n0})")
print(f"  Y_train shape : {Y_train.shape}")
print(f"  Note: TensorFlow uses (m, n) — Coursera uses (n, m)")


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — BUILD THE MODEL
#
# tf.keras.Sequential stacks layers in order.
# Each Dense layer implements:
#   Z[l] = W[l] A[l-1] + b[l]   (forward pass)
#   A[l] = g[l](Z[l])            (activation)
#
# Layer 1: n[1]=2 neurons, ReLU
#   Formula: Z[1] = W[1] A[0] + b[1],  A[1] = ReLU(Z[1])
#
# Layer 2: n[2]=1 neuron, Sigmoid
#   Formula: Z[2] = W[2] A[1] + b[2],  A[2] = sigmoid(Z[2]) = ŷ
# ──────────────────────────────────────────────────────────────────────

tf.random.set_seed(42)

model = tf.keras.Sequential([
    # Layer 1 — hidden: Z[1]=W[1]A[0]+b[1],  A[1]=ReLU(Z[1])
    tf.keras.layers.Dense(
        units=2,
        activation='relu',
        input_shape=(n0,),
        kernel_initializer='he_normal',   # He init: W ~ N(0, sqrt(2/n[l-1]))
        bias_initializer='zeros',
        name='layer_1'
    ),
    # Layer 2 — output: Z[2]=W[2]A[1]+b[2],  A[2]=sigmoid(Z[2])=ŷ
    tf.keras.layers.Dense(
        units=1,
        activation='sigmoid',
        kernel_initializer='glorot_uniform',
        bias_initializer='zeros',
        name='layer_2'
    ),
])

# Trigger model build so weights are created
_ = model(X_train[:1])

print("\n── STEP 2: Model architecture ──")
model.summary()


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — COMPILE
#
# optimizer → W[l] = W[l] - α × dW[l]  (Adam version)
# loss      → J = -(1/m) Σ [Y·log(A[L]) + (1-Y)·log(1-A[L])]
# metrics   → accuracy during training
# ──────────────────────────────────────────────────────────────────────

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
    metrics=['accuracy']
)

print("\n── STEP 3: Compiled ──")
print(f"  Optimizer : Adam  (α = 0.01)")
print(f"  Loss      : J = -(1/m) Σ [Y·log(A[L]) + (1-Y)·log(1-A[L])]")
print(f"  Metrics   : accuracy")


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — INSPECT INITIAL WEIGHTS
#
# TF stores W as (n[l-1], n[l]) — Coursera is (n[l], n[l-1])
# We show both for clarity.
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 4: Initial weights ──")
for l, layer in enumerate(model.layers, 1):
    W_tf, b = layer.get_weights()
    W_coursera = W_tf.T
    print(f"\n  layer_{l}:")
    print(f"    W[{l}] TF shape    : {W_tf.shape}  (n[{l-1}], n[{l}])")
    print(f"    W[{l}] Coursera shape: {W_coursera.shape}  (n[{l}], n[{l-1}])")
    print(f"    W[{l}] =\n{W_tf.round(4)}")
    print(f"    b[{l}] = {b.round(4)}")


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — VERIFY FORWARD PASS WITH WALKTHROUGH WEIGHTS
#
# Set exact weights from our manual walkthrough to confirm
# TF produces the same A[1]=[[1.7, 0.5]] and A[2]=[[0.7369]]
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 5: Verify forward pass (walkthrough weights) ──")

# TF stores W transposed vs Coursera
# Coursera W[1] = [[0.5, 0.2],[0.3,-0.1]] shape (n[1],n[0])=(2,2)
# TF kernel = W[1].T                       shape (n[0],n[1])=(2,2)
W1_tf = np.array([[0.5, 0.3],
                   [0.2,-0.1]], dtype=np.float32)   # TF: (n[0], n[1])
b1_tf = np.array([0.1, 0.2],   dtype=np.float32)

W2_tf = np.array([[0.4],
                   [0.6]], dtype=np.float32)         # TF: (n[1], n[2])
b2_tf = np.array([0.05], dtype=np.float32)

model.layers[0].set_weights([W1_tf, b1_tf])
model.layers[1].set_weights([W2_tf, b2_tf])

x_walk = np.array([[2.0, 3.0]], dtype=np.float32)

# Intermediate output A[1]
A1_tf = model.layers[0](x_walk).numpy()
# Final output A[2] = ŷ
A2_tf = model.predict(x_walk, verbose=0)

print(f"\n  Input: x1=2.0, x2=3.0  (our walkthrough example)")
print(f"\n  Layer 1 — Z[1]=W[1]A[0]+b[1],  A[1]=ReLU(Z[1])")
print(f"    A[1] = {A1_tf}  ← expected [[1.7, 0.5]]")
print(f"\n  Layer 2 — Z[2]=W[2]A[1]+b[2],  A[2]=sigmoid(Z[2])")
print(f"    A[2] = ŷ = {A2_tf}  ← expected [[0.7369]]")


# ──────────────────────────────────────────────────────────────────────
# STEP 6 — TRAIN
#
# model.fit() runs the full training loop every epoch:
#   Forward  → Z[l]=W[l]A[l-1]+b[l], A[l]=g[l](Z[l])
#   Cost     → J=-(1/m)Σ[Y·log(A[L])+(1-Y)·log(1-A[L])]
#   Backward → dZ,dW,db via GradientTape (chain rule)
#   Update   → W[l]=W[l]-α×dW[l]  (Adam)
# ──────────────────────────────────────────────────────────────────────

tf.random.set_seed(42)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(2, activation='relu', input_shape=(n0,),
                          kernel_initializer='he_normal',
                          bias_initializer='zeros', name='layer_1'),
    tf.keras.layers.Dense(1, activation='sigmoid',
                          kernel_initializer='glorot_uniform',
                          bias_initializer='zeros', name='layer_2'),
])
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
    metrics=['accuracy']
)

print("\n── STEP 6: Training ──")
history = model.fit(X_train, Y_train, epochs=500,
                    batch_size=None, verbose=0)

print(f"  {'Epoch':<8} {'Cost J':>12} {'Accuracy':>12}")
print(f"  {'-'*36}")
for i in [0, 50, 100, 200, 300, 400, 499]:
    j   = history.history['loss'][i]
    acc = history.history['accuracy'][i]
    print(f"  {i:<8} {j:>12.6f} {acc:>11.1%}")


# ──────────────────────────────────────────────────────────────────────
# STEP 7 — LEARNED PARAMETERS
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 7: Learned parameters ──")
for l, layer in enumerate(model.layers, 1):
    W_tf, b = layer.get_weights()
    W_c = W_tf.T   # convert to Coursera shape
    print(f"\n  layer_{l}:")
    print(f"    W[{l}] Coursera (n[{l}], n[{l-1}]): {W_c.round(4)}")
    print(f"    b[{l}] : {b.round(4)}")


# ──────────────────────────────────────────────────────────────────────
# STEP 8 — PREDICT AND EVALUATE
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 8: Predictions ──")
probs = model.predict(X_train, verbose=0)
preds = (probs >= 0.5).astype(int)

print(f"\n  {'Ex':<6} {'Actual':>8} {'P(y=1)':>10} {'Pred':>6} {'OK?':>6}")
print(f"  {'-'*42}")
for i in range(m):
    actual = int(Y_train[i,0])
    prob   = float(probs[i,0])
    pred   = int(preds[i,0])
    mark   = "✓" if actual == pred else "✗"
    print(f"  ex{i+1:<4} {actual:>8} {prob:>10.4f} {pred:>6} {mark:>6}")

J_final, acc_final = model.evaluate(X_train, Y_train, verbose=0)
print(f"\n  Cost J   : {J_final:.6f}")
print(f"  Accuracy : {acc_final:.1%}  ({int(round(acc_final*m))}/{m} correct)")


# ──────────────────────────────────────────────────────────────────────
# STEP 9 — GRADIENTTAPE — ONE MANUAL STEP
#
# Shows exactly what GradientTape computes:
# the same dW[l] and db[l] from our manual backprop walkthrough.
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 9: GradientTape — one step (walkthrough weights) ──")

model.layers[0].set_weights([W1_tf, b1_tf])
model.layers[1].set_weights([W2_tf, b2_tf])

x_s = tf.constant([[2.0, 3.0]], dtype=tf.float32)
y_s = tf.constant([[1.0]],      dtype=tf.float32)
loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)

with tf.GradientTape() as tape:
    # FORWARD: Z[l]=W[l]A[l-1]+b[l], A[l]=g[l](Z[l])
    A2 = model(x_s, training=True)
    # COST: J = -(1/m) Σ [Y·log(A[L]) + (1-Y)·log(1-A[L])]
    J  = loss_fn(y_s, A2)

# BACKWARD: computes dW[l] and db[l] for all l via chain rule
grads = tape.gradient(J, model.trainable_variables)

print(f"\n  ŷ = A[2]  = {A2.numpy()[0,0]:.4f}  (expected 0.7369)")
print(f"  Cost J    = {J.numpy():.4f}  (expected 0.3053)")
print(f"\n  Gradients from GradientTape:")
names = ['dW[1] (TF shape)', 'db[1]', 'dW[2] (TF shape)', 'db[2]']
for name, g in zip(names, grads):
    print(f"    {name} = {g.numpy().round(4)}")
print(f"\n  Manual walkthrough (Coursera shape):")
print(f"    dW[2] = [[-0.4472, -0.1315]]")
print(f"    db[2] = [-0.2631]")
print(f"    dW[1] = [[-0.2105, -0.3157], [-0.3157, -0.4736]]")
print(f"    db[1] = [-0.1052, -0.1579]")


# ──────────────────────────────────────────────────────────────────────
# STEP 10 — COMPARISON TABLE
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 10: Manual vs TensorFlow ──")
print("""
  FORMULA (Coursera)             MANUAL (~100 lines)     TENSORFLOW
  ────────────────────────────────────────────────────────────────────
  Z[l]=W[l]A[l-1]+b[l]          Z = W @ A_prev + b      Dense(units)
  A[l]=ReLU(Z[l])                A = np.maximum(0,Z)     activation='relu'
  A[L]=sigmoid(Z[L])             A = 1/(1+exp(-Z))       activation='sigmoid'
  J=-(1/m)Σ[Y·log(A[L])...]     compute_cost()          BinaryCrossentropy
  dZ[L]=A[L]-Y                   dZ = A_L - Y            GradientTape auto
  dW[l]=(1/m)dZ[l](A[l-1])ᵀ    dW=(1/m)*dZ@A_prev.T    GradientTape auto
  db[l]=(1/m)Σdz[l]              db=(1/m)*sum(dZ)        GradientTape auto
  dZ[l-1]=(W[l])ᵀdZ[l]*g'       dZ=W.T@dZ*relu'(Z)      GradientTape auto
  W[l]=W[l]-α×dW[l]              W -= lr*dW              Adam.apply_gradients
  b[l]=b[l]-α×db[l]              b -= lr*db              Adam.apply_gradients
  ────────────────────────────────────────────────────────────────────
  Lines of code                  ~100 lines              ~20 lines
""")
