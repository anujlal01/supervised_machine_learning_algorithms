# ML Learning Journey — From Scratch Implementations

Complete implementations of supervised machine learning algorithms built from scratch using NumPy, alongside sklearn equivalents — all using Coursera notation with verbose comments explaining every formula and step.

---

## What Is This?

Every algorithm is implemented twice:

- **From scratch** — pure NumPy, every line commented with the formula it implements, every assumption and tradeoff explained
- **sklearn** — production-ready version showing how the scratch code maps to library calls

The goal is to understand what libraries do internally, not just how to call them.

---

## Algorithms Covered

| Algorithm | From Scratch | sklearn | Notes |
|---|---|---|---|
| Linear Regression | `linear_regression.py` | `linear_regression_complete.py` | Gradient descent, normal equation, R² |
| Logistic Regression | `logistic_regression.py` | `logistic_regression_sklearn.py` | Sigmoid, binary cross-entropy, decision boundary |
| Neural Network | `neural_network.py` + `neural_network_walkthrough.py` | `neural_network_tensorflow.py` | Forward/backprop, Coursera notation |
| Decision Tree | `decision_tree_scratch.py` | `decision_tree_sklearn.py` | Entropy, Gini, information gain, continuous features |
| Decision Tree CV | — | `decision_tree_cv.py` | Cross-validation, max_depth tuning, GridSearchCV |
| Random Forest | `random_forest_scratch.py` | `random_forest_sklearn.py` | Bagging, random features, OOB score |
| XGBoost | `xgboost_scratch.py` | `xgboost_sklearn.py` | Boosting, gradients/hessians, early stopping |

---

## Repository Structure

```
├── linear_regression.py              # gradient descent from scratch
├── linear_regression_complete.py     # sklearn + all evaluation metrics
│
├── logistic_regression.py            # sigmoid, cross-entropy from scratch
├── logistic_regression_sklearn.py    # sklearn version
│
├── neural_network_walkthrough.py     # step-by-step forward+backprop with exact numbers
├── neural_network.py                 # full NN from scratch
├── neural_network_tensorflow.py      # same network in TensorFlow
│
├── decision_tree_scratch.py          # entropy, Gini, continuous feature splits
├── decision_tree_sklearn.py          # sklearn with elbow + silhouette
├── decision_tree_cv.py               # cross-validation to tune max_depth
│
├── random_forest_scratch.py          # bootstrap, random features from scratch
├── random_forest_sklearn.py          # sklearn with feature importance
├── random_forest.py                  # both implementations side by side
│
├── xgboost_scratch.py                # gradient boosting from scratch
└── xgboost_sklearn.py                # xgboost library + early stopping + tuning
```

---

## Notation Convention

All implementations follow **Coursera notation** (Andrew Ng's Deep Learning Specialisation):

```
X     shape: (n_features, m)      features as rows, examples as columns
W[l]  shape: (n[l], n[l-1])      weight matrix for layer l
b[l]  shape: (n[l], 1)           bias vector for layer l
Z[l]  = W[l] A[l-1] + b[l]      linear step
A[l]  = g[l](Z[l])              activation step
```

Note: TensorFlow uses transposed convention `(m, n_features)` — this is documented in the TensorFlow file.

---

## Key Files Explained

### neural_network_walkthrough.py

The most detailed file in the repo. Traces a 2-input → 2-hidden → 1-output network with exact numbers through every step:

```
Input: x1=2.0, x2=3.0 → True label: y=1

Forward pass:
  Z[1] = W[1] A[0] + b[1] = [[1.7], [0.5]]
  A[1] = ReLU(Z[1])        = [[1.7], [0.5]]
  Z[2] = W[2] A[1] + b[2] = [[1.03]]
  A[2] = sigmoid(Z[2])     = [[0.7369]]   ← ŷ

Cost:  J = -log(0.7369) = 0.3053

Backward pass:
  dZ[2] = A[2] - Y            = -0.2631
  dW[2] = (1/m) dZ[2] (A[1])ᵀ
  dZ[1] = (W[2])ᵀ dZ[2] * ReLU'(Z[1])
  dW[1] = (1/m) dZ[1] (A[0])ᵀ

Update: ŷ improves 0.7369 → 0.7925 after one step
```

### decision_tree_scratch.py

Shows how continuous features are handled in decision trees:

```
Weight: 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 110, 120 kg

For each midpoint threshold:
  Try weight > 67.5 → compute Gini split → record IG
  Try weight > 72.5 → compute Gini split → record IG  ← winner
  Try weight > 77.5 → compute Gini split → record IG
  ...

Best split = threshold with highest information gain
```

### xgboost_scratch.py

Implements full gradient boosting from scratch including:
- Log-odds initialisation (`base_score = log(p / (1-p))`)
- Gradient: `gᵢ = pᵢ - yᵢ`
- Hessian: `hᵢ = pᵢ × (1 - pᵢ)`
- Optimal leaf weights: `wⱼ* = -Gⱼ / (Hⱼ + λ)`
- Early stopping on validation log loss

---

## Formulas Used (Coursera Notation)

### Linear Regression
```
ŷ = W·X + b
J = (1/2m) Σ(ŷ - y)²
∂J/∂W = (1/m) X(ŷ - y)ᵀ
W = W - α × ∂J/∂W
```

### Logistic Regression
```
ŷ = sigmoid(W·X + b) = 1 / (1 + e^-(W·X + b))
J = -(1/m) Σ[y·log(ŷ) + (1-y)·log(1-ŷ)]
```

### Neural Network — Forward
```
Z[l] = W[l] A[l-1] + b[l]
A[l] = g[l](Z[l])          g[l] = ReLU or sigmoid
```

### Neural Network — Backward
```
dZ[L] = A[L] - Y
dW[l] = (1/m) dZ[l] (A[l-1])ᵀ
db[l] = (1/m) Σ dZ[l]
dZ[l-1] = (W[l])ᵀ dZ[l] * g'[l-1](Z[l-1])
```

### Decision Tree — Splits
```
H(p₁) = -p₁log₂p₁ - (1-p₁)log₂(1-p₁)           ← entropy
G(p₁) = 2 × p₁ × (1-p₁)                          ← Gini
IG = H(parent) - [(n_left/n)×H(left) + (n_right/n)×H(right)]
```

### XGBoost — Leaf Weights
```
gᵢ = pᵢ - yᵢ                                      ← gradient
hᵢ = pᵢ × (1 - pᵢ)                               ← hessian
wⱼ* = -Gⱼ / (Hⱼ + λ)                             ← optimal leaf weight
ŷ += η × fₜ(x)                                    ← update
```

---

## Quickstart

```bash
# No special setup — just NumPy, sklearn, TensorFlow (for neural_network_tensorflow.py)
pip install numpy scikit-learn tensorflow xgboost

# Run any file directly
python neural_network_walkthrough.py    # most detailed — start here
python decision_tree_scratch.py         # decision trees with real numbers
python xgboost_scratch.py              # full boosting from scratch
python neural_network_tensorflow.py    # same network in TensorFlow
```

---

## Learning Path

Recommended order if starting from scratch:

```
1. linear_regression.py           → gradient descent fundamentals
2. logistic_regression.py         → classification, sigmoid, cross-entropy
3. neural_network_walkthrough.py  → forward/backprop step by step
4. neural_network_tensorflow.py   → same thing in TensorFlow
5. decision_tree_scratch.py       → tree splits, entropy, Gini
6. decision_tree_cv.py            → cross-validation, hyperparameter tuning
7. random_forest_scratch.py       → ensemble, bootstrap, feature randomness
8. xgboost_scratch.py             → boosting, gradients, early stopping
```

---

## What Makes This Different

Most tutorials show you how to call `model.fit()`. These files show you:

- **Every formula** — written as a comment before the code that implements it
- **Every shape** — array shapes annotated at every step
- **Every assumption** — what the algorithm assumes and when it breaks
- **Exact matching numbers** — scratch and library implementations produce identical results
- **Coursera notation** — consistent with Andrew Ng's conventions throughout

---

## Requirements

```
Python    3.11+
numpy     1.26.3
scikit-learn 1.4.0
tensorflow   2.x     (neural_network_tensorflow.py only)
xgboost      2.0+    (xgboost_sklearn.py only)
```

Install: `pip install numpy scikit-learn tensorflow xgboost`

---

## Related Projects

- **Customer Segmentation** — unsupervised learning capstone: K-Means, DBSCAN, Hierarchical clustering
- **Churn Prediction** — supervised learning capstone: Logistic Regression, Random Forest, XGBoost on Telco data

---

## License

MIT
