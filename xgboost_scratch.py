import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, log_loss
from sklearn.tree import DecisionTreeRegressor

# ══════════════════════════════════════════════════════════════════════
# XGBOOST FROM SCRATCH
# Sequential boosting — each tree corrects previous trees' errors.
#
# All formulas used:
#
#   INITIAL PREDICTION (classification):
#     ŷ⁰ = log(p / (1-p))   where p = mean(y)
#
#   SIGMOID (convert log-odds to probability):
#     p = 1 / (1 + e⁻ᶻ)
#
#   GRADIENT (first derivative of log loss):
#     gᵢ = pᵢ - yᵢ
#
#   HESSIAN (second derivative of log loss):
#     hᵢ = pᵢ × (1 - pᵢ)
#
#   TREE fits negative gradient / hessian (pseudo-residuals):
#     rᵢ = -gᵢ / hᵢ = (yᵢ - pᵢ) / (pᵢ × (1-pᵢ))
#
#   LEAF WEIGHT (optimal prediction at each leaf):
#     wⱼ* = -Gⱼ / (Hⱼ + λ)
#     where Gⱼ = sum of gradients in leaf j
#           Hⱼ = sum of hessians in leaf j
#           λ  = L2 regularization
#
#   UPDATE (add new tree scaled by learning rate):
#     ŷᵢ = ŷᵢ + η × fₜ(xᵢ)
#
#   EARLY STOPPING:
#     Stop when val_loss hasn't improved for `patience` rounds
#     Keep model from the best round
#
#   LOG LOSS (binary cross entropy):
#     J = -(1/m) Σ [y·log(p) + (1-y)·log(1-p)]
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# STEP 1 — DATASET
# ──────────────────────────────────────────────────────────────────────

np.random.seed(42)

X, y = make_classification(
    n_samples=500,
    n_features=10,
    n_informative=5,
    n_redundant=3,
    n_classes=2,
    random_state=42
)

# Split into train / validation / test
# Train   → model learns on this
# Val     → early stopping monitors this
# Test    → final honest evaluation
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

m  = X_train.shape[0]
nf = X_train.shape[1]

print("── STEP 1: Dataset ──")
print(f"  X_train : {X_train.shape}")
print(f"  X_val   : {X_val.shape}   ← early stopping monitors this")
print(f"  X_test  : {X_test.shape}   ← touched only at the end")
print(f"  Features: {nf}  (5 informative, 3 redundant, 2 noise)\n")


# ──────────────────────────────────────────────────────────────────────
# CORE FUNCTIONS
# ──────────────────────────────────────────────────────────────────────

def sigmoid(z):
    """
    Formula: p = 1 / (1 + e⁻ᶻ)
    Converts log-odds to probability.
    XGBoost works in log-odds space internally.
    """
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def log_loss_score(y_true, y_pred_proba):
    """
    Formula: J = -(1/m) Σ [y·log(p) + (1-y)·log(1-p)]
    Lower = better. Used to monitor training and early stopping.
    """
    eps = 1e-15
    p   = np.clip(y_pred_proba, eps, 1-eps)
    return -np.mean(y_true * np.log(p) + (1-y_true) * np.log(1-p))


def compute_gradients_hessians(y, p):
    """
    First and second derivatives of log loss.

    Gradient  (first derivative):
      gᵢ = pᵢ - yᵢ
      How much the loss increases if we increase ŷᵢ slightly.
      Negative gradient = direction to reduce loss.

    Hessian (second derivative):
      hᵢ = pᵢ × (1 - pᵢ)
      Curvature of the loss surface.
      Used for more precise leaf weight calculation.
    """
    g = p - y              # gradient:  gᵢ = pᵢ - yᵢ
    h = p * (1 - p)        # hessian:   hᵢ = pᵢ(1-pᵢ)
    return g, h


def compute_leaf_weights(tree, X, g, h, lam):
    """
    After tree structure is determined, compute optimal leaf weights.

    Formula: wⱼ* = -Gⱼ / (Hⱼ + λ)
      Gⱼ = sum of gradients for all examples in leaf j
      Hⱼ = sum of hessians  for all examples in leaf j
      λ  = L2 regularization term

    Without regularization (λ=0):
      wⱼ* = -Gⱼ/Hⱼ = -mean(gradient)/mean(hessian)
           ≈ mean(yᵢ - pᵢ) / mean(pᵢ(1-pᵢ))
           ≈ mean residual (corrected for curvature)
    """
    # Get leaf index for each example
    leaf_ids = tree.apply(X)
    unique_leaves = np.unique(leaf_ids)

    leaf_weights = {}
    for leaf in unique_leaves:
        mask = (leaf_ids == leaf)
        G_j  = g[mask].sum()    # sum of gradients in this leaf
        H_j  = h[mask].sum()    # sum of hessians in this leaf

        # Formula: wⱼ* = -Gⱼ / (Hⱼ + λ)
        leaf_weights[leaf] = -G_j / (H_j + lam)

    return leaf_ids, leaf_weights


def predict_with_leaf_weights(leaf_ids, leaf_weights):
    """Apply optimal leaf weights to get tree predictions."""
    return np.array([leaf_weights[lid] for lid in leaf_ids])


# ──────────────────────────────────────────────────────────────────────
# STEP 2 — XGBoost FROM SCRATCH CLASS
# ──────────────────────────────────────────────────────────────────────

class XGBoostScratch:
    """
    XGBoost from scratch for binary classification.

    Algorithm:
      1. Initialize predictions as log-odds of mean
      2. For each round:
         a. Compute gradients gᵢ = pᵢ - yᵢ
         b. Compute hessians  hᵢ = pᵢ(1-pᵢ)
         c. Fit tree to pseudo-residuals rᵢ = -gᵢ/hᵢ
         d. Compute optimal leaf weights wⱼ* = -Gⱼ/(Hⱼ+λ)
         e. Update: ŷᵢ += η × tree_prediction
         f. Check early stopping on validation set
      3. Final prediction via sigmoid of accumulated log-odds
    """

    def __init__(self,
                 n_estimators=100,
                 learning_rate=0.1,
                 max_depth=3,
                 lam=1.0,          # λ: L2 regularization on leaf weights
                 min_child_weight=1,
                 subsample=1.0,
                 early_stopping_rounds=None,
                 verbose=True):

        self.n_estimators         = n_estimators
        self.learning_rate        = learning_rate
        self.max_depth            = max_depth
        self.lam                  = lam
        self.min_child_weight     = min_child_weight
        self.subsample            = subsample
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose              = verbose

        self.trees         = []        # store all built trees
        self.leaf_weights_ = []        # store leaf weights per tree
        self.base_score_   = None      # initial log-odds prediction
        self.best_round_   = None      # best round (early stopping)
        self.train_losses_ = []
        self.val_losses_   = []

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train XGBoost sequentially.

        Requires X_val, y_val for early stopping.
        """
        m = X_train.shape[0]

        # ── STEP 0: Initial prediction ────────────────────────────────
        # Formula: ŷ⁰ = log(p / (1-p))  where p = mean(y)
        # This is the log-odds of the positive class proportion.
        # It minimizes log loss before any tree is built.
        p_mean = np.mean(y_train)
        p_mean = np.clip(p_mean, 1e-15, 1-1e-15)
        self.base_score_ = np.log(p_mean / (1 - p_mean))

        # Current predictions in log-odds space for all examples
        # Shape: (m,)
        F_train = np.full(m, self.base_score_)

        if X_val is not None:
            F_val = np.full(len(y_val), self.base_score_)

        # Early stopping tracking
        best_val_loss    = float('inf')
        rounds_no_improve = 0
        best_trees        = []
        best_leaf_weights = []

        if self.verbose:
            print(f"\n  Training XGBoost from scratch:")
            print(f"  n_estimators={self.n_estimators}, "
                  f"lr={self.learning_rate}, "
                  f"max_depth={self.max_depth}, "
                  f"λ={self.lam}")
            if self.early_stopping_rounds:
                print(f"  early_stopping_rounds={self.early_stopping_rounds}")
            print(f"\n  {'Round':<8} {'Train Loss':>12} {'Val Loss':>12} "
                  f"{'Best':>6}")
            print(f"  {'-'*42}")

        for t in range(self.n_estimators):

            # ── STEP 1: Convert log-odds to probabilities ─────────────
            # Formula: pᵢ = sigmoid(F_train[i])
            p_train = sigmoid(F_train)

            # ── STEP 2: Compute gradients and hessians ────────────────
            # gᵢ = pᵢ - yᵢ  (gradient of log loss)
            # hᵢ = pᵢ(1-pᵢ) (hessian of log loss)
            g, h = compute_gradients_hessians(y_train, p_train)

            # ── STEP 3: Subsample rows (optional, like RF's bagging) ──
            if self.subsample < 1.0:
                n_sample = int(m * self.subsample)
                idx      = np.random.choice(m, n_sample, replace=False)
            else:
                idx = np.arange(m)

            X_sub, g_sub, h_sub = X_train[idx], g[idx], h[idx]

            # ── STEP 4: Compute pseudo-residuals ──────────────────────
            # rᵢ = -gᵢ / hᵢ  (what the tree should predict)
            # This is the negative gradient scaled by hessian.
            # For log loss:
            #   rᵢ = -(pᵢ-yᵢ) / (pᵢ(1-pᵢ)) = (yᵢ-pᵢ) / (pᵢ(1-pᵢ))
            pseudo_residuals = -g_sub / (h_sub + 1e-8)

            # ── STEP 5: Fit a shallow tree to pseudo-residuals ────────
            # Tree structure is learned on pseudo-residuals.
            # Then leaf weights are recomputed using gradient/hessian.
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_child_weight
            )
            tree.fit(X_sub, pseudo_residuals)

            # ── STEP 6: Compute optimal leaf weights ──────────────────
            # Formula: wⱼ* = -Gⱼ / (Hⱼ + λ)
            # This is XGBoost's key improvement — optimal leaf values
            # using both gradient AND hessian.
            leaf_ids_train, lw = compute_leaf_weights(
                tree, X_train, g, h, self.lam
            )
            tree_pred_train = predict_with_leaf_weights(leaf_ids_train, lw)

            # ── STEP 7: Update predictions ────────────────────────────
            # Formula: ŷᵢ = ŷᵢ + η × fₜ(xᵢ)
            # Scale by learning rate η before adding.
            F_train += self.learning_rate * tree_pred_train

            self.trees.append(tree)
            self.leaf_weights_.append(lw)

            # ── STEP 8: Compute losses for monitoring ─────────────────
            train_loss = log_loss_score(y_train, sigmoid(F_train))
            self.train_losses_.append(train_loss)

            # ── STEP 9: Early stopping check ──────────────────────────
            # Monitor validation loss.
            # Stop if no improvement for `early_stopping_rounds` rounds.
            # Keep the best model from the best round.
            val_loss = None
            is_best  = False

            if X_val is not None:
                F_val    = self._predict_log_odds(X_val,
                                                   n_trees=t+1)
                val_loss = log_loss_score(y_val, sigmoid(F_val))
                self.val_losses_.append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss     = val_loss
                    rounds_no_improve = 0
                    best_trees        = self.trees.copy()
                    best_leaf_weights = self.leaf_weights_.copy()
                    self.best_round_  = t + 1
                    is_best           = True
                else:
                    rounds_no_improve += 1

            if self.verbose and (t % 10 == 0 or t < 5):
                val_str  = f"{val_loss:>12.6f}" if val_loss else "        N/A"
                best_str = " ←" if is_best else ""
                print(f"  {t+1:<8} {train_loss:>12.6f} {val_str}{best_str}")

            # ── Early stop condition ───────────────────────────────────
            if (self.early_stopping_rounds and
                    rounds_no_improve >= self.early_stopping_rounds):
                if self.verbose:
                    print(f"\n  Early stopping at round {t+1}.")
                    print(f"  Best round: {self.best_round_}  "
                          f"(val_loss={best_val_loss:.6f})")
                # Restore best model
                self.trees         = best_trees
                self.leaf_weights_ = best_leaf_weights
                break

        if self.verbose and not self.early_stopping_rounds:
            print(f"\n  Training complete. {len(self.trees)} trees built.")

        return self

    def _predict_log_odds(self, X, n_trees=None):
        """Internal: returns raw log-odds predictions."""
        n_trees  = n_trees or len(self.trees)
        F        = np.full(X.shape[0], self.base_score_)

        for t in range(min(n_trees, len(self.trees))):
            tree = self.trees[t]
            lw   = self.leaf_weights_[t]
            lids = tree.apply(X)
            # Handle unseen leaf nodes gracefully
            pred = np.array([lw.get(lid, 0.0) for lid in lids])
            F   += self.learning_rate * pred

        return F

    def predict_proba(self, X):
        """
        Final prediction pipeline:
          log-odds → sigmoid → probability
        """
        F = self._predict_log_odds(X)
        p = sigmoid(F)
        return np.column_stack([1-p, p])   # shape (n, 2)

    def predict(self, X, threshold=0.5):
        """Predict class labels using threshold."""
        p = self.predict_proba(X)[:, 1]
        return (p >= threshold).astype(int)


# ──────────────────────────────────────────────────────────────────────
# STEP 3 — TRAIN WITH EARLY STOPPING
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 2: XGBoost from scratch — with early stopping ──")

xgb_scratch = XGBoostScratch(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=3,
    lam=1.0,
    subsample=0.8,
    early_stopping_rounds=20,   # stop if no improvement for 20 rounds
    verbose=True
)

xgb_scratch.fit(X_train, y_train, X_val, y_val)

scratch_preds = xgb_scratch.predict(X_test)
scratch_acc   = accuracy_score(y_test, scratch_preds)
scratch_proba = xgb_scratch.predict_proba(X_test)[:, 1]
scratch_loss  = log_loss_score(y_test, scratch_proba)

print(f"\n── STEP 3: From scratch results ──")
print(f"  Best round    : {xgb_scratch.best_round_}")
print(f"  Test accuracy : {scratch_acc:.4f} ({scratch_acc:.1%})")
print(f"  Test log loss : {scratch_loss:.4f}")


# ──────────────────────────────────────────────────────────────────────
# STEP 4 — HYPERPARAMETER TUNING FROM SCRATCH
# Manual grid search using validation loss.
# ──────────────────────────────────────────────────────────────────────

print("\n── STEP 4: Hyperparameter tuning from scratch ──\n")

param_grid_scratch = [
    {'lr': 0.05, 'depth': 3, 'lam': 1.0},
    {'lr': 0.1,  'depth': 3, 'lam': 1.0},
    {'lr': 0.1,  'depth': 4, 'lam': 1.0},
    {'lr': 0.1,  'depth': 3, 'lam': 2.0},
    {'lr': 0.05, 'depth': 4, 'lam': 0.5},
]

print(f"  {'lr':<8} {'depth':<8} {'lam':<8} {'Val Loss':>10} "
      f"{'Best Round':>12}")
print(f"  {'-'*50}")

best_params_scratch = None
best_val_loss_scratch = float('inf')

for params in param_grid_scratch:
    xgb = XGBoostScratch(
        n_estimators=200,
        learning_rate=params['lr'],
        max_depth=params['depth'],
        lam=params['lam'],
        subsample=0.8,
        early_stopping_rounds=15,
        verbose=False
    )
    xgb.fit(X_train, y_train, X_val, y_val)

    val_proba = xgb.predict_proba(X_val)[:, 1]
    val_loss  = log_loss_score(y_val, val_proba)

    marker = ""
    if val_loss < best_val_loss_scratch:
        best_val_loss_scratch = val_loss
        best_params_scratch   = params
        marker = " ← best"

    print(f"  {params['lr']:<8} {params['depth']:<8} {params['lam']:<8} "
          f"{val_loss:>10.6f} {xgb.best_round_:>10}{marker}")

print(f"\n  Best params: lr={best_params_scratch['lr']}, "
      f"depth={best_params_scratch['depth']}, "
      f"lam={best_params_scratch['lam']}")


# ──────────────────────────────────────────────────────────────────────
# STEP 5 — FINAL MODEL FROM SCRATCH WITH BEST PARAMS
# ──────────────────────────────────────────────────────────────────────

print(f"\n── STEP 5: Final model from scratch (best params) ──")

xgb_final_scratch = XGBoostScratch(
    n_estimators=300,
    learning_rate=best_params_scratch['lr'],
    max_depth=best_params_scratch['depth'],
    lam=best_params_scratch['lam'],
    subsample=0.8,
    early_stopping_rounds=20,
    verbose=False
)
xgb_final_scratch.fit(X_train, y_train, X_val, y_val)

final_scratch_preds = xgb_final_scratch.predict(X_test)
final_scratch_acc   = accuracy_score(y_test, final_scratch_preds)
print(f"  Best round    : {xgb_final_scratch.best_round_}")
print(f"  Test accuracy : {final_scratch_acc:.4f} ({final_scratch_acc:.1%})")
