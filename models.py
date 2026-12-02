"""
models.py - Hybrid Classifier Builder & Swarm Objective Functions
==================================================================
Builds CatBoost and XGBoost classifiers configured with decoded hyperparameters
from swarm search optimization (learning_rate, depth, l2_reg, n_estimators).
"""

import numpy as np
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

HP_NAMES = ["learning_rate", "depth", "l2_reg", "n_estimators"]
HP_LOWER = np.array([0.02, 3, 1.0, 50], dtype=float)
HP_UPPER = np.array([0.25, 8, 10.0, 400], dtype=float)

def decode(u, lb=HP_LOWER, ub=HP_UPPER):
    """Maps unit-cube [0, 1]^4 into real hyperparameter space."""
    v = lb + np.asarray(u) * (ub - lb)
    return {
        "learning_rate": float(v[0]),
        "depth": int(round(v[1])),
        "l2_reg": float(v[2]),
        "n_estimators": int(round(v[3]))
    }

def build_model(base: str, hp: dict, n_classes: int, seed: int = 42, threads: int = 1):
    """Instantiates CatBoost or XGBoost with tuned hyperparameter dictionary."""
    if base == "CatBoost":
        return CatBoostClassifier(
            learning_rate=hp["learning_rate"],
            depth=hp["depth"],
            l2_leaf_reg=hp["l2_reg"],
            iterations=hp["n_estimators"],
            loss_function="MultiClass" if n_classes > 2 else "Logloss",
            random_seed=seed,
            verbose=0,
            thread_count=threads,
            allow_writing_files=False
        )
    elif base == "XGBoost":
        return XGBClassifier(
            learning_rate=hp["learning_rate"],
            max_depth=hp["depth"],
            reg_lambda=hp["l2_reg"],
            n_estimators=hp["n_estimators"],
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=threads
        )
    else:
        raise ValueError(f"Unknown base model: {base}. Expected 'CatBoost' or 'XGBoost'.")

class SwarmObjective:
    """Callable fitness objective evaluated by swarm optimizers (minimizes validation error)."""
    def __init__(self, base, X_tr, y_tr, X_val, y_val, n_classes, seed=42):
        self.base = base
        self.X_tr, self.y_tr = X_tr, y_tr
        self.X_val, self.y_val = X_val, y_val
        self.n_classes = n_classes
        self.seed = seed

    def __call__(self, u):
        try:
            hp = decode(u)
            m = build_model(self.base, hp, self.n_classes, self.seed, threads=1)
            m.fit(self.X_tr, self.y_tr)
            preds = np.asarray(m.predict(self.X_val)).ravel().astype(int)
            # Fitness: Minimizes Classification Error (1 - Accuracy)
            return 1.0 - accuracy_score(self.y_val, preds)
        except Exception:
            return 1e6

def compute_metrics(y_true, y_pred):
    """Computes Accuracy, Macro Precision, Recall, and F1-score."""
    labels = np.unique(np.r_[y_true, y_pred])
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f}, cm


# Search budgets (population, iterations). Pick with:  PowerShell  $env:SPEED="quick"   |  CMD  set SPEED=quick
# Every iteration trains `population` models, so total models = population x (iterations + 1).
BUDGETS = {
    "train": {"quick": (6, 5), "standard": (12, 10), "full": (20, 20)},
    "bench": {"quick": (6, 5), "standard": (10, 8), "full": (15, 15)},
}


def search_budget(kind: str = "train"):
    """(population, iterations) from SPEED=quick|standard|full (default standard); SSA_POP/SSA_ITER or BENCH_POP/BENCH_ITER override."""
    import os
    speed = os.environ.get("SPEED", "standard").lower()
    pop, it = BUDGETS[kind].get(speed, BUDGETS[kind]["standard"])
    prefix = "SSA" if kind == "train" else "BENCH"
    return int(os.environ.get(f"{prefix}_POP", pop)), int(os.environ.get(f"{prefix}_ITER", it))


def estimate_fit_seconds(base, X, y, n_classes, seed=42):
    """Time one mid-range model fit (single thread) so we can warn before a long search."""
    import time
    hp = decode([0.5] * 4)
    t0 = time.time()
    build_model(base, hp, n_classes, seed, threads=1).fit(X, y)
    return time.time() - t0
