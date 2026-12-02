"""
train_model.py - Trains CatBoost-SSA (Proposed) and XGBoost-SSA Deployable Models
=================================================================================
Tunes hyperparameters using Sparrow Search Algorithm (SSA) and saves the 
production model bundle for the Streamlit web application.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from models import SwarmObjective, build_model, decode, search_budget, estimate_fit_seconds
from optimizers import ssa
from data_loader import load_crop_data, split_data, PROFILES

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds domain-informed agronomic interaction features."""
    d = df.copy()
    eps = 1e-5
    d['NP_ratio'] = d['N'] / (d['P'] + eps)
    d['NK_ratio'] = d['N'] / (d['K'] + eps)
    d['PK_ratio'] = d['P'] / (d['K'] + eps)
    if 'humidity' in d.columns:  # absent in the Maharashtra dataset
        d['temp_humidity_index'] = d['temperature'] * (d['humidity'] / 100.0)
    d['ph_deviation'] = (d['ph'] - 6.5).abs()
    return d

def main():
    print("=" * 75)
    print(" TRAINING PROPOSED HYBRID MODEL: CATBOOST + SPARROW SEARCH (SSA)")
    print("=" * 75)
    
    df = load_crop_data()
    groups = df.attrs.get("groups")
    profile = df.attrs.get("profile", "kaggle")
    categories = df.attrs.get("categories", {})
    N_JOBS = int(os.environ.get("N_JOBS", -1))  # parallel swarm evaluation (all cores by default)
    POP, ITERS = search_budget("train")
    df_feat = engineer_features(df)
    
    features = [c for c in df_feat.columns if c != 'label']
    X = df_feat[features]
    le = LabelEncoder()
    y = le.fit_transform(df_feat['label'])
    class_names = list(le.classes_)
    n_classes = len(class_names)
    
    print(f"Dataset: {len(X)} samples across {n_classes} crop classes.")
    print(f"Features ({len(features)}): {features}")
    
    # Stratified Train-Validation-Test Split
    X_tr_full, X_te, y_tr_full, y_te, X_tr, X_val, y_tr, y_val = split_data(X, y, groups)
    
    cores = os.cpu_count() or 1
    workers = cores if N_JOBS in (-1, 0) else max(1, min(N_JOBS, cores))
    t_fit = estimate_fit_seconds("CatBoost", X_tr, y_tr, n_classes)
    n_models = POP * (ITERS + 1)
    eta_min = t_fit * n_models / workers / 60
    print(f"\nSearch budget: population {POP} x {ITERS + 1} rounds = {n_models} models "
          f"(speed={os.environ.get('SPEED', 'standard')}). One model takes ~{t_fit:.1f}s; {workers} parallel worker(s).")
    print(f"Estimated time for Phase 1: ~{eta_min:.0f} min. (Faster: set SPEED=quick. Press Ctrl+C to stop.)")
    print("\nPhase 1: Optimizing CatBoost Hyperparameters via Sparrow Search Algorithm (SSA)...")
    t0 = time.time()
    rng = np.random.default_rng(42)
    obj = SwarmObjective("CatBoost", X_tr, y_tr, X_val, y_val, n_classes, seed=42)
    
    best_u, best_loss, _ = ssa(obj, dim=4, pop_size=POP, max_iter=ITERS, rng=rng, n_jobs=N_JOBS)
    best_hp = decode(best_u)
    ssa_time = time.time() - t0
    
    print(f"  [SSA Optimal Parameters Found in {ssa_time:.2f}s]:")
    print(f"  - Learning Rate : {best_hp['learning_rate']:.4f}")
    print(f"  - Tree Depth    : {best_hp['depth']}")
    print(f"  - L2 Leaf Reg   : {best_hp['l2_reg']:.2f}")
    print(f"  - Iterations    : {best_hp['n_estimators']}")
    
    cv_kind = "Stratified GROUP 5-Fold (whole scenarios held out)" if groups is not None else "Stratified 5-Fold"
    print(f"\nPhase 2: Evaluating Tuned Model via {cv_kind} Cross Validation...")
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) if groups is not None else StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_accs, cv_f1s = [], []
    
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y, groups)):
        X_f_tr, y_f_tr = X.iloc[tr_idx], y[tr_idx]
        X_f_val, y_f_val = X.iloc[val_idx], y[val_idx]
        
        m_fold = build_model("CatBoost", best_hp, n_classes, seed=42 + fold)
        m_fold.fit(X_f_tr, y_f_tr)
        preds_val = np.asarray(m_fold.predict(X_f_val)).ravel().astype(int)
        
        acc = accuracy_score(y_f_val, preds_val)
        _, _, f1, _ = precision_recall_fscore_support(y_f_val, preds_val, average="macro", zero_division=0)
        cv_accs.append(acc)
        cv_f1s.append(f1)
        print(f"  Fold {fold + 1}: Accuracy = {acc * 100:.2f}%, Macro-F1 = {f1:.4f}")
        
    mean_acc = np.mean(cv_accs)
    mean_f1 = np.mean(cv_f1s)
    print("-" * 75)
    print(f" CatBoost + SSA Mean 5-Fold CV Accuracy: {mean_acc * 100:.2f}% (+/- {np.std(cv_accs)*100:.2f}%)")
    print(f" CatBoost + SSA Mean 5-Fold CV Macro-F1: {mean_f1:.4f}")
    print("-" * 75)
    
    print("\nPhase 3: Fitting Final Deployable Model on Full Dataset...")
    final_model = build_model("CatBoost", best_hp, n_classes, seed=42)
    final_model.fit(X, y)
    
    # Also fit an XGBoost-SSA alternative for comparison in the dashboard
    print("Fitting XGBoost + SSA alternative model...")
    obj_xgb = SwarmObjective("XGBoost", X_tr, y_tr, X_val, y_val, n_classes, seed=42)
    best_u_xgb, _, _ = ssa(obj_xgb, dim=4, pop_size=max(6, POP - 4), max_iter=max(5, ITERS - 3), rng=rng, n_jobs=N_JOBS)
    best_hp_xgb = decode(best_u_xgb)
    final_xgb = build_model("XGBoost", best_hp_xgb, n_classes, seed=42)
    final_xgb.fit(X, y)
    
    os.makedirs("models", exist_ok=True)
    bundle_path = os.path.join("models", "crop_model_bundle.joblib")
    
    bundle = {
        "model": final_model,
        "model_xgb": final_xgb,
        "best_hp_catboost": best_hp,
        "best_hp_xgboost": best_hp_xgb,
        "label_encoder": le,
        "features": features,
        "class_names": class_names,
        "profile": profile,
        "categories": categories,
        "raw_cols": PROFILES[profile]["raw"],
        "cv_grouped": groups is not None,
        "cv_accuracy": float(mean_acc),
        "cv_macro_f1": float(mean_f1)
    }
    
    joblib.dump(bundle, bundle_path)
    print(f"[SUCCESS] Multi-Model Production Bundle saved to: {bundle_path}")
    print("=" * 75)

if __name__ == "__main__":
    main()
