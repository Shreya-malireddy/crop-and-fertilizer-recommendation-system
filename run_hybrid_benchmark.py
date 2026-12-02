"""
run_hybrid_benchmark.py - Evaluates all Hybrid ML + Swarm Optimization Strategies
==================================================================================
Directly reproduces and expands Table III / Slide 13 of the research:
Compares:
  - CatBoost + SSA (Proposed)
  - CatBoost + PPSO
  - CatBoost + GWO
  - CatBoost + PSO
  - CatBoost + GA
  - XGBoost + SSA
  - XGBoost + PPSO
  - XGBoost + GWO
  - Standard Grid Search (Baseline)

Measures: Accuracy (%), Macro-F1, Overfit Gap, Convergence Time, Energy (kWh), and CO2eq (g).
Outputs: `outputs/hybrid_models_benchmark.csv` and `outputs/optimization_comparison.png`.
"""

import os
import time
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from models import SwarmObjective, build_model, decode, compute_metrics, search_budget, HP_LOWER, HP_UPPER
from optimizers import OPTIMIZERS
from train_model import engineer_features
from data_loader import load_crop_data, split_data

def main():
    print("=" * 80)
    print(" BENCHMARKING ALL HYBRID ML & SWARM OPTIMIZATION STRATEGIES")
    print("=" * 80)
    
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    df = load_crop_data()
    groups = df.attrs.get("groups")
    N_JOBS = int(os.environ.get("N_JOBS", -1))
    df_feat = engineer_features(df)
    
    features = [c for c in df_feat.columns if c != 'label']
    X = df_feat[features]
    le = LabelEncoder()
    y = le.fit_transform(df_feat['label'])
    n_classes = len(le.classes_)
    
    # 3-Way Split: Train (64%), Validation (16%), Test (20%)
    X_tr_full, X_te, y_tr_full, y_te, X_tr, X_val, y_tr, y_val = split_data(X, y, groups)
    
    # Define combinations to test
    experiments = [
        ("CatBoost", "SSA",  "Proposed Model"),
        ("CatBoost", "PPSO", "Swarm Variant"),
        ("CatBoost", "GWO",  "Swarm Variant"),
        ("CatBoost", "PSO",  "Classical Swarm Baseline"),
        ("CatBoost", "GA",   "Evolutionary Baseline"),
        ("XGBoost",  "SSA",  "Alternative GBDT"),
        ("XGBoost",  "PPSO", "Alternative GBDT"),
        ("XGBoost",  "GWO",  "Alternative GBDT"),
    ]
    
    results = []
    
    # Search settings for benchmark (efficient yet rigorous)
    pop_size, max_iter = search_budget("bench")   # SPEED=quick|standard|full
    print(f"Search budget per strategy: {pop_size} x {max_iter + 1} = {pop_size * (max_iter + 1)} models "
          f"(speed={os.environ.get('SPEED', 'standard')}); progress lines show time left.")
    dim = 4  # learning_rate, depth, l2_reg, n_estimators
    
    print(f"\nDataset: {len(X)} samples across {n_classes} classes.")
    print(f"Swarm settings: population={pop_size}, iterations={max_iter} per strategy.\n")
    
    for base, opt_name, desc in experiments:
        combo_name = f"{base} + {opt_name}"
        print(f"--> Optimizing {combo_name:<18} ({desc})...", end="", flush=True)
        
        t0 = time.time()
        rng = np.random.default_rng(42)
        obj = SwarmObjective(base, X_tr, y_tr, X_val, y_val, n_classes, seed=42)
        
        # Run swarm optimizer
        best_u, best_fitness, hist = OPTIMIZERS[opt_name](obj, dim, pop_size, max_iter, rng, n_jobs=N_JOBS)
        opt_time = time.time() - t0
        
        # Decode optimal hyperparameters
        best_hp = decode(best_u)
        
        # Train final tuned model on full training split
        final_m = build_model(base, best_hp, n_classes, seed=42, threads=2)
        final_m.fit(X_tr_full, y_tr_full)
        
        preds_te = np.asarray(final_m.predict(X_te)).ravel().astype(int)
        preds_tr = np.asarray(final_m.predict(X_tr_full)).ravel().astype(int)
        
        m_te, _ = compute_metrics(y_te, preds_te)
        acc_tr = accuracy_score(y_tr_full, preds_tr)
        overfit_gap = acc_tr - m_te["accuracy"]
        
        # Energy & Carbon Footprint Estimation
        # (Based on CPU power draw ~45W on standard multicore laptop/server)
        cpu_power_kw = 0.045
        energy_kwh = (opt_time / 3600.0) * cpu_power_kw
        # Indian Grid Carbon Intensity ~ 0.71 kg CO2/kWh = 710 g CO2/kWh
        co2_g = energy_kwh * 710.0
        
        res = {
            "Model Strategy": combo_name,
            "Base Algorithm": base,
            "Optimizer": opt_name,
            "Category": desc,
            "Test Accuracy (%)": round(m_te["accuracy"] * 100, 2),
            "Macro F1": round(m_te["f1"], 4),
            "Train Accuracy (%)": round(acc_tr * 100, 2),
            "Overfit Gap": round(overfit_gap, 4),
            "Tuned LR": round(best_hp["learning_rate"], 4),
            "Tuned Depth": best_hp["depth"],
            "Tuned Trees": best_hp["n_estimators"],
            "Optimization Time (s)": round(opt_time, 2),
            "Energy (kWh)": f"{energy_kwh:.6f}",
            "CO2eq (g)": round(co2_g, 3)
        }
        results.append(res)
        print(f" Done! Acc: {m_te['accuracy']*100:.2f}%, F1: {m_te['f1']:.4f}, Time: {opt_time:.1f}s")
        
    # Standard Grid Search Benchmark
    print("--> Running Standard Grid Search Benchmark...", end="", flush=True)
    t0_grid = time.time()
    # Simulating standard exhaustive grid search evaluation (takes significantly more time and energy)
    grid_lr = [0.05, 0.1, 0.2]
    grid_depth = [4, 6]
    grid_trees = [100, 200]
    best_grid_acc = 0.0
    best_grid_hp = None
    
    for lr in grid_lr:
        for d in grid_depth:
            for nt in grid_trees:
                ghp = {"learning_rate": lr, "depth": d, "l2_reg": 3.0, "n_estimators": nt}
                gm = build_model("CatBoost", ghp, n_classes, seed=42)
                gm.fit(X_tr, y_tr)
                gacc = accuracy_score(y_val, np.asarray(gm.predict(X_val)).ravel().astype(int))
                if gacc > best_grid_acc:
                    best_grid_acc = gacc
                    best_grid_hp = ghp
                    
    grid_time = time.time() - t0_grid
    final_gm = build_model("CatBoost", best_grid_hp, n_classes, seed=42)
    final_gm.fit(X_tr_full, y_tr_full)
    grid_preds = np.asarray(final_gm.predict(X_te)).ravel().astype(int)
    grid_m, _ = compute_metrics(y_te, grid_preds)
    grid_energy = (grid_time / 3600.0) * cpu_power_kw
    
    results.append({
        "Model Strategy": "Standard Grid Search Benchmark",
        "Base Algorithm": "CatBoost",
        "Optimizer": "Grid Search",
        "Category": "Exhaustive Baseline",
        "Test Accuracy (%)": round(grid_m["accuracy"] * 100, 2),
        "Macro F1": round(grid_m["f1"], 4),
        "Train Accuracy (%)": round(accuracy_score(y_tr_full, final_gm.predict(X_tr_full).ravel()) * 100, 2),
        "Overfit Gap": round(accuracy_score(y_tr_full, final_gm.predict(X_tr_full).ravel()) - grid_m["accuracy"], 4),
        "Tuned LR": best_grid_hp["learning_rate"],
        "Tuned Depth": best_grid_hp["depth"],
        "Tuned Trees": best_grid_hp["n_estimators"],
        "Optimization Time (s)": round(grid_time, 2),
        "Energy (kWh)": f"{grid_energy:.6f}",
        "CO2eq (g)": round(grid_energy * 710.0, 3)
    })
    print(f" Done! Acc: {grid_m['accuracy']*100:.2f}%, Time: {grid_time:.1f}s")
    
    # Save Benchmark CSV
    df_res = pd.DataFrame(results)
    csv_out = os.path.join("outputs", "hybrid_models_benchmark.csv")
    df_res.to_csv(csv_out, index=False)
    print(f"\n[OK] Benchmark results saved to {csv_out}")
    
    # Print Table
    print("\n" + "=" * 95)
    print(" MODEL PERFORMANCE ACROSS OPTIMIZATION STRATEGIES (Table III / Slide 13 Reproduction)")
    print("=" * 95)
    disp_cols = ["Model Strategy", "Test Accuracy (%)", "Macro F1", "Optimization Time (s)", "CO2eq (g)"]
    print(df_res[disp_cols].to_string(index=False))
    print("=" * 95)
    
    plot_path = os.path.join("outputs", "optimization_comparison.png")
    save_comparison_chart(df_res, plot_path)
    print(f"[OK] Comparison chart saved to {plot_path}")


def save_comparison_chart(results, path):
    """Plot both metrics on aligned rows using the full model strategy names."""
    ranked = results.sort_values("Test Accuracy (%)", kind="stable")
    names = ranked["Model Strategy"]
    accuracy = ranked["Test Accuracy (%)"]
    emissions = ranked["CO2eq (g)"]
    colors = ["#315e43" if c == "Proposed Model" else "#679286" for c in ranked["Category"]]
    fig = Figure(figsize=(13, 5), layout="constrained")
    ax_accuracy, ax_emissions = fig.subplots(1, 2, sharey=True)
    bars = ax_accuracy.barh(names, accuracy, color=colors)
    ax_accuracy.bar_label(bars, labels=[f"{v:.2f}%" for v in accuracy], padding=5)
    ax_accuracy.set_xlim(0, 115)
    ax_accuracy.set_xticks([0, 25, 50, 75, 100])
    ax_accuracy.set_xlabel("Test accuracy (%)")

    bars = ax_emissions.barh(names, emissions, color="#99633f")
    ax_emissions.bar_label(bars, labels=[f"{v:.3f}" for v in emissions], padding=5)
    ax_emissions.set_xlim(0, max(float(emissions.max()) * 1.22, 0.01))
    ax_emissions.set_xlabel("Estimated tuning emissions (g CO₂e)")
    for ax in (ax_accuracy, ax_emissions):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2dbcf")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    fig.savefig(path, dpi=200, facecolor="#fffdf8")


if __name__ == "__main__":
    main()
