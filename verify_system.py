"""
verify_system.py - End-to-end smoke check of AgriDecision Pro components
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd

from fertilizer_engine import calculate_fertilizer_schedule
from rotation_economics import CROP_INFO, next_crops, rotation_sequence, rotation_verdict, estimate_profit
from data_loader import load_crop_data
from train_model import engineer_features

problems = []


def check(name, ok, detail=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        problems.append(name)


bundle_path = os.path.join("models", "crop_model_bundle.joblib")
check("model bundle exists", os.path.exists(bundle_path), "(run: python train_model.py)")
if os.path.exists(bundle_path):
    bundle = joblib.load(bundle_path)
    le, feats = bundle["label_encoder"], bundle["features"]
    check("bundle contents", {"model", "label_encoder", "features"} <= set(bundle),
          f"profile={bundle.get('profile', 'kaggle')}, {len(le.classes_)} crops, {len(feats)} features")
    df = load_crop_data(profile=bundle.get("profile", "kaggle"))
    row = engineer_features(df).drop(columns="label")[feats].iloc[[0]]
    probs = bundle["model"].predict_proba(row)[0]
    top = np.argsort(probs)[::-1][:3]
    print("     first dataset row ->", ", ".join(f"{le.inverse_transform([i])[0]} {probs[i]*100:.1f}%" for i in top),
          f"(label: {df['label'].iloc[0]})")
    check("every crop has a fertilizer profile",
          all(c in __import__('fertilizer_engine').CROP_NUTRIENT_PROFILES for c in le.classes_))
    if "cv_accuracy" in bundle:
        print(f"     stored CV accuracy: {bundle['cv_accuracy']*100:.2f}% ({'group-aware' if bundle.get('cv_grouped') else 'random'} folds)")

plan = calculate_fertilizer_schedule("rice", 90, 42, 43, 6.5, fym_tons_per_ha=2.5)
check("fertilizer engine", plan["bags_50kg"]["Urea"] >= 0 and plan["total_cost_inr"] > 0, f"total {plan['total_cost_inr']:.0f} INR")
check("rotation credit", rotation_verdict("chickpea", "maize")["n_credit"] > 0)
check("perennial excluded from rotation credits", rotation_verdict("chickpea", "mango")["n_credit"] == 0)
sequence = rotation_sequence("maize")
check("rotation sequence has no duplicate crops", len(sequence) == len(set(sequence)) == 3)
rabi_crops = next_crops("maize", season="Rabi")["crops"]
check("rotation respects next planting season", bool(rabi_crops) and all("Rabi" in CROP_INFO[c]["season"] for c in rabi_crops))
check("profit estimate", estimate_profit(plan, 1.0, 2441, 20000, 80)["harvest_q"] > 0)
bench = os.path.join("outputs", "hybrid_models_benchmark.csv")
check("benchmark csv exists", os.path.exists(bench), "(run: python run_hybrid_benchmark.py)")
print("\n" + ("All checks passed." if not problems else f"{len(problems)} check(s) need attention: {problems}"))
sys.exit(1 if problems else 0)
