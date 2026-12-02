"""
run_evaluation.py - Honest evaluation artifacts (confusion matrix, per-crop report, feature importance)
======================================================================================================
Predictions come from GROUP-AWARE 5-FOLD CROSS-VALIDATION with the tuned CatBoost hyper-parameters, so every
prediction is for data the model did not see during fitting (the deployed model is trained on all data and
would score ~100% on its own training set, which says nothing about real accuracy).
Outputs in outputs/: confusion_matrix.png, classification_report.csv, feature_importance.png
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from train_model import engineer_features
from data_loader import load_crop_data
from models import build_model


def main():
    print("Generating out-of-fold evaluation artifacts...")
    os.makedirs("outputs", exist_ok=True)

    bundle = joblib.load(os.path.join("models", "crop_model_bundle.joblib"))
    model, le, features = bundle["model"], bundle["label_encoder"], bundle["features"]
    hp = bundle["best_hp_catboost"]

    df = load_crop_data(profile=bundle.get("profile", "kaggle"))
    groups = df.attrs.get("groups")
    df_feat = engineer_features(df)
    X, y = df_feat[features], le.transform(df_feat["label"])
    n_classes = len(le.classes_)

    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42) if groups is not None \
        else StratifiedKFold(5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=int)
    for k, (tr, te) in enumerate(splitter.split(X, y, groups), 1):
        m = build_model("CatBoost", hp, n_classes, seed=42 + k, threads=2)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = np.asarray(m.predict(X.iloc[te])).ravel().astype(int)
        print(f"  fold {k}/5 done")
    acc = accuracy_score(y, oof)
    kind = "group-aware" if groups is not None else "stratified"
    print(f"Out-of-fold accuracy ({kind} 5-fold): {acc * 100:.2f}%")

    labels = list(range(n_classes))
    cr = classification_report(y, oof, labels=labels, target_names=le.classes_, output_dict=True, zero_division=0)
    pd.DataFrame(cr).transpose().to_csv(os.path.join("outputs", "classification_report.csv"))

    cm = confusion_matrix(y, oof, labels=labels)
    plt.figure(figsize=(14, 12))
    names = [c.capitalize() for c in le.classes_]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=names, yticklabels=names)
    plt.title(f"Confusion Matrix - CatBoost + SSA, out-of-fold ({kind} 5-fold) accuracy {acc * 100:.2f}%", fontsize=14, pad=15)
    plt.xlabel("Predicted Crop", fontsize=12)
    plt.ylabel("Ground Truth Crop", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "confusion_matrix.png"), dpi=300)
    plt.close()

    imp = pd.DataFrame({"Feature": features, "Importance": model.get_feature_importance()}).sort_values("Importance").tail(15)
    plt.figure(figsize=(9, 6))
    plt.barh(imp["Feature"], imp["Importance"], color="#047857")
    plt.title("CatBoost Feature Importance (top 15)", fontsize=13, pad=12)
    plt.xlabel("Relative Importance Score", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "feature_importance.png"), dpi=300)
    plt.close()
    print("Saved outputs/classification_report.csv, confusion_matrix.png, feature_importance.png")


if __name__ == "__main__":
    main()
