"""
data_loader.py - Dataset detection, loading, encoding and leak-resistant splitting
=================================================================================
Two dataset "profiles" are supported; the first one found in data/ is used:

  kaggle : crop_recommendation.csv      (N,P,K,temperature,humidity,ph,rainfall,label) - 22 crops
  mh     : Crop_and_fertilizer_dataset.csv  (Maharashtra: district, soil colour, N,P,K,pH,rainfall,
           temperature, crop, fertilizer) - 16 crops

Both are returned as ONE fully numeric DataFrame (+ "label") so training code is identical.
For the Maharashtra data, district and soil colour are one-hot encoded, and rows are grouped into
"scenarios" (district, soil, crop, rainfall, temperature): the file contains long sweeps of
near-identical rows, so a plain random split leaks and inflates accuracy. Splits keep each scenario
entirely in train OR test.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
KAGGLE_REQUIRED = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]

PROFILES = {
    "kaggle": dict(title="22-crop national dataset", raw=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"], categorical=[]),
    "mh": dict(title="Maharashtra 16-crop regional dataset", raw=["N", "P", "K", "temperature", "ph", "rainfall"],
               categorical=["district", "soil_color"]),
}
MH_RENAME = {"Nitrogen": "N", "Phosphorus": "P", "Potassium": "K", "pH": "ph", "Rainfall": "rainfall",
             "Temperature": "temperature", "District_Name": "district", "Soil_color": "soil_color", "Crop": "label"}
# Local crop names -> names used by the fertilizer engine / rotation / economics modules
MH_ALIASES = {"tur": "pigeonpeas", "moong": "mungbean", "urad": "blackgram", "gram": "chickpea", "masoor": "lentil"}
SCENARIO_KEYS = ["district", "soil_color", "label", "rainfall", "temperature"]

HELP = f"""
No crop training data found. Put ONE of these in:
    {DATA_DIR}
  - Crop_and_fertilizer_dataset.csv   (Maharashtra regional dataset)
  - crop_recommendation.csv           (22-crop dataset; first row N,P,K,temperature,humidity,ph,rainfall,label)
"""


def _header(path):
    try:
        return {str(c).strip().lower() for c in pd.read_csv(path, nrows=0).columns}
    except Exception:
        return set()


def _find_by_header(data_dir, needed):
    """First CSV in data_dir whose column names include `needed` (file names do not matter)."""
    if not os.path.isdir(data_dir):
        return None
    for name in sorted(os.listdir(data_dir)):
        if name.lower().endswith(".csv"):
            path = os.path.join(data_dir, name)
            if needed <= _header(path):
                return path
    return None


def find_crop_csv(data_dir: str = DATA_DIR):
    """22-crop file (columns N,P,K,temperature,humidity,ph,rainfall,label), whatever it is called, or None."""
    return _find_by_header(data_dir, {c.lower() for c in KAGGLE_REQUIRED})


def find_mh_csv(data_dir: str = DATA_DIR):
    """Maharashtra file (columns District_Name, Soil_color, Nitrogen, ..., Crop), whatever it is called, or None."""
    return _find_by_header(data_dir, {c.lower() for c in MH_RENAME})


def detect_profile(data_dir: str = DATA_DIR):
    """Dataset to train on. If both files exist the 22-crop one wins unless DATASET=mh (or kaggle) is set."""
    forced = os.environ.get("DATASET", "").strip().lower()
    if forced in PROFILES:
        return forced
    if find_crop_csv(data_dir):
        return "kaggle"
    if find_mh_csv(data_dir):
        return "mh"
    return None


def onehot_name(col: str, value: str) -> str:
    return f"{col}_{str(value).strip().replace(' ', '_')}"


def load_raw(profile: str = None, data_dir: str = DATA_DIR):
    """Standardised raw table (categoricals still as text) and the profile used."""
    profile = profile or detect_profile(data_dir)
    if profile is None:
        raise FileNotFoundError(HELP)
    if profile == "kaggle":
        path = find_crop_csv(data_dir)
        if path is None:
            raise FileNotFoundError(f"The 22-crop dataset required for this profile is missing from {data_dir}.")
        df = pd.read_csv(path)
        canon = {c.lower(): c for c in KAGGLE_REQUIRED}
        df.columns = [canon.get(str(c).strip().lower(), str(c).strip()) for c in df.columns]
        missing = [c for c in KAGGLE_REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"{os.path.basename(path)} is missing columns {missing}. Found: {list(df.columns)}")
        df = df[KAGGLE_REQUIRED].dropna().copy()
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        return df.reset_index(drop=True), profile
    path = find_mh_csv(data_dir)
    if path is None:
        raise FileNotFoundError(f"The Maharashtra dataset required for this profile is missing from {data_dir}.")
    df = pd.read_csv(path)
    canon = {c.lower(): c for c in MH_RENAME}
    df.columns = [canon.get(str(c).strip().lower(), str(c).strip()) for c in df.columns]
    missing = [c for c in MH_RENAME if c not in df.columns]
    if missing:
        raise ValueError(f"{os.path.basename(path)} is missing columns {missing}. Found: {list(df.columns)}")
    df = df.dropna(subset=list(MH_RENAME)).rename(columns=MH_RENAME)
    df["district"] = df["district"].astype(str).str.strip().str.title()
    df["soil_color"] = df["soil_color"].astype(str).str.strip().str.title()
    df["label"] = df["label"].astype(str).str.strip().str.lower().map(lambda c: MH_ALIASES.get(c, c))
    keep = PROFILES["mh"]["raw"] + PROFILES["mh"]["categorical"] + ["label"]
    return df[keep].dropna().reset_index(drop=True), profile


def get_categories(raw: pd.DataFrame, profile: str) -> dict:
    return {c: sorted(raw[c].unique().tolist()) for c in PROFILES[profile]["categorical"]}


def encode(raw: pd.DataFrame, categories: dict) -> pd.DataFrame:
    """One-hot encode categorical columns using a fixed category list (same at train and inference)."""
    d = raw.copy()
    for col, values in categories.items():
        for v in values:
            d[onehot_name(col, v)] = (d[col] == v).astype(int)
        d = d.drop(columns=[col])
    return d


def raw_ranges(profile: str = None, data_dir: str = DATA_DIR):
    """Min/max of each raw numeric input in the training data, or None if no data."""
    try:
        raw, profile = load_raw(profile, data_dir)
    except Exception:
        return None
    return {c: (float(raw[c].min()), float(raw[c].max())) for c in PROFILES[profile]["raw"]}


def load_crop_data(data_dir: str = DATA_DIR, profile: str = None) -> pd.DataFrame:
    """Numeric feature table + 'label'. df.attrs carries profile, categories and scenario groups."""
    raw, profile = load_raw(profile, data_dir)
    cats = get_categories(raw, profile)
    df = encode(raw, cats)
    df.attrs["profile"], df.attrs["categories"] = profile, cats
    if profile == "mh":
        df.attrs["groups"] = raw.groupby(SCENARIO_KEYS).ngroup().to_numpy()
    print(f"[data] {PROFILES[profile]['title']}: {len(df)} rows, {df['label'].nunique()} crops"
          + (f", {len(set(df.attrs['groups']))} scenario groups (group-aware splits)" if "groups" in df.attrs else ""))
    return df


def split_data(X: pd.DataFrame, y: np.ndarray, groups=None, seed: int = 42):
    """
    Train(64%) / validation(16%) / test(20%). With groups, whole scenarios stay on one side
    (stratified by crop). Retries seeds until every crop is present in both train sets,
    which XGBoost requires. Returns X_tr_full, X_te, y_tr_full, y_te, X_tr, X_val, y_tr, y_val.
    """
    classes = np.unique(y)
    if groups is None:
        a = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
        X_tr_full, X_te, y_tr_full, y_te = a
        b = train_test_split(X_tr_full, y_tr_full, test_size=0.20, stratify=y_tr_full, random_state=seed)
        return (X_tr_full, X_te, y_tr_full, y_te, *b)
    groups = np.asarray(groups)
    for s in range(seed, seed + 40):
        tr_idx, te_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups))
        Xt, yt, gt = X.iloc[tr_idx], y[tr_idx], groups[tr_idx]
        a_idx, v_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(Xt, yt, gt))
        if len(np.unique(yt)) == len(classes) and len(np.unique(yt[a_idx])) == len(classes):
            return (Xt, X.iloc[te_idx], yt, y[te_idx], Xt.iloc[a_idx], Xt.iloc[v_idx], yt[a_idx], yt[v_idx])
    raise RuntimeError("Could not build a group-aware split containing every crop in training data.")
